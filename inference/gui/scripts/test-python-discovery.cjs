const test = require("node:test");
const assert = require("node:assert/strict");
const { EventEmitter } = require("node:events");
const path = require("node:path");
const {
  pythonCandidates,
  probePython,
  resolvePython,
  PROBE_CODE,
} = require("../electron/python-discovery.cjs");

const exists = (...files) => (candidate) => files.includes(candidate);

function fakeSpawn({ stdout = "dizel-ok\n", code = 0, error = null, hang = false } = {}) {
  const calls = [];
  const spawn = (exe, args, options) => {
    const child = new EventEmitter();
    child.stdout = new EventEmitter();
    child.stderr = new EventEmitter();
    child.killed = false;
    child.kill = () => {
      child.killed = true;
      return true;
    };
    calls.push({ exe, args, options, child });
    if (!hang) {
      queueMicrotask(() => {
        if (error) child.emit("error", error);
        else {
          child.stdout.emit("data", stdout);
          child.emit("close", code);
        }
      });
    }
    return child;
  };
  return { spawn, calls };
}

test("candidates are ordered, platform-aware, and deduplicated", () => {
  const root = path.resolve("repo");
  const winVenv = path.join(root, ".venv", "Scripts", "python.exe");
  const nixVenv = path.join(root, ".venv", "bin", "python");
  const local = path.join("Local", "Programs", "Python", "Python313", "python.exe");
  const list = pythonCandidates({
    env: { LOCALAPPDATA: "Local" },
    platform: "win32",
    repoRoot: root,
    existsSync: exists(winVenv, nixVenv, local),
  });
  assert.deepEqual(list.map((item) => item.exe), [winVenv, nixVenv, "python", "py", local]);
  assert.deepEqual(list.find((item) => item.exe === "py").args, ["-3"]);
});

test("DIZEL_PYTHON is first and bypasses a cached lower-priority interpreter", async () => {
  const override = { exe: "chosen-python", args: [], label: "DIZEL_PYTHON" };
  const cached = { exe: "cached-python", args: [], label: "cache" };
  const probed = [];
  const result = await resolvePython({
    candidates: [override, { exe: "python", args: [], label: "PATH" }],
    cachePath: "unused.json",
    probe: async (candidate) => {
      probed.push(candidate.exe);
      return { ok: candidate.exe === "chosen-python", error: "" };
    },
    readCache: () => cached,
    writeCache: () => {},
  });
  assert.equal(result.python, override);
  assert.deepEqual(probed, ["chosen-python"]);
});

test("a failing DIZEL_PYTHON override does not silently select another interpreter", async () => {
  const override = { exe: "broken-python", args: [], label: "DIZEL_PYTHON" };
  const probed = [];
  const result = await resolvePython({
    candidates: [override, { exe: "python", args: [], label: "PATH" }],
    cachePath: "unused.json",
    probe: async (candidate) => {
      probed.push(candidate.exe);
      return { ok: false, error: `${candidate.exe}: missing` };
    },
    readCache: () => ({ exe: "cached-python", args: [], label: "cache" }),
    writeCache: () => {},
  });
  assert.equal(result.python, null);
  assert.deepEqual(probed, ["broken-python"]);
  assert.match(result.error, /broken-python: missing/);
});

test("higher-priority candidates are probed before an exact cached candidate", async () => {
  const high = { exe: "high", args: [], label: "venv" };
  const cached = { exe: "cached", args: [], label: "cache" };
  const probed = [];
  const result = await resolvePython({
    candidates: [high, cached],
    cachePath: "python.json",
    probe: async (candidate) => {
      probed.push(candidate.exe);
      return { ok: true, error: "" };
    },
    readCache: () => cached,
    writeCache: () => {},
  });
  assert.equal(result.python, high);
  assert.deepEqual(probed, ["high"]);
});

test("a stale cache is revalidated after current candidates", async () => {
  const current = { exe: "current", args: [], label: "PATH" };
  const stale = { exe: "stale", args: [], label: "cache" };
  const probed = [];
  const result = await resolvePython({
    candidates: [current],
    cachePath: "python.json",
    probe: async (candidate) => {
      probed.push(candidate.exe);
      return { ok: candidate.exe === "stale", error: candidate.exe === "current" ? "missing" : "" };
    },
    readCache: () => stale,
    writeCache: () => {},
  });
  assert.deepEqual(result.python, stale);
  assert.deepEqual(probed, ["current", "stale"]);
});

test("probe collects stdout, uses the dependency command, and hides Windows", async () => {
  const { spawn, calls } = fakeSpawn();
  const candidate = { exe: "python", args: ["-3"], label: "py" };
  const result = await probePython(candidate, { spawn });
  assert.equal(result.ok, true);
  assert.equal(calls[0].options.windowsHide, true);
  assert.deepEqual(calls[0].args, ["-3", "-c", PROBE_CODE]);
  // The probe must answer the GPU question, not just "does it import".
  assert.match(PROBE_CODE, /import torch/);
  assert.match(PROBE_CODE, /cuda\.is_available/);
});

test("probe reports CUDA support and the resolved interpreter path", async () => {
  const { spawn } = fakeSpawn({
    stdout: "dizel-ok cuda=1 exe=C:\\Python313\\python.exe\n",
  });
  const result = await probePython({ exe: "py", args: ["-3"], label: "py" }, { spawn });
  assert.equal(result.ok, true);
  assert.equal(result.cuda, true);
  assert.equal(result.exe, "C:\\Python313\\python.exe");
});

test("probe marks a CPU-only interpreter as not CUDA", async () => {
  const { spawn } = fakeSpawn({ stdout: "dizel-ok cuda=0 exe=/usr/bin/python3\n" });
  const result = await probePython({ exe: "python3", args: [], label: "PATH" }, { spawn });
  assert.equal(result.ok, true);
  assert.equal(result.cuda, false);
});

test("resolution prefers a CUDA interpreter over an earlier CPU one", async () => {
  const cpu = { exe: "cpu-python", args: [], label: "PATH" };
  const gpu = { exe: "gpu-python", args: ["-3"], label: "py" };
  const probed = [];
  const result = await resolvePython({
    candidates: [cpu, gpu],
    cachePath: "python.json",
    probe: async (candidate) => {
      probed.push(candidate.exe);
      return { ok: true, cuda: candidate.exe === "gpu-python", exe: candidate.exe };
    },
    readCache: () => null,
    writeCache: () => {},
  });
  assert.equal(result.python.exe, "gpu-python");
  assert.deepEqual(probed, ["cpu-python", "gpu-python"]);
});

test("a CPU-only interpreter is still used when nothing has CUDA", async () => {
  const first = { exe: "cpu-a", args: [], label: "PATH" };
  const second = { exe: "cpu-b", args: [], label: "py" };
  const probed = [];
  const result = await resolvePython({
    candidates: [first, second],
    cachePath: "python.json",
    probe: async (candidate) => {
      probed.push(candidate.exe);
      return { ok: true, cuda: false, exe: candidate.exe };
    },
    readCache: () => null,
    writeCache: () => {},
  });
  assert.equal(result.python.exe, "cpu-a");
  assert.deepEqual(probed, ["cpu-a", "cpu-b"]);
});

test("the cache stores the absolute interpreter the probe found", async () => {
  let saved = null;
  const result = await resolvePython({
    candidates: [{ exe: "python", args: [], label: "PATH" }],
    cachePath: "python.json",
    probe: async () => ({ ok: true, cuda: true, exe: "C:\\Python313\\python.exe" }),
    readCache: () => null,
    writeCache: (candidate) => {
      saved = candidate;
    },
  });
  assert.equal(result.python.exe, "C:\\Python313\\python.exe");
  assert.equal(saved.exe, "C:\\Python313\\python.exe");
});

test("a resolved interpreter drops the launcher's own flags", async () => {
  // `py -3` resolves to a real python.exe; keeping "-3" would launch
  // python.exe -3, which is not a valid argument.
  const result = await resolvePython({
    candidates: [{ exe: "py", args: ["-3"], label: "py" }],
    cachePath: "python.json",
    probe: async () => ({ ok: true, cuda: true, exe: "C:\\Python313\\python.exe" }),
    readCache: () => null,
    writeCache: () => {},
  });
  assert.equal(result.python.exe, "C:\\Python313\\python.exe");
  assert.deepEqual(result.python.args, []);
});

test("probe timeout kills once and rejects a hanging interpreter", async () => {
  const { spawn, calls } = fakeSpawn({ hang: true });
  const result = await probePython(
    { exe: "slow", args: [], label: "slow" },
    { spawn, timeoutMs: 10 },
  );
  assert.equal(result.ok, false);
  assert.match(result.error, /timed out/i);
  assert.equal(calls[0].child.killed, true);
});

test("spawn error and close cannot settle a probe twice", async () => {
  const { spawn, calls } = fakeSpawn({ error: new Error("ENOENT") });
  const result = await probePython({ exe: "missing", args: [], label: "missing" }, { spawn });
  assert.equal(result.ok, false);
  assert.match(result.error, /ENOENT/);
  calls[0].child.emit("close", 0);
  assert.equal(result.ok, false);
});

test("resolution reports the last probe error when every candidate fails", async () => {
  const result = await resolvePython({
    candidates: [{ exe: "bad", args: [], label: "bad" }],
    cachePath: "python.json",
    probe: async () => ({ ok: false, error: "bad: missing fastapi" }),
    readCache: () => null,
    writeCache: () => {},
  });
  assert.equal(result.python, null);
  assert.match(result.error, /missing fastapi/);
});
