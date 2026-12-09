const path = require("node:path");

// The dependency probe must answer the two questions that decide whether an
// interpreter is usable for Dizel: can it run the API, and will a model land on
// the GPU. A CPU-only torch "works" but turns a 25s load into tens of minutes,
// so CUDA is part of the answer rather than an afterthought.
const PROBE_CODE = [
  "import fastapi, uvicorn, sys",
  "cuda = 0",
  "try:",
  "    import torch",
  "    cuda = int(bool(torch.cuda.is_available()))",
  "except Exception:",
  "    pass",
  "print('dizel-ok cuda=%d exe=%s' % (cuda, sys.executable))",
].join("\n");

function pythonCandidates({ env, platform, repoRoot, existsSync }) {
  const list = [];
  const add = (exe, args = [], label = "candidate") => {
    if (!exe || list.some((item) => item.exe === exe && item.args.join("\0") === args.join("\0"))) return;
    list.push({ exe, args: [...args], label });
  };

  if (env.DIZEL_PYTHON) add(env.DIZEL_PYTHON, [], "DIZEL_PYTHON");
  add(path.join(repoRoot, ".venv", "Scripts", "python.exe"), [], "venv-win");
  add(path.join(repoRoot, ".venv", "bin", "python"), [], "venv-nix");
  add("python", [], "PATH");
  if (platform === "win32") {
    add("py", ["-3"], "py");
    if (env.LOCALAPPDATA) {
      for (const version of ["Python314", "Python313", "Python312", "Python311"]) {
        add(
          path.join(env.LOCALAPPDATA, "Programs", "Python", version, "python.exe"),
          [],
          version,
        );
      }
    }
  }
  return list.filter((candidate) => {
    if (candidate.label.startsWith("venv-") || candidate.label.startsWith("Python")) {
      return existsSync(candidate.exe);
    }
    return true;
  });
}

function probePython(candidate, { spawn, timeoutMs = 40000 }) {
  return new Promise((resolve) => {
    let settled = false;
    let stdout = "";
    let child;
    const finish = (result) => {
      if (settled) return;
      settled = true;
      clearTimeout(timer);
      resolve(result);
    };
    const timer = setTimeout(() => {
      try {
        child?.kill();
      } catch {}
      finish({ ok: false, error: `${candidate.exe}: probe timed out after ${timeoutMs}ms` });
    }, timeoutMs);

    try {
      child = spawn(candidate.exe, [...candidate.args, "-c", PROBE_CODE], {
        encoding: "utf8",
        windowsHide: true,
        shell: false,
      });
    } catch (error) {
      finish({ ok: false, error: `${candidate.exe}: ${error.message}` });
      return;
    }

    child.stdout?.on("data", (chunk) => {
      stdout += String(chunk);
    });
    child.on("error", (error) => {
      finish({ ok: false, error: `${candidate.exe}: ${error.message}` });
    });
    child.on("close", (code) => {
      const ok = code === 0 && stdout.includes("dizel-ok");
      const cuda = ok && /cuda=1\b/.test(stdout);
      const exe = (stdout.match(/exe=(.+)/) || [])[1];
      finish({
        ok,
        cuda,
        exe: exe ? exe.trim() : "",
        error: ok ? "" : `${candidate.exe}: dependency probe failed`,
      });
    });
  });
}

async function resolvePython({ candidates, cachePath, probe, readCache, writeCache }) {
  const ordered = [...candidates];
  let cached = null;
  try {
    cached = readCache();
  } catch {
    cached = null;
  }

  const hasOverride = ordered.some((candidate) => candidate.label === "DIZEL_PYTHON");
  if (!hasOverride && cached?.exe) {
    const exact = ordered.some(
      (candidate) =>
        candidate.exe === cached.exe &&
        JSON.stringify(candidate.args) === JSON.stringify(cached.args || []),
    );
    ordered.push({ ...cached, args: cached.args || [], label: "cache" });
    if (exact) {
      const index = ordered.findIndex(
        (candidate) =>
          candidate.exe === cached.exe &&
          JSON.stringify(candidate.args) === JSON.stringify(cached.args || []),
      );
      const [match] = ordered.splice(index, 1);
      ordered.push({ ...match, label: "cache" });
    }
  }

  const search = hasOverride
    ? ordered.filter((candidate) => candidate.label === "DIZEL_PYTHON")
    : ordered;
  let lastError = "";
  let fallback = null;
  for (const candidate of search) {
    const result = await probe(candidate);
    if (result.ok) {
      // Cache the absolute path the probe reported, never a bare `python`
      // whose meaning depends on whatever PATH is at the next launch. A
      // launcher's own flags (`py -3`) belong to the launcher, not to the
      // interpreter it resolved to, so they are dropped here.
      const resolved = result.exe
        ? { ...candidate, exe: result.exe, args: [], label: candidate.label }
        : candidate;
      // `cuda === undefined` means the caller's probe predates this check
      // (tests, older integrations): keep the first success as before.
      if (result.cuda === true || result.cuda === undefined) {
        try {
          writeCache(resolved);
        } catch {}
        return { python: resolved, error: "" };
      }
      // Works, but would run the model on the CPU. Hold it and keep looking
      // for an interpreter that can reach the GPU.
      if (!fallback) fallback = resolved;
      continue;
    }
    lastError = result.error || lastError;
  }
  if (fallback) {
    try {
      writeCache(fallback);
    } catch {}
    return { python: fallback, error: "" };
  }
  return { python: null, error: lastError || "No usable Python interpreter was found." };
}

module.exports = { pythonCandidates, probePython, resolvePython, PROBE_CODE };
