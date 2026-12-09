const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");
const { spawn, spawnSync } = require("node:child_process");

const electron = require("electron");
const appRoot = path.resolve(__dirname, "..");
const repoRoot = path.resolve(appRoot, "..", "..");

const argOf = (name, fallback = null) => {
  const index = process.argv.indexOf(`--${name}`);
  return index >= 0 && process.argv[index + 1] ? process.argv[index + 1] : fallback;
};

const parseRuns = () => {
  const runs = Number(argOf("runs", "5"));
  if (!Number.isInteger(runs) || runs < 1) throw new Error("--runs must be a positive integer");
  return runs;
};

const parseHistories = () => {
  const histories = argOf("histories", "0,100,1000")
    .split(",")
    .map((value) => Number(value.trim()));
  if (
    histories.length === 0 ||
    histories.some((value) => !Number.isInteger(value) || value < 0) ||
    new Set(histories).size !== histories.length
  ) {
    throw new Error("--histories must be unique non-negative integers");
  }
  return histories;
};

const median = (values) => {
  const sorted = [...values].sort((a, b) => a - b);
  const middle = Math.floor(sorted.length / 2);
  return sorted.length % 2
    ? sorted[middle]
    : (sorted[middle - 1] + sorted[middle]) / 2;
};

const p90 = (values) => {
  const sorted = [...values].sort((a, b) => a - b);
  return sorted[Math.ceil(sorted.length * 0.9) - 1];
};

const metricSummary = (runs, key) => {
  const values = runs.map((run) => run[key]).filter((value) => Number.isFinite(value));
  if (values.length !== runs.length) return null;
  return {
    count: values.length,
    median_ms: median(values),
    p90_ms: p90(values),
    min_ms: Math.min(...values),
    max_ms: Math.max(...values),
  };
};

const seedHistory = (dataDir, count) => {
  const historyDir = path.join(dataDir, "history");
  fs.mkdirSync(historyDir, { recursive: true });
  for (let index = 0; index < count; index += 1) {
    const created = new Date(Date.UTC(2026, 0, 1) + (count - index) * 1000).toISOString();
    const session = {
      id: `bench-${count}-${index}`,
      title: `Synthetic chat ${index + 1}`,
      created,
      pinned: false,
      archived: false,
      tags: [],
      messages: [
        { role: "user", content: `Synthetic prompt ${index + 1}`, createdAt: created },
        {
          role: "assistant",
          content: `Synthetic answer ${index + 1}. This fixture contains no user data.`,
          createdAt: created,
        },
      ],
    };
    fs.writeFileSync(
      path.join(historyDir, `${String(index).padStart(5, "0")}-bench.json`),
      JSON.stringify(session),
    );
  }
};

const createPaths = (temperature, historyCount, runIndex) => {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), "dizel-bench-"));
  const paths = {
    root,
    home: path.join(root, "home"),
    config: path.join(root, "config"),
    data: path.join(root, "data"),
    userData: path.join(root, "user-data"),
    pythonCache: path.join(root, "python-cache"),
    hfCache: path.join(root, "hf-cache"),
    torchCache: path.join(root, "torch-cache"),
    windowState: path.join(root, `window-state-${temperature}-${runIndex}.json`),
    script: path.join(root, `renderer-${temperature}-${runIndex}.js`),
    shot: path.join(root, `capture-${temperature}-${runIndex}.png`),
  };
  for (const key of ["home", "config", "data", "userData", "pythonCache", "hfCache", "torchCache"]) {
    fs.mkdirSync(paths[key], { recursive: true });
  }
  fs.writeFileSync(
    path.join(paths.config, "settings.json"),
    JSON.stringify({
      checkpoint: "",
      checkpoint_history: [],
      api_router: { provider: "local", model: "", available_models: [] },
      mcp: { servers: [], auto_connect: false },
    }),
  );
  fs.writeFileSync(
    path.join(paths.userData, "updates.json"),
    JSON.stringify({ autoCheck: false, lastCheck: 0 }),
  );
  seedHistory(paths.data, historyCount);
  return paths;
};

function rendererProbe(launchMs) {
  return new Promise((resolve) => {
    const metrics = {
      processToWindowMs: Date.now() - launchMs,
      firstPaintMs: null,
      interactiveMs: null,
      modelReadyMs: null,
    };
    const phases = [];
    let unsubscribe = null;
    const recordPhase = (state) => {
      const phase = state && state.phase;
      if (phase && phases[phases.length - 1] !== phase) phases.push(phase);
    };
    recordPhase(window.__dizel && window.__dizel.getState());
    if (window.__dizel && typeof window.__dizel.subscribe === "function") {
      unsubscribe = window.__dizel.subscribe(recordPhase);
    }

    const finish = (error) => {
      if (unsubscribe) unsubscribe();
      resolve(JSON.stringify({ ...metrics, phases, error: error || null }));
    };
    const started = Date.now();
    const tick = () => {
      if (metrics.firstPaintMs === null) metrics.firstPaintMs = Date.now() - launchMs;
      const store = window.__dizel;
      const textarea = document.querySelector(".composer textarea");
      if (metrics.interactiveMs === null && textarea && !textarea.disabled) {
        const setter = Object.getOwnPropertyDescriptor(
          HTMLTextAreaElement.prototype,
          "value",
        )?.set;
        if (setter) setter.call(textarea, "benchmark draft");
        else textarea.value = "benchmark draft";
        textarea.dispatchEvent(new Event("input", { bubbles: true }));
        if (store && store.getState().draft === "benchmark draft") {
          metrics.interactiveMs = Date.now() - launchMs;
        }
      }
      const load = store && store.getState().status && store.getState().status.load;
      if (
        metrics.modelReadyMs === null &&
        load &&
        (load.status === "ready" || load.status === "error")
      ) {
        metrics.modelReadyMs = Date.now() - launchMs;
      }
      if (
        metrics.firstPaintMs !== null &&
        metrics.interactiveMs !== null &&
        metrics.modelReadyMs !== null
      ) {
        return finish();
      }
      if (Date.now() - started >= 60000) return finish("renderer probe timed out");
      requestAnimationFrame(tick);
    };
    requestAnimationFrame(tick);
  });
}

const runOne = (paths, launchMs) =>
  new Promise((resolve, reject) => {
    fs.writeFileSync(paths.script, `(${rendererProbe.toString()})(${launchMs});`);
    const env = {
      ...process.env,
      DIZEL_HOME: paths.home,
      DIZEL_CONFIG_DIR: paths.config,
      DIZEL_DATA_DIR: paths.data,
      DIZEL_WINDOW_STATE: paths.windowState,
      DIZEL_PROD: "1",
      DIZEL_DEBUG: "1",
      DIZEL_SHOT: paths.shot,
      DIZEL_SHOT_JS_FILE: paths.script,
      DIZEL_SHOT_DELAY: "0",
      DIZEL_SHOT_STARTUP_DELAY_MS: "0",
      DIZEL_SHOT_SIZE: "1280x900",
      HF_HOME: paths.hfCache,
      HUGGINGFACE_HUB_CACHE: path.join(paths.hfCache, "hub"),
      TORCH_HOME: paths.torchCache,
      PYTHONPYCACHEPREFIX: paths.pythonCache,
    };
    delete env.ELECTRON_RUN_AS_NODE;
    const child = spawn(
      electron,
      [
        ".",
        `--user-data-dir=${paths.userData}`,
        "--disable-background-timer-throttling",
        "--disable-backgrounding-occluded-windows",
        "--disable-renderer-backgrounding",
      ],
      { cwd: appRoot, env, stdio: ["ignore", "pipe", "pipe"] },
    );
    let stdout = "";
    let settled = false;
    child.stdout.on("data", (chunk) => (stdout += chunk));
    child.stderr.resume();
    const timer = setTimeout(() => {
      settled = true;
      child.kill();
      reject(new Error("Electron benchmark launch timed out"));
    }, 120000);
    child.on("error", (error) => {
      clearTimeout(timer);
      if (!settled) {
        settled = true;
        reject(error);
      }
    });
    child.on("close", (code) => {
      clearTimeout(timer);
      if (settled) return;
      settled = true;
      const line = stdout.split("\n").find((value) => value.includes("[dizel] shot js → "));
      if (!line) {
        reject(new Error(`Electron returned no benchmark sample (exit ${code})`));
        return;
      }
      try {
        const raw = line.slice(line.indexOf("→") + 1).trim();
        const once = JSON.parse(raw);
        const sample = typeof once === "string" ? JSON.parse(once) : once;
        if (sample.error) throw new Error(sample.error);
        for (const key of ["processToWindowMs", "firstPaintMs", "interactiveMs", "modelReadyMs"]) {
          if (!Number.isFinite(sample[key])) throw new Error(`invalid ${key} sample`);
        }
        resolve({
          process_to_window: sample.processToWindowMs,
          first_paint: sample.firstPaintMs,
          interactive: sample.interactiveMs,
          model_ready: sample.modelReadyMs,
          interactive_before_ready: sample.interactiveMs <= sample.modelReadyMs,
          phases: sample.phases,
          passed: sample.interactiveMs <= sample.modelReadyMs,
        });
      } catch (error) {
        reject(new Error(`invalid benchmark sample: ${error.message}`));
      }
    });
  });

const gitMetadata = () => {
  try {
    const commit = spawnSync("git", ["rev-parse", "HEAD"], {
      cwd: repoRoot,
      encoding: "utf8",
      windowsHide: true,
    }).stdout.trim();
    const dirty = Boolean(
      spawnSync("git", ["status", "--porcelain"], {
        cwd: repoRoot,
        encoding: "utf8",
        windowsHide: true,
      }).stdout.trim(),
    );
    return { root: repoRoot, commit, dirty };
  } catch {
    return { root: repoRoot, commit: null, dirty: false };
  }
};

const pythonVersion = () => {
  const python = process.env.DIZEL_PYTHON || "python";
  const result = spawnSync(python, ["--version"], { encoding: "utf8", windowsHide: true });
  return (result.stdout || result.stderr || "unknown").trim();
};

const main = async () => {
  const runs = parseRuns();
  const histories = parseHistories();
  if (process.argv.includes("--self-test")) {
    process.stdout.write(
      `${JSON.stringify({
        schema_version: 1,
        surface: "gui",
        planned_runs: histories.length * runs * 2,
        electron_launched: false,
        median_ms: median([5, 1, 4, 2, 3]),
        p90_ms: p90([5, 1, 4, 2, 3]),
      })}\n`,
    );
    return;
  }
  if (!fs.existsSync(path.join(appRoot, "dist", "index.html"))) {
    throw new Error("build the GUI before benchmarking");
  }
  const output = path.resolve(
    argOf("out", argOf("output", path.join(os.tmpdir(), `dizel-startup-bench-${process.pid}-${Date.now()}.json`))),
  );
  const cases = [];
  const createdRoots = [];
  try {
    for (const historyCount of histories) {
      const byTemperature = { cold: [], warm: [] };
      for (let runIndex = 1; runIndex <= runs; runIndex += 1) {
        const paths = createPaths("pair", historyCount, runIndex);
        createdRoots.push(paths.root);
        for (const temperature of ["cold", "warm"]) {
          const launchMs = Date.now();
          const sample = await runOne(paths, launchMs);
          byTemperature[temperature].push({ run_index: runIndex, ...sample });
          process.stderr.write(
            `benchmark: ${historyCount} histories, ${temperature} run ${runIndex}/${runs}\n`,
          );
        }
      }
      for (const temperature of ["cold", "warm"]) {
        const samples = byTemperature[temperature];
        cases.push({
          case_id: `shell-${historyCount}`,
          history_count: historyCount,
          checkpoint: null,
          temperature,
          repeat_index: 0,
          runs: samples,
          summary: {
            count: samples.length,
            process_to_window: metricSummary(samples, "process_to_window"),
            first_paint: metricSummary(samples, "first_paint"),
            interactive: metricSummary(samples, "interactive"),
            model_ready: metricSummary(samples, "model_ready"),
          },
        });
      }
    }
    const payload = {
      schema_version: 1,
      surface: "gui",
      mode: "candidate",
      generated_at: new Date().toISOString(),
      source: gitMetadata(),
      machine: {
        os: `${os.platform()} ${os.release()}`,
        arch: os.arch(),
        cpu: os.cpus()[0]?.model || "unknown",
        node: process.version,
        python: pythonVersion(),
        electron: require("electron/package.json").version,
      },
      cases,
    };
    fs.mkdirSync(path.dirname(output), { recursive: true });
    fs.writeFileSync(output, `${JSON.stringify(payload, null, 2)}\n`);
    process.stdout.write(`${JSON.stringify({ output, cases: cases.length, runs: runs * 2 })}\n`);
  } finally {
    for (const root of createdRoots) fs.rmSync(root, { recursive: true, force: true });
  }
};

main().catch((error) => {
  console.error(`benchmark: ${error.message}`);
  process.exitCode = 1;
});
