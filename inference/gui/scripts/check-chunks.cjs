const fs = require("node:fs");
const path = require("node:path");
const assert = require("node:assert/strict");

const dist = path.resolve(__dirname, "..", "dist");
const manifest = JSON.parse(
  fs.readFileSync(path.join(dist, ".vite", "manifest.json"), "utf8"),
);

const entries = Object.entries(manifest)
  .filter(([, chunk]) => chunk.isEntry)
  .map(([key]) => key);
assert.ok(entries.length > 0, "Vite manifest must contain an entry");

const initial = new Set();
const visit = (key) => {
  if (initial.has(key)) return;
  initial.add(key);
  for (const imported of manifest[key]?.imports || []) visit(imported);
};
for (const entry of entries) visit(entry);

const initialFiles = [...initial].flatMap((key) => manifest[key]?.file ? [manifest[key].file] : []);
const initialCode = initialFiles
  .map((file) => fs.readFileSync(path.join(dist, file), "utf8"))
  .join("\n");
const forbiddenModules = [
  /CompareDialog/i,
  /FeedbackDialog/i,
  /SettingsDialog/i,
  /ProfileDialog/i,
  /PluginsDialog/i,
  /ReleaseNotesModal/i,
];
// The code scan was a string match over the entry, which also matched lazy
// chunk *names* (`import("./ThinkingDotsLottie-abc.js")`) and markdown's own
// banner comments — two false positives in a row. The module graph is the
// honest signal: a heavy dialog reachable from the entry is the real leak.
const leaked = [...initial].filter((key) =>
  forbiddenModules.some((pattern) => pattern.test(key)),
);

assert.deepEqual(
  leaked,
  [],
  `heavy modules leaked into the initial shell: ${leaked.join(", ")}`,
);
console.log(`chunks: ${initial.size} initial modules; no heavy secondary modules`);
