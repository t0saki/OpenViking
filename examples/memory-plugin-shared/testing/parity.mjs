/**
 * install.sh against the Node engine: the same arguments, the same fake CLIs,
 * two fresh homes, then the normalised file trees and CLI call logs side by
 * side.
 *
 * Both sides install in archive mode from the staged bundle
 * (testing/staged-bundle.mjs), so nothing here writes inside the repo:
 * install.sh runs as a copy outside the checkout, the engine runs from the
 * checkout with `--dist tos`, and every file either of them writes lands in its
 * own temp home.
 *
 * Each run gets a PATH of its own: `<home>/bin` (the fakes), a directory with
 * only `node`, and a mirror of /usr/bin and /bin without any agent CLI, npm or
 * git, so a CLI on the machine running the tests can never be detected or run.
 */

import { spawn } from "node:child_process";
import { createHash } from "node:crypto";
import {
  existsSync, lstatSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, readlinkSync, realpathSync, rmSync, symlinkSync,
} from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";

import { installFakes, readCliLog } from "./fake-cli.mjs";
import { stagedBundle } from "./staged-bundle.mjs";

const MPS = fileURLToPath(new URL("..", import.meta.url));
export const ENGINE = path.join(MPS, "installer", "install.mjs");
const REPO_EXAMPLES = path.dirname(path.resolve(MPS));

// Names hidden from the system mirror: every agent CLI the catalog detects,
// and the tools whose real copies would reach the network or the real home.
const HIDDEN_SYSTEM_BINS = new Set([
  "claude", "codex", "cursor", "cursor-agent", "trae", "trae-cli", "traecli", "traex", "qodercli", "qoderclicn",
  "codebuddy", "opencode", "pi", "dsh", "kimi", "agy", "zcode", "copilot", "ov",
  "node", "nodejs", "npm", "npx", "corepack", "yarn", "pnpm", "git",
]);

const RUN_TIMEOUT_MS = 180_000;
const SIDES = ["sh", "engine"];
export const SIDE_LABEL = { sh: "install.sh", engine: "engine" };

let sandboxRoot = null;
const systemBins = new Map();
let nodeBin = null;

/** One scratch dir per test process, removed at exit unless OPENVIKING_PARITY_KEEP=1. */
function sandbox() {
  if (sandboxRoot) return sandboxRoot;
  sandboxRoot = mkdtempSync(path.join(tmpdir(), "openviking-parity-"));
  if (process.env.OPENVIKING_PARITY_KEEP !== "1") {
    process.on("exit", () => rmSync(sandboxRoot, { recursive: true, force: true }));
  } else {
    process.on("exit", () => process.stderr.write(`parity runs kept in ${sandboxRoot}\n`));
  }
  return sandboxRoot;
}

/** /usr/bin and /bin as links, minus the hidden names and any `extraHidden` (a scenario's missing tool). */
function systemMirror(extraHidden = []) {
  const key = [...extraHidden].sort().join(",");
  if (systemBins.has(key)) return systemBins.get(key);
  const dir = path.join(sandbox(), key ? `system-bin-without-${key.replace(/[^\w,-]+/gu, "_")}` : "system-bin");
  mkdirSync(dir);
  const hidden = new Set([...HIDDEN_SYSTEM_BINS, ...extraHidden]);
  for (const source of ["/usr/bin", "/bin"]) {
    let names = [];
    try {
      names = readdirSync(source);
    } catch {
      continue;
    }
    for (const name of names) {
      if (hidden.has(name) || existsSync(path.join(dir, name))) continue;
      try {
        symlinkSync(path.join(source, name), path.join(dir, name));
      } catch {}
    }
  }
  systemBins.set(key, dir);
  return dir;
}

// `node` alone, so the Node directory brings no npm, npx or global CLIs.
function nodeOnly() {
  if (nodeBin) return nodeBin;
  nodeBin = path.join(sandbox(), "node-bin");
  mkdirSync(nodeBin);
  symlinkSync(process.execPath, path.join(nodeBin, "node"));
  return nodeBin;
}

/** The default fakes every run gets unless the scenario overrides them. */
export const BASE_FAKES = Object.freeze({ npm: true, git: true });

function runEnv({ home, tmp, log, state, bundle, extra, hideSystemBins }) {
  const env = {
    HOME: home,
    USERPROFILE: home,
    PATH: [path.join(home, "bin"), nodeOnly(), systemMirror(hideSystemBins)].join(path.delimiter),
    TMPDIR: tmp,
    LANG: "C.UTF-8",
    OPENVIKING_DOWNLOAD_BASE: bundle.base,
    OPENVIKING_SKIP_VERSION_CHECK: "1",
    OPENVIKING_INSTALLER_REEXEC: "0",
    CODEX_HOME: "",
    CLAUDE_CONFIG_DIR: "",
    OPENVIKING_FAKE_CLI_LOG: log,
    OPENVIKING_FAKE_CLI_STATE: state,
  };
  const modules = path.join(REPO_EXAMPLES, "pi-coding-agent-extension", "node_modules");
  if (existsSync(modules)) env.OPENVIKING_FAKE_NPM_MODULES = modules;
  for (const [key, value] of Object.entries(extra || {})) {
    if (value === undefined || value === null) delete env[key];
    else env[key] = value;
  }
  return env;
}

function spawnRun(command, args, { env, cwd, input }) {
  return new Promise((resolve) => {
    // Its own session: no controlling terminal, so install.sh cannot open
    // /dev/tty and both sides stay non-interactive under a developer's shell.
    const child = spawn(command, args, { cwd, env, detached: true, stdio: ["pipe", "pipe", "pipe"] });
    let stdout = "";
    let stderr = "";
    let timedOut = false;
    const timer = setTimeout(() => {
      timedOut = true;
      try {
        process.kill(-child.pid, "SIGKILL");
      } catch {}
    }, RUN_TIMEOUT_MS);
    child.stdout.on("data", (chunk) => { stdout += chunk; });
    child.stderr.on("data", (chunk) => { stderr += chunk; });
    child.stdin.on("error", () => {});
    child.stdin.end(input ?? "");
    child.on("error", (error) => { stderr += `\nspawn error: ${error.message}`; });
    child.on("close", (status, signal) => {
      clearTimeout(timer);
      if (timedOut) stderr += `\n[killed after ${RUN_TIMEOUT_MS / 1000}s]`;
      resolve({ status, signal, stdout, stderr });
    });
  });
}

/**
 * A workspace for one side: `<dir>/home` (with `bin/` of fakes), `tmp`, the
 * call log and the fake state, all outside the home except `bin/`.
 */
export function createWorkspace(side, { homeName = "home", fakes = {}, label = "run", impl = side, hideSystemBins = [] } = {}) {
  const dir = mkdtempSync(path.join(sandbox(), `${label.replace(/[^\w.-]+/gu, "-").slice(0, 40)}-${side}-`));
  const home = path.join(dir, homeName);
  const ws = {
    side,
    impl,
    dir,
    home,
    tmp: path.join(dir, "tmp"),
    log: path.join(dir, "calls.jsonl"),
    state: path.join(dir, "fake-state"),
    hideSystemBins,
  };
  mkdirSync(path.join(home, "bin"), { recursive: true });
  mkdirSync(ws.tmp);
  installFakes(path.join(home, "bin"), { ...BASE_FAKES, ...fakes }, { os: process.platform });
  return ws;
}

/**
 * Run one side in a workspace. `args` follow `--dist tos`. Returns
 * `{ status, signal, stdout, stderr, home, calls, side }`; the tree is read
 * separately (`snapshot`) so a scenario can run several installs first.
 */
export async function runSide(ws, bundle, args, { env, input } = {}) {
  const runEnvironment = runEnv({
    home: ws.home, tmp: ws.tmp, log: ws.log, state: ws.state, bundle, extra: env, hideSystemBins: ws.hideSystemBins,
  });
  const [command, prefix] = ws.impl === "sh"
    ? ["bash", [bundle.installSh]]
    : [path.join(nodeOnly(), "node"), [ENGINE]];
  const before = readCliLog(ws.log).length;
  const result = await spawnRun(command, [...prefix, "--dist", "tos", ...args], { env: runEnvironment, cwd: ws.home, input });
  return { ...result, side: ws.side, home: ws.home, calls: readCliLog(ws.log).slice(before) };
}

// ---------------------------------------------------------------------------
// Normalisation.

/** Replacements for one workspace: longest first, so a home inside the sandbox wins. */
export function replacementsFor(ws, bundle) {
  const pairs = [];
  const add = (from, to) => {
    if (!from) return;
    pairs.push([from, to]);
    try {
      const real = realpathSync(from);
      if (real !== from) pairs.push([real, to]);
    } catch {}
  };
  add(bundle.base, "<BASE>");
  add(bundle.root, "<BUNDLE>");
  add(ws.home, "<HOME>");
  add(ws.tmp, "<TMP>");
  add(ws.dir, "<RUN>");
  add(path.join(nodeOnly(), "node"), "<NODE>");
  add(process.execPath, "<NODE>");
  add(systemMirror(ws.hideSystemBins), "<SYSTEM>");
  add(sandbox(), "<SANDBOX>");
  add(REPO_EXAMPLES, "<EXAMPLES>");
  return pairs.sort((a, b) => b[0].length - a[0].length);
}

function replaceAll(text, pairs) {
  let out = text;
  for (const [from, to] of pairs) out = out.split(from).join(to);
  return out;
}

// Values that differ on every run and carry no meaning for parity.
function normaliseContent(text, pairs) {
  return replaceAll(text, pairs)
    .replace(/("(?:installedAt|updatedAt)"\s*:\s*)"[^"]*"/gu, '$1"<TIME>"')
    .replace(/("(?:dev|ino)"\s*:\s*)\d+/gu, '$1"<INODE>"')
    .replace(/\b\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?Z\b/gu, "<TIME>");
}

function normaliseName(rel, pairs) {
  return replaceAll(rel, pairs)
    .replace(/\.bak\.\d{8}-\d{6}\b/gu, ".bak.<TIME>")
    .replace(/\.bak\.\d{9,}\b/gu, ".bak.<TIME>")
    .replace(/-\d{13}(?=$|\/)/gu, "-<TIME>");
}

const sha256 = (data) => createHash("sha256").update(data).digest("hex");
const MAX_TEXT_BYTES = 256 * 1024;

function describeFile(abs, rel, pairs) {
  const data = readFileSync(abs);
  if (rel.includes("memory-plugin-marketplace/") || data.length > MAX_TEXT_BYTES || data.includes(0)) {
    return `<sha256 ${sha256(data)}>`;
  }
  return normaliseContent(data.toString("utf8"), pairs);
}

// install.sh writes 600/700 for credentials; a mode is only worth a line when it is not the default.
function modeNote(info, isDir) {
  const mode = info.mode & 0o777;
  if (isDir ? mode === 0o755 : mode === 0o644 || mode === 0o755) return "";
  return `<mode ${mode.toString(8)}>\n`;
}

/**
 * The home as `Map<relative path, normalised content>`. Directories appear
 * only when empty (`dir/`), symlinks as `<symlink target>`. `bin/` (the fakes)
 * is left out, as are any `ignore` prefixes the caller adds.
 */
export function normaliseTree(home, { pairs = [], ignore = [] } = {}) {
  const skip = ["bin", ...ignore];
  const tree = new Map();
  const walk = (dir, relDir) => {
    let names;
    try {
      names = readdirSync(dir).sort();
    } catch {
      return;
    }
    if (names.length === 0 && relDir) tree.set(`${normaliseName(relDir, pairs)}/`, "<empty dir>");
    for (const name of names) {
      const rel = relDir ? `${relDir}/${name}` : name;
      if (skip.some((prefix) => rel === prefix || rel.startsWith(`${prefix}/`))) continue;
      const abs = path.join(dir, name);
      const info = lstatSync(abs);
      const key = normaliseName(rel, pairs);
      if (info.isSymbolicLink()) tree.set(key, `<symlink ${replaceAll(readlinkSync(abs), pairs)}>`);
      else if (info.isDirectory()) {
        const note = modeNote(info, true);
        if (note) tree.set(`${key}/`, note.trim());
        walk(abs, rel);
      } else if (info.isFile()) tree.set(key, modeNote(info, false) + describeFile(abs, rel, pairs));
    }
  };
  walk(home, "");
  return tree;
}

/** Normalised tree of a workspace's home. */
export function snapshot(ws, bundle, options = {}) {
  return normaliseTree(ws.home, { pairs: replacementsFor(ws, bundle), ...options });
}

// A call that only asks: how often a side asks is not something a user sees.
function isQuery(argv) {
  return argv.some((a) => a === "--version" || a === "--help" || a === "-h" || a === "list" || a === "ls")
    || argv[0] === "prefix";
}

/**
 * Calls as comparable lines, grouped by CLI (CLIs sorted by name) and in run
 * order within one CLI. Repeated queries collapse to their first occurrence;
 * every mutating call is kept in order. The working directory is left out: it
 * is where a step stages its work (npm ci in a temp copy), and the tree that
 * step leaves behind is compared on its own.
 */
export function normaliseCalls(calls, { pairs = [] } = {}) {
  const byCli = new Map();
  for (const call of calls) {
    const argv = call.argv.map((a) => replaceAll(a, pairs));
    const line = `${call.cli} ${argv.map((a) => (/^[\w@%+=:,./<>-]+$/u.test(a) ? a : JSON.stringify(a))).join(" ")}`;
    if (!byCli.has(call.cli)) byCli.set(call.cli, { lines: [], seen: new Set() });
    const group = byCli.get(call.cli);
    if (isQuery(call.argv)) {
      if (group.seen.has(line)) continue;
      group.seen.add(line);
    }
    group.lines.push(line);
  }
  return [...byCli.keys()].sort().flatMap((cli) => byCli.get(cli).lines);
}

// ---------------------------------------------------------------------------
// Diffs.

/** A unified diff of two line arrays (LCS on what is left after the common head and tail). */
export function unifiedDiff(a, b, { from = "a", to = "b", context = 3, maxLines = 120 } = {}) {
  let start = 0;
  while (start < a.length && start < b.length && a[start] === b[start]) start += 1;
  let endA = a.length;
  let endB = b.length;
  while (endA > start && endB > start && a[endA - 1] === b[endB - 1]) {
    endA -= 1;
    endB -= 1;
  }
  if (start === endA && start === endB) return [];
  const midA = a.slice(start, endA);
  const midB = b.slice(start, endB);
  const ops = [];
  if (midA.length * midB.length > 4_000_000) {
    for (const line of midA) ops.push(["-", line]);
    for (const line of midB) ops.push(["+", line]);
  } else {
    const n = midA.length;
    const m = midB.length;
    const lcs = Array.from({ length: n + 1 }, () => new Uint32Array(m + 1));
    for (let i = n - 1; i >= 0; i -= 1) {
      for (let j = m - 1; j >= 0; j -= 1) {
        lcs[i][j] = midA[i] === midB[j] ? lcs[i + 1][j + 1] + 1 : Math.max(lcs[i + 1][j], lcs[i][j + 1]);
      }
    }
    let i = 0;
    let j = 0;
    while (i < n || j < m) {
      if (i < n && j < m && midA[i] === midB[j]) {
        ops.push([" ", midA[i]]);
        i += 1;
        j += 1;
      } else if (j < m && (i === n || lcs[i][j + 1] >= lcs[i + 1][j])) {
        ops.push(["+", midB[j]]);
        j += 1;
      } else {
        ops.push(["-", midA[i]]);
        i += 1;
      }
    }
  }
  const head = a.slice(Math.max(0, start - context), start).map((line) => [" ", line]);
  const tail = a.slice(endA, endA + context).map((line) => [" ", line]);
  const all = [...head, ...ops, ...tail];
  // Long runs of unchanged lines inside the middle shrink to their context.
  const out = [`--- ${from}`, `+++ ${to}`, `@@ line ${Math.max(1, start - context + 1)} @@`];
  let unchanged = [];
  const flush = (last) => {
    if (unchanged.length > context * 2 + 1 && !last) {
      out.push(...unchanged.slice(0, context).map(([, l]) => `  ${l}`), "  ...", ...unchanged.slice(-context).map(([, l]) => `  ${l}`));
    } else out.push(...unchanged.map(([, l]) => `  ${l}`));
    unchanged = [];
  };
  for (const [op, line] of all) {
    if (op === " ") unchanged.push([op, line]);
    else {
      flush(false);
      out.push(`${op} ${line}`);
    }
  }
  flush(true);
  if (out.length > maxLines) return [...out.slice(0, maxLines), `  ... ${out.length - maxLines} more diff lines`];
  return out;
}

// Paths on one side only, a whole subtree on one line when it is large.
function summariseOnly(keys, label) {
  const out = [];
  const byTop = new Map();
  for (const key of keys) {
    const top = key.split("/").slice(0, 3).join("/");
    if (!byTop.has(top)) byTop.set(top, []);
    byTop.get(top).push(key);
  }
  for (const [top, items] of [...byTop].sort()) {
    if (items.length > 6) out.push(`${label} ${top}/... (${items.length} entries)`);
    else for (const item of items) out.push(`${label} ${item}`);
  }
  return out;
}

/** Tree lines: paths on one side only, then a unified diff per differing file. */
export function diffTrees(sh, engine) {
  const onlySh = [...sh.keys()].filter((key) => !engine.has(key)).sort();
  const onlyEngine = [...engine.keys()].filter((key) => !sh.has(key)).sort();
  const changed = [...sh.keys()].filter((key) => engine.has(key) && sh.get(key) !== engine.get(key)).sort();
  const lines = [
    ...summariseOnly(onlySh, `- only ${SIDE_LABEL.sh}:`),
    ...summariseOnly(onlyEngine, `+ only ${SIDE_LABEL.engine}:`),
  ];
  for (const key of changed.slice(0, 25)) {
    lines.push(`~ ${key}`);
    lines.push(...unifiedDiff(sh.get(key).split("\n"), engine.get(key).split("\n"), {
      from: `${SIDE_LABEL.sh}/${key}`, to: `${SIDE_LABEL.engine}/${key}`, maxLines: 60,
    }).map((line) => `    ${line}`));
  }
  if (changed.length > 25) lines.push(`~ ... ${changed.length - 25} more changed files`);
  return lines;
}

/**
 * Compare two runs (each `{ status, tree, calls }` with normalised tree and
 * call lines, and optionally `output`: per step `{stdout, stderr}` line arrays).
 * `ok` is true only when exit status, tree, calls and output all match.
 */
export function diffRuns(a, b) {
  const tree = diffTrees(a.tree, b.tree);
  const calls = unifiedDiff(a.calls, b.calls, { from: `${SIDE_LABEL.sh} calls`, to: `${SIDE_LABEL.engine} calls`, maxLines: 200 });
  const status = a.status === b.status;
  const output = [];
  (a.output || []).forEach((step, i) => {
    for (const stream of ["stdout", "stderr"]) {
      const lines = unifiedDiff(step[stream], b.output[i][stream], {
        from: `${SIDE_LABEL.sh} ${stream}, step ${i + 1}`, to: `${SIDE_LABEL.engine} ${stream}, step ${i + 1}`, maxLines: 80,
      });
      output.push(...lines);
    }
  });
  return { ok: status && tree.length === 0 && calls.length === 0 && output.length === 0, status, tree, calls, output };
}

const tail = (text, lines = 30) => text.trimEnd().split("\n").slice(-lines).map((line) => `    ${line}`).join("\n");

/** A readable report of a diff, with the end of each side's output for context. */
export function formatReport(title, a, b, diff) {
  const parts = [`parity: ${title}`];
  if (!diff.status) parts.push(`exit status: ${SIDE_LABEL.sh} ${a.status}, ${SIDE_LABEL.engine} ${b.status}`);
  if (diff.tree.length) parts.push("file tree:", ...diff.tree.map((line) => `  ${line}`));
  if (diff.calls.length) parts.push("CLI calls:", ...diff.calls.map((line) => `  ${line}`));
  if (diff.output?.length) parts.push("output:", ...diff.output.map((line) => `  ${line}`));
  for (const run of [a, b]) {
    if (!run.stdout && !run.stderr) continue;
    const runs = run.ws && run.ws.impl !== run.side ? ` (running ${SIDE_LABEL[run.ws.impl]})` : "";
    const step = run.shownStep ? `step ${run.shownStep}, ` : "";
    parts.push(`${SIDE_LABEL[run.side]}${runs} (${step}exit ${run.shownStatus ?? run.status}) output, last lines:`);
    if (run.stdout) parts.push("  stdout:", tail(run.stdout));
    if (run.stderr) parts.push("  stderr:", tail(run.stderr));
  }
  return parts.join("\n");
}

/** Normalise stdout for a text comparison (help text): paths and trailing spaces. */
export function normaliseOutput(text, pairs = []) {
  return replaceAll(text, pairs).replace(/[ \t]+$/gmu, "").replace(/\x1b\[[0-9;]*m/gu, "");
}

/**
 * Output lines that differ for a reason outside the installers, each with why.
 * Anything else that differs between the two sides' output is a failure.
 */
export const OUTPUT_IGNORED = Object.freeze([
  // install.sh run on its own (curl | bash, and the parity copy outside the
  // checkout) looks for lib/install beside itself or in an installed shared
  // runtime (install.sh install_lib_dir); with neither it removes nothing and
  // says so. The engine always ships lib/install (installer/layout.mjs ENGINE_FILES), which is
  // what install.sh does when run from a checkout.
  /^!! {1,2}(?:Installer runtime not found; remove the OpenViking hook and MCP entries by hand from:|未找到安装器运行时，请手动移除以下文件中的 OpenViking hook 与 MCP 条目：)/u,
  // bash itself, before install.sh runs, on a machine without the locale a
  // test sets (GitHub's Ubuntu runners have no zh_TW).
  /^bash: warning: setlocale: /u,
]);

/**
 * The "stopped unexpectedly" report up to its exit status. What follows names
 * the failure in each side's own terms: install.sh's ERR trap gives a script
 * line and the bash command (a whole heredoc at times), the engine the step.
 * The report is the last thing either side prints.
 */
function stopReportHead(text) {
  const match = /^ {4}(?:Exit status|状态码): \d+$/mu.exec(text);
  return match ? text.slice(0, match.index + match[0].length + 1) : text;
}

/**
 * One step's stdout or stderr as comparable lines: paths, colours and trailing
 * spaces normalised, and the values that change on every run (npm's timing,
 * backup stamps, the aside suffix of a replaced skill) replaced.
 */
export function normaliseRunOutput(text, pairs = [], ignore = []) {
  return normaliseOutput(stopReportHead(text), pairs)
    // Where each side stages pi's extension before the swap; only a Node
    // stack trace of a failed dependency check shows it.
    .replace(/(\/\.pi\/agent\/)(?:extensions\/openviking\.tmp|\.openviking-extension\.\d+\.tmp)\b/gu, "$1<STAGED>")
    .replace(/\.bak\.\d{8}-\d{6}\b/gu, ".bak.<TIME>")
    .replace(/\.bak\.\d{9,}\b/gu, ".bak.<TIME>")
    .replace(/-\d{13}\b/gu, "-<TIME>")
    .replace(/\b(packages? in )\d+(?:\.\d+)?m?s\b/gu, "$1<TIME>")
    .split("\n")
    .filter((line) => ![...OUTPUT_IGNORED, ...ignore].some((pattern) => pattern.test(line)));
}

/**
 * Run the same steps on both sides and compare. `steps` = `[{ args, env?,
 * input? }]` (or a single `args`/`env`/`input`), run in order in one home per side (an install, then a re-run,
 * then an uninstall, ...). `prepare(home, side)` seeds each home first.
 * Every step's stdout and stderr are compared too (normaliseRunOutput);
 * `outputIgnore` adds line patterns a scenario has a stated reason to skip.
 * Returns `{ ok, runs: {sh, engine}, diff, report, snapshots }`, where each run
 * holds the last step's result plus its tree and normalised calls (all steps).
 * `impls` swaps what a side runs (`{ engine: "sh" }` compares install.sh with
 * itself, the check that the normalisation leaves nothing run-specific).
 * `snapshotAfter: "each"` also compares the trees after every step.
 */
export async function runBoth({
  title = "scenario", steps, args, env, input, fakes = {}, prepare, homeName, ignore = [], snapshotAfter, impls = {},
  outputIgnore = [], hideSystemBins = [],
}, bundle) {
  bundle ??= await stagedBundle();
  steps ??= [{ args, env, input }];
  const runs = {};
  await Promise.all(SIDES.map(async (side) => {
    const ws = createWorkspace(side, { homeName, fakes, label: title, impl: impls[side] || side, hideSystemBins });
    if (prepare) await prepare(ws.home, side, ws);
    const results = [];
    const trees = [];
    for (const step of steps) {
      const result = await runSide(ws, bundle, step.args, step);
      results.push(result);
      if (snapshotAfter === "each") trees.push(snapshot(ws, bundle, { ignore }));
    }
    const pairs = replacementsFor(ws, bundle);
    const last = results[results.length - 1];
    runs[side] = {
      ...last,
      ws,
      results,
      statuses: results.map((r) => r.status),
      tree: snapshot(ws, bundle, { ignore }),
      trees,
      calls: normaliseCalls(results.flatMap((r) => r.calls), { pairs }),
      output: results.map((r) => ({
        stdout: normaliseRunOutput(r.stdout, pairs, outputIgnore),
        stderr: normaliseRunOutput(r.stderr, pairs, outputIgnore),
      })),
      pairs,
    };
  }));
  // Every step's status must match, not only the last one's.
  const steps_ = runs.sh.results.length;
  const a = { ...runs.sh, status: runs.sh.statuses.join(",") };
  const b = { ...runs.engine, status: runs.engine.statuses.join(",") };
  const diff = diffRuns(a, b);
  let firstDiff = runs.sh.statuses.findIndex((status, i) => status !== runs.engine.statuses[i]);
  if (runs.sh.trees.length > 1) {
    diff.tree = [];
    runs.sh.trees.forEach((tree, i) => {
      const stepDiff = diffTrees(tree, runs.engine.trees[i]);
      if (!stepDiff.length) return;
      if (firstDiff < 0 || i < firstDiff) firstDiff = i;
      diff.tree.push(`(after step ${i + 1} of ${steps_})`, ...stepDiff);
    });
    diff.ok = diff.status && diff.tree.length === 0 && diff.calls.length === 0 && diff.output.length === 0;
  }
  if (firstDiff < 0) {
    const i = runs.sh.output.findIndex((step, n) => JSON.stringify(step) !== JSON.stringify(runs.engine.output[n]));
    if (i >= 0) firstDiff = i;
  }
  // The output worth reading is the first step that went differently.
  const shown = firstDiff < 0 ? steps_ - 1 : firstDiff;
  for (const run of [a, b]) {
    const step = run.results[shown];
    Object.assign(run, { stdout: step.stdout, stderr: step.stderr, shownStatus: step.status, shownStep: steps_ > 1 ? shown + 1 : 0 });
  }
  return { ok: diff.ok, runs, diff, report: formatReport(title, a, b, diff) };
}
