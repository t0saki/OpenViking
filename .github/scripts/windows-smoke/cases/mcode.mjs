/**
 * MiniMax Code (@minimax-ai/code).
 *
 * Installed from npm and run as `node <pkg>/cli.js` (no mcode.cmd shim between
 * us and the CJK prompt). No login: `mcode provider add` registers a custom
 * Anthropic Messages provider at the mock (POST /v1/messages SSE and
 * /v1/messages/count_tokens) whose key is read from MOCKKEY, and `--use` makes
 * it the default model. One turn with `mcode exec --no-ptc`: it fires
 * SessionStart, UserPromptSubmit and Stop, never SessionEnd, so no commit is
 * expected.
 *
 * Our hooks are user hooks in $MINIMAX_DATA_DIR/hooks.json (the installer also
 * sets its top-level "enabled": true), our MCP server is in
 * $MINIMAX_DATA_DIR/mcp.json. mcode 0.8.9 runs a user hook with Node's
 * shell: true, on Windows `%ComSpec% /d /s /c "<commandWindows ?? command>"`,
 * so the hook's parent must be cmd.exe in both git modes.
 *
 * A hook process gets an allowlisted environment only (PATH, PATHEXT, HOME,
 * USERPROFILE, APPDATA, LOCALAPPDATA, SystemRoot, ComSpec, TEMP, TMP, ... plus
 * MINIMAX_HOOKS_DIR / MINIMAX_HOOKS_DATA / *_PROJECT_DIR). NODE_OPTIONS and
 * OPENVIKING_* never reach it, so the driver's hook probe and hook debug log
 * stay empty for hooks (they still see the MCP proxy, which gets the full
 * environment): expect.hookParent is null and the hook parent is checked from
 * process-start events instead (the watcher cases/codebuddy.mjs uses). Hook
 * failures come from mcode's own runtime log, where a failing handler is
 * logged as "Plugin hook command failed open {code: HOOK_...}".
 */

import { existsSync, readFileSync, readdirSync, writeFileSync } from "node:fs";
import path from "node:path";

import { readWatch, startWatcher, watchFiles } from "./codebuddy.mjs";

const VERSION = process.env.OVSMOKE_MCODE_VERSION || "0.8.9";
const PROVIDER = "mock";
const MODEL = "mock-model";

const dataDir = (ctx) => path.join(ctx.profile, ".minimax");
const hooksFile = (ctx) => path.join(dataDir(ctx), "hooks.json");
const mcpFile = (ctx) => path.join(dataDir(ctx), "mcp.json");
const runtimeLogs = (ctx) => path.join(dataDir(ctx), "v2", "observability", "logs");

function pkgDir(ctx) {
  return ctx.isWindows
    ? path.join(ctx.toolsDir, "node_modules", "@minimax-ai", "code")
    : path.join(ctx.toolsDir, "lib", "node_modules", "@minimax-ai", "code");
}

/** The CLI's own entry, run with this node. */
function cli(ctx, args) {
  return { file: process.execPath, args: [path.join(pkgDir(ctx), "cli.js"), ...args] };
}

function readJson(file) {
  try { return JSON.parse(readFileSync(file, "utf8")); } catch { return null; }
}

/** Our handlers in hooks.json: the ones that name the integration's runtime. */
function ourHandlers(json) {
  const out = [];
  for (const [event, groups] of Object.entries(json?.hooks || {})) {
    for (const group of Array.isArray(groups) ? groups : []) {
      for (const handler of Array.isArray(group?.hooks) ? group.hooks : [group]) {
        if (/agent-integrations|openviking/iu.test(JSON.stringify(handler))) out.push({ event, ...handler });
      }
    }
  }
  return out;
}

/** Lines of mcode's runtime logs that report a hook failure. */
function hookFailureLines(ctx) {
  const dir = runtimeLogs(ctx);
  const out = [];
  if (!existsSync(dir)) return out;
  for (const name of readdirSync(dir)) {
    if (!name.endsWith(".log")) continue;
    for (const line of readFileSync(path.join(dir, name), "utf8").split(/\r?\n/u)) {
      if (/failed open|HOOK_(TIMEOUT|PROCESS_EXITED|PROCESS_ERROR|INVALID_OUTPUT|HANDLER_UNSUPPORTED|SCHEMA_INVALID)/u.test(line)) out.push(`${name}: ${line.slice(0, 600)}`);
    }
  }
  return out;
}

export default {
  id: "mcode",
  harness: "mcode",
  wire: "anthropic",
  installArgs: [],

  async install(ctx) {
    const npm = ctx.which(ctx.isWindows ? "npm.cmd" : "npm");
    if (!npm) return { ok: false, detail: "npm not on PATH" };
    // The package's postinstall (verify-native-install.mjs) loads better-sqlite3 and fails the install when it cannot.
    const result = await ctx.run(npm, ["install", "-g", "--prefix", ctx.toolsDir, "--no-audit", "--no-fund", "--foreground-scripts", `@minimax-ai/code@${VERSION}`],
      { timeoutMs: 10 * 60_000, label: "npm install @minimax-ai/code" });
    if (result.code !== 0) return { ok: false, detail: (result.stdout + result.stderr).slice(-2000) };
    // The installer detects mcode on PATH (mcode.cmd on Windows).
    ctx.addPath(ctx.isWindows ? ctx.toolsDir : path.join(ctx.toolsDir, "bin"));
    const { file, args } = cli(ctx, ["--version"]);
    const version = await ctx.run(file, args, { timeoutMs: 120_000, label: "mcode --version" });
    ctx.note("mcodeOnPath", ctx.which(ctx.isWindows ? "mcode.cmd" : "mcode"));
    return { ok: version.code === 0, version: version.stdout.trim(), detail: version.stderr };
  },

  async configure(ctx) {
    // MOCKKEY must be set when the provider is added: mcode reads it then.
    ctx.setEnv({ MINIMAX_DATA_DIR: dataDir(ctx), MOCKKEY: "sk-ovsmoke-dummy" });
    const { file, args } = cli(ctx, ["provider", "add", "--name", PROVIDER, "--base-url", ctx.modelUrl, "--model", MODEL,
      "--api-key-env", "MOCKKEY", "--context-limit", "200000", "--output-limit", "8000", "--use"]);
    const added = await ctx.run(file, args, { timeoutMs: 120_000, label: "mcode provider add" });
    ctx.check("mcode provider add", added.code === 0, `exit ${added.code}\n${added.stdout}\n${added.stderr}`);
  },

  afterInstall(ctx) {
    // What mcode needs from the hooks file on Windows: "enabled": true, and handlers without `args` or `shell`
    // (either makes a handler HOOK_HANDLER_UNSUPPORTED in this file format).
    const json = readJson(hooksFile(ctx));
    const handlers = ourHandlers(json);
    ctx.note("mcodeHookHandlers", handlers.map((h) => ({ event: h.event, command: h.command, commandWindows: h.commandWindows, timeout: h.timeout })));
    ctx.check("hooks.json: \"enabled\": true", json?.enabled === true, JSON.stringify(json).slice(0, 600));
    const bad = handlers.filter((h) => h.type !== "command" || "args" in h || "shell" in h || !(Number.isInteger(h.timeout) && h.timeout >= 1 && h.timeout <= 10));
    ctx.check("hooks.json: our handlers are plain command handlers mcode accepts", handlers.length > 0 && bad.length === 0, JSON.stringify(bad).slice(0, 1500));
  },

  async turn(ctx) {
    if (ctx.isWindows && !ctx.watcherStarted) {
      ctx.watcherStarted = true;
      await startWatcher(ctx);
    }
    const { file, args } = cli(ctx, ["exec", "--no-ptc", ctx.prompt]);
    return { file, args, timeoutMs: 5 * 60_000 };
  },

  expect: {
    events: [
      { name: "SessionStart (profile read)", method: "GET", path: /^\/api\/v1\/content\/read$/u, query: /profile\.md/u },
      { name: "UserPromptSubmit (recall)", method: "POST", path: /^\/api\/v1\/search\/(search|find|recall)$/u },
      { name: "Stop (capture)", method: "POST", path: /^\/api\/v1\/sessions\/[^/]+\/messages(\/batch)?$/u, containsPrompt: true, containsReply: true },
      // No SessionEnd: `mcode exec` never fires it (0.8.9), so there is no commit.
    ],
    userAgent: /^openviking-memory-mcode\//u,
    recallReachesModel: true,
    // mcode gives hooks an allowlisted environment: NODE_OPTIONS (the probe) never reaches them. Checked in observe().
    hookParent() { return null; },
  },

  hookErrors(ctx, turn) {
    const out = hookFailureLines(ctx);
    if (/hook.{0,60}(error|failed|timed out)/iu.test(turn.stderr)) out.push(`stderr: ${turn.stderr.slice(-800)}`);
    return out;
  },

  observe(ctx, { turn }) {
    ctx.note("mcodeStderrHead", turn.stderr.slice(0, 1500));
    // hookErrors() reads this directory; without it "no hook error" would pass on nothing.
    ctx.check("mcode runtime log directory exists", existsSync(runtimeLogs(ctx)), runtimeLogs(ctx));
    if (!ctx.isWindows) return;
    try { writeFileSync(watchFiles(ctx).stop, "stop"); } catch {}
    const rows = readWatch(ctx).filter((w) => w.pid);
    const starts = rows.filter((w) => w.kind === "start");
    const name = new Map(starts.map((w) => [w.pid, w.name]));
    const ppid = new Map(starts.map((w) => [w.pid, w.ppid]));
    const isNode = (pid) => /^node\.exe$/iu.test(String(name.get(pid)));
    // Started, through processes seen starting during the turn, by this driver: mcode may start more node.exe of its own.
    const underDriver = (pid) => {
      for (let p = pid, i = 0; i < 8 && p !== undefined; p = ppid.get(p), i += 1) {
        if (p === process.pid) return true;
        if (!name.has(p)) return false;
      }
      return false;
    };
    // A hook process: a node.exe started by a shell (not by node: the MCP proxy and the capture worker are).
    const hooks = starts.filter((w) => isNode(w.pid) && name.has(w.ppid) && !isNode(w.ppid) && underDriver(w.ppid));
    const chain = (w) => {
      const out = [];
      for (let p = w.pid, i = 0; i < 8 && p !== undefined && p !== process.pid; p = ppid.get(p), i += 1) out.push(`${name.get(p) || "?"}(${p})`);
      return `${out.join(" <- ")} <- driver`;
    };
    ctx.note("hookProcessTree", hooks.map(chain));
    ctx.check("process-start events: every hook node process was started by cmd.exe", hooks.length >= 3 && hooks.every((w) => /^cmd\.exe$/iu.test(String(name.get(w.ppid)))),
      hooks.map(chain).join("\n") || `no node.exe under a shell among ${starts.length} process starts`);
    // The polls carry command lines: the hook's, and cmd.exe's (how mcode quoted the command).
    const polls = rows.filter((w) => w.kind === "poll" && /^node\.exe$/iu.test(String(w.name)) && /(hook|uri-guard)\.mjs"?\s+[a-z]/u.test(String(w.commandLine)));
    ctx.note("hookShellWatch", polls.map((w) => ({ hook: w.commandLine, parent: `${w.parentName}: ${w.parentCommandLine}` })));
    const polledBad = polls.filter((w) => w.parentName && !/^cmd\.exe$/iu.test(String(w.parentName)));
    // Best effort: a short hook can fall between polls, so an empty list proves nothing; the check above is the real one.
    ctx.check("polled hook command lines: no hook under another parent", polledBad.length === 0, polledBad.map((w) => `${w.parentName}: ${w.parentCommandLine}`).join("\n"));
  },

  uninstall(ctx) {
    // The installer removes mcode itself (catalog uninstall: "installer"): only our entries go, "enabled" is put back.
    const hooks = readJson(hooksFile(ctx));
    const mcp = readJson(mcpFile(ctx));
    ctx.check("after uninstall: no OpenViking hook or MCP server left, \"enabled\" put back",
      ourHandlers(hooks).length === 0 && !mcp?.mcpServers?.openviking && hooks?.enabled !== true,
      `hooks.json: ${JSON.stringify(hooks).slice(0, 600)}\nmcp.json: ${JSON.stringify(mcp).slice(0, 600)}`);
  },

  writtenFiles(ctx) {
    return {
      "hooks.json": hooksFile(ctx),
      "mcp.json": mcpFile(ctx),
      "config.yaml": path.join(dataDir(ctx), "config.yaml"),
      "integration.json": path.join(ctx.profile, ".openviking", "agent-integrations", "mcode", "integration.json"),
    };
  },

  collectLogs(ctx) {
    ctx.collect(runtimeLogs(ctx), "mcode-runtime-logs");
    ctx.collect(path.join(dataDir(ctx), "skills"), "mcode-skills");
  },
};
