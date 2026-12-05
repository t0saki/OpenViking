/**
 * OpenCode 2.
 *
 * Installed from npm (@opencode/cli; the older `opencode-ai` package is
 * OpenCode 1.x, which our plugin no longer supports), pointed at the mock model
 * through a custom OpenAI-compatible provider in ~/.config/opencode/opencode.json
 * (written before the installer runs, so the installer edits a file that already
 * holds user settings), one turn with `opencode run --standalone` (a private
 * server in the same process instead of the background service).
 *
 * There is no hook shell: OpenCode imports the plugin file
 * (~/.config/opencode/plugins/openviking.js -> openviking/index.mjs) into
 * opencode.exe and calls its hooks in-process. The only process OpenCode starts
 * for us is the MCP server (`node <plugin>/servers/mcp-proxy.mjs`), so the
 * evidence is (a) the mock OpenViking's request log, written by code that only
 * runs inside opencode.exe, (b) OpenCode's own log lines about the plugin, and
 * (c) the probe line of the MCP proxy, whose parent must be opencode.exe itself.
 */

import { existsSync, mkdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import path from "node:path";

const VERSION = process.env.OVSMOKE_OPENCODE_VERSION || "2.4.5";
const PROVIDER = "ovmock";
const MODEL = "gpt-mock";
const IS_WINDOWS = process.platform === "win32";
const COMMIT = { name: "dispose (commit)", method: "POST", path: /^\/api\/v1\/sessions\/[^/]+\/commit$/u };

function opencodeExe(ctx) {
  const pkg = ctx.isWindows
    ? path.join(ctx.toolsDir, "node_modules", "@opencode", "cli")
    : path.join(ctx.toolsDir, "lib", "node_modules", "@opencode", "cli");
  return path.join(pkg, "bin", "opencode.exe");
}

function configDir(ctx) {
  return path.join(ctx.profile, ".config", "opencode");
}

function pluginLog(ctx) {
  return path.join(configDir(ctx), "openviking");
}

/** OpenCode's log lines (--print-logs) that mention a plugin. */
function pluginLogLines(text) {
  return String(text || "").split(/\r?\n/u).filter((line) => /plugin/iu.test(line) && !/watcher/u.test(line));
}

export default {
  id: "opencode",
  harness: "opencode",
  wire: "chat",
  installArgs: [],

  async install(ctx) {
    const npm = ctx.which(ctx.isWindows ? "npm.cmd" : "npm");
    if (!npm) return { ok: false, detail: "npm not on PATH" };
    const result = await ctx.run(npm, ["install", "-g", "--prefix", ctx.toolsDir, "--no-audit", "--no-fund", `@opencode/cli@${VERSION}`],
      { timeoutMs: 10 * 60_000, label: "npm install @opencode/cli" });
    if (result.code !== 0) return { ok: false, detail: result.stderr.slice(-2000) };
    // The installer finds `opencode` on PATH (the npm shim: opencode.cmd on Windows).
    ctx.addPath(ctx.isWindows ? ctx.toolsDir : path.join(ctx.toolsDir, "bin"));
    const version = await ctx.run(opencodeExe(ctx), ["--version"], { timeoutMs: 120_000, label: "opencode --version" });
    ctx.note("opencodeExe", opencodeExe(ctx));
    ctx.note("opencodeOnPath", ctx.which("opencode"));
    return { ok: version.code === 0, version: version.stdout.trim(), detail: version.stderr };
  },

  async configure(ctx) {
    // A custom OpenAI-compatible provider at the mock: no login, no credential store.
    const config = {
      $schema: "https://opencode.ai/config.json",
      providers: {
        [PROVIDER]: {
          name: PROVIDER,
          package: "@opencode/ai/providers/openai-compatible",
          settings: { baseURL: `${ctx.modelUrl}/v1`, apiKey: "sk-ovsmoke-dummy" },
          models: { [MODEL]: { name: MODEL } },
        },
      },
    };
    const file = path.join(configDir(ctx), "opencode.json");
    mkdirSync(configDir(ctx), { recursive: true });
    writeFileSync(file, `${JSON.stringify(config, null, 2)}\n`);
    ctx.setEnv({
      OPENCODE_DISABLE_AUTOUPDATE: "1",
      OPENCODE_DISABLE_SHARE: "1",
      OPENCODE_DISABLE_MODELS_FETCH: "1",
    });
  },

  turn(ctx) {
    return {
      file: opencodeExe(ctx),
      args: ["run", "--standalone", "--print-logs", "--log-level", "debug", "--archived", "-m", `${PROVIDER}/${MODEL}`, ctx.prompt],
      timeoutMs: 5 * 60_000,
    };
  },

  expect: {
    events: [
      // session.created: the start context (profile.md and the skill catalog).
      { name: "session.created (profile read)", method: "GET", path: /^\/api\/v1\/content\/read$/u, query: /profile\.md/u },
      // prompt hook: recall.
      { name: "prompt (recall)", method: "POST", path: /^\/api\/v1\/search\/(search|find|recall)$/u },
      // execution ended: the turn is captured into the session.
      { name: "execution.ended (capture)", method: "POST", path: /^\/api\/v1\/sessions\/[^/]+\/messages(\/batch)?$/u, containsPrompt: true, containsReply: true },
      // Plugin dispose at the end of `opencode run` commits the session, but only where the
      // standalone server gets SIGTERM. On Windows OpenCode 2.4.5 stops it with
      // `taskkill /pid <pid> /T /F` (its child-process spawner's win32 branch), so the server
      // never shuts down, the plugin is never disposed and no commit is sent. Checked off
      // Windows; recorded as the observation disposeCommit on Windows.
      ...(IS_WINDOWS ? [] : [COMMIT]),
    ],
    userAgent: /^openviking-memory-opencode\//u,
    recallReachesModel: true,
    // No hook process exists; the MCP proxy's parent is checked in observe().
    hookParent: () => null,
  },

  hookErrors(ctx, turn) {
    const out = [];
    for (const line of pluginLogLines(turn.stderr)) {
      if (/level=(ERROR|WARN)/u.test(line)) out.push(`opencode log: ${line.slice(0, 600)}`);
    }
    const dir = pluginLog(ctx);
    for (const name of ["opencode-plugin.log", "openviking-memory.log"]) {
      const file = path.join(dir, name);
      if (!existsSync(file)) continue;
      for (const line of readFileSync(file, "utf8").split(/\r?\n/u)) {
        if (/"?level"?\s*[:=]\s*"?(WARN|ERROR)|\b(WARN|ERROR)\b/u.test(line) && !/ECONNREFUSED/u.test(line)) out.push(`${name}: ${line.slice(0, 600)}`);
      }
    }
    return out;
  },

  observe(ctx, { turn, probes, debug, ovEntries }) {
    const commits = ovEntries.filter((e) => e.method === COMMIT.method && COMMIT.path.test(e.path));
    const shutdown = String(turn.stderr).split(/\r?\n/u).filter((l) => /shutdown|dispose/iu.test(l)).map((l) => l.slice(0, 300));
    ctx.note("disposeCommit", commits.length ? `sent (${commits.length})` : "not sent (the plugin was not disposed)");
    ctx.note("serverShutdownLines", shutdown);
    ctx.note("pluginHookStages", [...new Set(debug.map((l) => `${l.hook} ${l.stage}`))]);
    ctx.note("opencodePluginLogLines", pluginLogLines(turn.stderr).slice(0, 40).map((l) => l.slice(0, 500)));
    const proxies = probes.filter((p) => !p.worker && /mcp-proxy\.mjs$/u.test(String(p.argv?.[1] || p.argv?.[0] || "")));
    ctx.note("mcpProxyProcesses", proxies.map((p) => ({ parent: p.parent, parentCommand: String(p.parentCommand || "").slice(0, 600), argv: p.argv, cwd: p.cwd })));
    const others = probes.filter((p) => !p.worker && !proxies.includes(p));
    if (others.length) ctx.note("otherNodeProcesses", others.map((p) => ({ parent: p.parent, argv: p.argv })));
    // Where OpenCode loaded the plugin from: its own log, which names the file it imported.
    const loaded = pluginLogLines(turn.stderr).filter((l) => /openviking/iu.test(l));
    ctx.note("pluginLoadLines", loaded.slice(0, 10).map((l) => l.slice(0, 500)));
    if (ctx.isWindows && proxies.length) {
      ctx.check("the MCP proxy was started by opencode.exe directly (no shell)", proxies.every((p) => /^opencode\.exe$/iu.test(String(p.parent))),
        proxies.map((p) => `${p.parent}: ${p.parentCommand}`).join("\n"));
    }
  },

  async uninstall(ctx) {
    // The installer leaves OpenCode alone on --uninstall (installer/hosts/opencode.mjs);
    // these are the steps its next steps print.
    const dir = configDir(ctx);
    rmSync(path.join(dir, "plugins", "openviking"), { recursive: true, force: true });
    rmSync(path.join(dir, "plugins", "openviking.js"), { force: true });
    const file = path.join(dir, "opencode.json");
    const config = JSON.parse(readFileSync(file, "utf8"));
    if (config.mcp) delete config.mcp.openviking;
    writeFileSync(file, `${JSON.stringify(config, null, 2)}\n`);
    ctx.check("OpenCode plugin files and mcp.openviking removed by hand", !existsSync(path.join(dir, "plugins", "openviking.js")), "");
  },

  writtenFiles(ctx) {
    const dir = configDir(ctx);
    return {
      "opencode.json": path.join(dir, "opencode.json"),
      "plugins-openviking.js": path.join(dir, "plugins", "openviking.js"),
      "plugin-package.json": path.join(dir, "plugins", "openviking", "package.json"),
    };
  },

  async collectLogs(ctx) {
    ctx.collect(pluginLog(ctx), "opencode-plugin-data");
    ctx.collect(path.join(ctx.profile, ".local", "share", "opencode", "log"), "opencode-log");
    ctx.collect(path.join(ctx.profile, "AppData", "Local", "opencode"), "opencode-localappdata");
    const paths = await ctx.run(opencodeExe(ctx), ["debug", "paths"], { timeoutMs: 60_000, label: "opencode debug paths" });
    ctx.note("opencodePaths", paths.stdout.trim());
  },
};
