/**
 * CodeBuddy Code (@tencent-ai/codebuddy-code).
 *
 * Installed from npm. No login: a custom model in ~/.codebuddy/models.json
 * (an OpenAI-compatible Chat Completions endpoint with its own apiKey) points
 * CodeBuddy at the mock, and `-p --model <id>` runs one headless turn with it.
 *
 * Our hooks are the staged plugin's hooks/hooks.json, which the installer
 * renders with the absolute plugin path (node "C:/.../hook.mjs" <event>
 * codebuddy). CodeBuddy runs a plugin hook command in Git Bash when it finds
 * one (git on PATH -> ..\bin\bash.exe, else a Git Bash on PATH) and in
 * PowerShell otherwise; which PowerShell, and the exact command line, is what
 * this case records (hook-probe.jsonl parentCommand).
 */

import { existsSync, mkdirSync, readdirSync, writeFileSync } from "node:fs";
import path from "node:path";

const VERSION = process.env.OVSMOKE_CODEBUDDY_VERSION || "2.188.1";
const PLUGIN_ID = "openviking-memory@openviking";
const MODEL_ID = "ovsmoke-mock";

function pkgDir(ctx) {
  return ctx.isWindows
    ? path.join(ctx.toolsDir, "node_modules", "@tencent-ai", "codebuddy-code")
    : path.join(ctx.toolsDir, "lib", "node_modules", "@tencent-ai", "codebuddy-code");
}

/** The CLI's own entry, run with this node: no .cmd shim between us and the CJK prompt. */
function cli(ctx, args) {
  return { file: process.execPath, args: [path.join(pkgDir(ctx), "bin", "codebuddy"), ...args] };
}

function configDir(ctx) {
  return path.join(ctx.profile, ".codebuddy");
}

function findFiles(dir, name, out = [], depth = 0) {
  if (depth > 8 || !existsSync(dir)) return out;
  for (const entry of readdirSync(dir, { withFileTypes: true })) {
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) {
      if (entry.name !== "node_modules") findFiles(full, name, out, depth + 1);
    } else if (entry.name === name) out.push(full);
  }
  return out;
}

function streamEvents(stdout) {
  const out = [];
  for (const line of String(stdout).split(/\r?\n/u)) {
    if (!line.trim().startsWith("{")) continue;
    try { out.push(JSON.parse(line)); } catch {}
  }
  return out;
}

export default {
  id: "codebuddy",
  harness: "codebuddy",
  wire: "chat",
  installArgs: [],

  async install(ctx) {
    const npm = ctx.which(ctx.isWindows ? "npm.cmd" : "npm");
    if (!npm) return { ok: false, detail: "npm not on PATH" };
    const result = await ctx.run(npm, ["install", "-g", "--prefix", ctx.toolsDir, "--no-audit", "--no-fund", `@tencent-ai/codebuddy-code@${VERSION}`],
      { timeoutMs: 10 * 60_000, label: "npm install codebuddy-code" });
    if (result.code !== 0) return { ok: false, detail: result.stderr.slice(-2000) };
    // The installer finds `codebuddy` on PATH (codebuddy.cmd on Windows).
    ctx.addPath(ctx.isWindows ? ctx.toolsDir : path.join(ctx.toolsDir, "bin"));
    const { file, args } = cli(ctx, ["--version"]);
    const version = await ctx.run(file, args, { timeoutMs: 120_000, label: "codebuddy --version" });
    ctx.note("codebuddyOnPath", ctx.which(ctx.isWindows ? "codebuddy.cmd" : "codebuddy"));
    return { ok: version.code === 0, version: version.stdout.trim(), detail: version.stderr };
  },

  async configure(ctx) {
    // A custom model: CodeBuddy sends Chat Completions to `url` with `apiKey`, no account needed.
    mkdirSync(configDir(ctx), { recursive: true });
    writeFileSync(path.join(configDir(ctx), "models.json"), `${JSON.stringify({
      models: [{
        id: MODEL_ID, name: "ovsmoke mock", vendor: "OpenAI",
        url: `${ctx.modelUrl}/v1/chat/completions`, apiKey: "sk-ovsmoke-dummy",
        maxInputTokens: 200000, maxOutputTokens: 4096, supportsToolCall: true,
      }],
      availableModels: [MODEL_ID],
    }, null, 2)}\n`);
    ctx.setEnv({ CODEBUDDY_MODEL: MODEL_ID, DISABLE_AUTOUPDATER: "1", DISABLE_TELEMETRY: "1", DISABLE_ERROR_REPORTING: "1" });
  },

  turn(ctx) {
    const { file, args } = cli(ctx, ["-p", ctx.prompt, "--model", MODEL_ID, "--output-format", "stream-json", "--verbose"]);
    return { file, args, timeoutMs: 5 * 60_000 };
  },

  expect: {
    events: [
      { name: "SessionStart (profile read)", method: "GET", path: /^\/api\/v1\/content\/read$/u, query: /profile\.md/u },
      { name: "UserPromptSubmit (recall)", method: "POST", path: /^\/api\/v1\/search\/(search|find|recall)$/u },
      { name: "Stop (capture)", method: "POST", path: /^\/api\/v1\/sessions\/[^/]+\/messages(\/batch)?$/u, containsPrompt: true, containsReply: true },
      { name: "SessionEnd (commit)", method: "POST", path: /^\/api\/v1\/sessions\/[^/]+\/commit$/u },
    ],
    userAgent: /^openviking-memory-codebuddy\//u,
    recallReachesModel: true,
    // Git Bash when the workflow left Git for Windows in place, a PowerShell when it hid it.
    hookParent(ctx) {
      if (!ctx.isWindows) return /(^|\/)(ba|da)?sh$/u;
      return process.env.OVSMOKE_GIT === "hidden" ? /^(powershell|pwsh)\.exe$/iu : process.env.OVSMOKE_GIT === "present" ? /^bash\.exe$/iu : null;
    },
  },

  /** Hook failures CodeBuddy reported in its stream-json events or on stderr. */
  hookErrors(ctx, turn) {
    const out = [];
    for (const event of streamEvents(turn.stdout)) {
      const text = JSON.stringify(event);
      // e.g. {"type":"system","subtype":"informational","level":"warning","content":"UserPromptSubmit operation blocked by hook: ..."}
      if (/blocked by hook|hook.{0,60}(error|failed)|"(exit_code|exitCode)":[1-9]|"outcome":"(error|non_blocking_error)"/iu.test(text)
        && /hook/iu.test(text)) {
        out.push(`stream-json: ${text.slice(0, 600)}`);
      }
    }
    if (/hook.{0,60}(error|failed)/iu.test(turn.stderr)) out.push(`stderr: ${turn.stderr.slice(-800)}`);
    return out;
  },

  observe(ctx, { turn, probes }) {
    const events = streamEvents(turn.stdout);
    ctx.note("codebuddyEventTypes", [...new Set(events.map((e) => `${e.type}${e.subtype ? `/${e.subtype}` : ""}`))]);
    const init = events.find((e) => e.type === "system" && e.subtype === "init");
    if (init) ctx.note("codebuddyInit", { model: init.model, plugins: init.plugins, mcp_servers: init.mcp_servers, cwd: init.cwd });
    ctx.note("codebuddyHookEvents", events.filter((e) => /hook/iu.test(JSON.stringify(e).slice(0, 200))).map((e) => JSON.stringify(e).slice(0, 400)));
    ctx.note("codebuddyStderrHead", turn.stderr.slice(0, 1500));
    // Per hook process: the full parent command line and the shell hints.
    ctx.note("codebuddyHookShells", probes.filter((p) => !p.worker).map((p) => ({
      script: path.basename(String(p.argv?.[0] || "")), args: (p.argv || []).slice(1), parent: p.parent, parentCommand: p.parentCommand,
      env: p.env, psModulePathHasCore: p.psModulePathHasCore, cwd: p.cwd,
    })));
  },

  async uninstall(ctx) {
    // As the installer's next steps print: CodeBuddy's own CLI removes its registration.
    const a = await ctx.run(...Object.values(cli(ctx, ["plugin", "uninstall", PLUGIN_ID])), { label: "codebuddy plugin uninstall" });
    const b = await ctx.run(...Object.values(cli(ctx, ["plugin", "marketplace", "remove", "openviking"])), { label: "codebuddy plugin marketplace remove" });
    ctx.note("codebuddyUninstall", `${a.code} ${a.stdout.trim()} ${a.stderr.trim()} | ${b.code} ${b.stdout.trim()} ${b.stderr.trim()}`.slice(0, 1500));
  },

  writtenFiles(ctx) {
    const dir = configDir(ctx);
    const out = {
      "settings.json": path.join(dir, "settings.json"),
      "models.json": path.join(dir, "models.json"),
      "known_marketplaces.json": path.join(dir, "plugins", "known_marketplaces.json"),
      "installed_plugins.json": path.join(dir, "plugins", "installed_plugins.json"),
    };
    findFiles(path.join(dir, "plugins"), "hooks.json").forEach((file, i) => { out[`hooks-${i}.json`] = file; });
    findFiles(path.join(dir, "plugins"), ".mcp.json").forEach((file, i) => { out[`mcp-${i}.json`] = file; });
    return out;
  },

  collectLogs(ctx) {
    const dir = configDir(ctx);
    for (const name of ["logs", "projects", "debug", "plugins"]) ctx.collect(path.join(dir, name), `codebuddy-${name}`);
  },
};
