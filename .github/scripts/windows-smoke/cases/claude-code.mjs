/**
 * Claude Code: the reference case.
 *
 * Installed from npm (@anthropic-ai/claude-code; its postinstall puts the
 * native claude.exe in place), pointed at the mock model with
 * ANTHROPIC_BASE_URL and a dummy ANTHROPIC_API_KEY (API-key mode, no login),
 * one turn with `claude -p`. Our hooks are the plugin's hooks/hooks.json in
 * shell form (node "${CLAUDE_PLUGIN_ROOT}/scripts/hook.mjs" <Event> claude-code).
 * Claude Code runs shell-form hooks in Git Bash when it finds one and in
 * PowerShell otherwise, so the parent of every hook process is checked
 * against what the workflow set up (OVSMOKE_GIT).
 */

import { existsSync, readdirSync } from "node:fs";
import path from "node:path";

const VERSION = process.env.OVSMOKE_CLAUDE_VERSION || "2.1.337";
const PLUGIN_ID = "openviking-memory@openviking";

function claudeExe(ctx) {
  const pkg = ctx.isWindows
    ? path.join(ctx.toolsDir, "node_modules", "@anthropic-ai", "claude-code")
    : path.join(ctx.toolsDir, "lib", "node_modules", "@anthropic-ai", "claude-code");
  return path.join(pkg, "bin", ctx.isWindows ? "claude.exe" : "claude.exe");
}

function claudeDir(ctx) {
  return path.join(ctx.profile, ".claude");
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

export default {
  id: "claude-code",
  harness: "claude",
  wire: "anthropic",
  installArgs: ["--statusline"],

  async install(ctx) {
    const npm = ctx.which(ctx.isWindows ? "npm.cmd" : "npm");
    if (!npm) return { ok: false, detail: "npm not on PATH" };
    const result = await ctx.run(npm, ["install", "-g", "--prefix", ctx.toolsDir, "--no-audit", "--no-fund", `@anthropic-ai/claude-code@${VERSION}`],
      { timeoutMs: 10 * 60_000, label: "npm install claude-code" });
    if (result.code !== 0) return { ok: false, detail: result.stderr.slice(-2000) };
    // Where npm -g puts the shims: the prefix itself on Windows, <prefix>/bin elsewhere.
    ctx.addPath(ctx.isWindows ? ctx.toolsDir : path.join(ctx.toolsDir, "bin"));
    const version = await ctx.run(claudeExe(ctx), ["--version"], { timeoutMs: 120_000, label: "claude --version" });
    ctx.note("claudeExe", claudeExe(ctx));
    ctx.note("claudeOnPath", ctx.which("claude"));
    return { ok: version.code === 0, version: version.stdout.trim(), detail: version.stderr };
  },

  async configure(ctx) {
    // API-key mode against the mock: no login, no network beyond 127.0.0.1.
    ctx.setEnv({
      ANTHROPIC_BASE_URL: ctx.modelUrl,
      ANTHROPIC_API_KEY: "sk-ant-ovsmoke-dummy",
      CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC: "1",
      DISABLE_AUTOUPDATER: "1",
      DISABLE_TELEMETRY: "1",
      DISABLE_ERROR_REPORTING: "1",
    });
  },

  turn(ctx) {
    return {
      file: claudeExe(ctx),
      args: ["-p", ctx.prompt, "--output-format", "stream-json", "--verbose", "--include-hook-events",
        "--debug-file", path.join(ctx.artifacts, `claude-debug-${Date.now()}.log`)],
      timeoutMs: 5 * 60_000,
    };
  },

  expect: {
    events: [
      // SessionStart: the profile block reads profile.md and the skill catalog (lib/profile-inject.mjs).
      { name: "SessionStart (profile read)", method: "GET", path: /^\/api\/v1\/content\/read$/u, query: /profile\.md/u },
      // UserPromptSubmit: recall (search/search answers 503 here, so find follows).
      { name: "UserPromptSubmit (recall)", method: "POST", path: /^\/api\/v1\/search\/(search|find|recall)$/u },
      // Stop: the turn is captured into the session.
      { name: "Stop (capture)", method: "POST", path: /^\/api\/v1\/sessions\/[^/]+\/messages(\/batch)?$/u, containsPrompt: true, containsReply: true },
      // SessionEnd: the session is committed.
      { name: "SessionEnd (commit)", method: "POST", path: /^\/api\/v1\/sessions\/[^/]+\/commit$/u },
    ],
    userAgent: /^openviking-memory-claude-code\//u,
    recallReachesModel: true,
    // Git Bash when the workflow left Git for Windows in place, PowerShell when it hid it.
    hookParent(ctx) {
      if (!ctx.isWindows) return /(^|\/)(ba|da)?sh$/u;
      return process.env.OVSMOKE_GIT === "hidden" ? /^(powershell|pwsh)\.exe$/iu : process.env.OVSMOKE_GIT === "present" ? /^bash\.exe$/iu : null;
    },
  },

  /** Hook failures Claude Code reported in its stream-json events or its debug log. */
  hookErrors(ctx, turn) {
    const out = [];
    for (const line of turn.stdout.split(/\r?\n/u)) {
      if (!line.trim().startsWith("{")) continue;
      let event;
      try { event = JSON.parse(line); } catch { continue; }
      if (event.type === "system" && /hook/u.test(String(event.subtype))) {
        const failed = (event.exit_code !== undefined && event.exit_code !== 0) || event.outcome === "error" || event.outcome === "non_blocking_error";
        if (failed) out.push(`stream-json ${event.subtype}: ${line.slice(0, 600)}`);
      }
    }
    if (/hook.{0,40}(error|failed)/iu.test(turn.stderr)) out.push(`stderr: ${turn.stderr.slice(-800)}`);
    return out;
  },

  afterInstall(ctx, { install }) {
    // Claude Code >= 2.1.224 is first offered the docs site's URL marketplace. Its archive entry
    // must be https and not loopback (Claude Code refuses http://127.0.0.1), so here the installer
    // always takes its directory fallback (~/.openviking/memory-plugin-marketplace): same hooks.json,
    // another plugin root. Recorded, not checked.
    ctx.note("claudeMarketplace", /falling back to the archive directory/u.test(install.stdout)
      ? "directory fallback (URL marketplace refused, expected with a loopback mock)" : "URL marketplace");
  },

  observe(ctx, { turn }) {
    const warnings = [];
    for (const line of turn.stdout.split(/\r?\n/u)) {
      try {
        const event = JSON.parse(line);
        if (event.type === "system" && event.subtype === "informational") warnings.push(`${event.level || ""} ${event.tag || ""}: ${event.content}`);
        if (event.type === "system" && event.subtype === "init") {
          ctx.note("claudeInit", { powershell_path: event.powershell_path, mcp_servers: event.mcp_servers, plugins: (event.plugins || []).filter((p) => !/builtin/u.test(p.path)) });
        }
      } catch {}
    }
    ctx.note("claudeInformational", warnings);
    const hookEvents = [];
    for (const line of turn.stdout.split(/\r?\n/u)) {
      try {
        const event = JSON.parse(line);
        if (event.type === "system" && /hook/u.test(String(event.subtype))) {
          hookEvents.push(`${event.subtype} ${event.hook_event || event.hook_event_name || ""} ${event.hook_name || ""} exit=${event.exit_code ?? ""} ${event.outcome ?? ""}`.trim());
        }
      } catch {}
    }
    ctx.note("claudeHookEvents", hookEvents);
  },

  async uninstall(ctx) {
    // The installer leaves Claude Code to its own CLI (installer/hosts/claude.mjs uninstall); these are the
    // commands its next steps print.
    const exe = claudeExe(ctx);
    const a = await ctx.run(exe, ["plugin", "uninstall", PLUGIN_ID], { label: "claude plugin uninstall" });
    const b = await ctx.run(exe, ["plugin", "marketplace", "remove", "openviking"], { label: "claude plugin marketplace remove" });
    ctx.check("claude plugin uninstall / marketplace remove", a.code === 0 && b.code === 0, `${a.code} ${a.stderr} ${b.code} ${b.stderr}`);
  },

  writtenFiles(ctx) {
    const dir = claudeDir(ctx);
    const out = {
      "settings.json": path.join(dir, "settings.json"),
      "claude.json": path.join(ctx.profile, ".claude.json"),
      "known_marketplaces.json": path.join(dir, "plugins", "known_marketplaces.json"),
      "installed_plugins.json": path.join(dir, "plugins", "installed_plugins.json"),
    };
    findFiles(path.join(dir, "plugins"), "hooks.json").forEach((file, i) => { out[`hooks-${i}.json`] = file; });
    return out;
  },

  collectLogs(ctx) {
    ctx.collect(path.join(claudeDir(ctx), "projects"), "claude-projects");
    ctx.collect(path.join(claudeDir(ctx), "debug"), "claude-debug-dir");
  },
};
