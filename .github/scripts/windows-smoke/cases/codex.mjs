/**
 * Codex CLI.
 *
 * Installed from npm (@openai/codex; the native codex.exe ships in the
 * platform package @openai/codex-win32-x64 under vendor/), pointed at the mock
 * model with a custom model provider in %USERPROFILE%\.codex\config.toml
 * (wire_api "responses", env_key with a dummy key: no ChatGPT login, no
 * OpenAI key), one turn with `codex exec`.
 *
 * Our hooks are the plugin's hosts/codex/hooks.json, registered through the
 * plugin manifest: node "${PLUGIN_ROOT}/scripts/hook.mjs" <Event> codex.
 * Codex runs plugin hooks only once the user has trusted them in /hooks; a
 * headless smoke cannot click that, so the turn passes
 * --dangerously-bypass-hook-trust (the CLI's own switch for automation,
 * "Run enabled hooks without requiring persisted hook trust for this
 * invocation"). Everything else is the path a user's session takes.
 */

import { existsSync, mkdirSync, readFileSync, readdirSync, writeFileSync } from "node:fs";
import path from "node:path";

const VERSION = process.env.OVSMOKE_CODEX_VERSION || "0.174.0";
const PLUGIN_ID = "openviking-memory@openviking";
const PROVIDER = "ovsmoke";
const KEY_ENV = "OVSMOKE_MODEL_KEY";

function findFiles(dir, name, out = [], depth = 0) {
  if (depth > 10 || !existsSync(dir)) return out;
  for (const entry of readdirSync(dir, { withFileTypes: true })) {
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) findFiles(full, name, out, depth + 1);
    else if (entry.name === name) out.push(full);
  }
  return out;
}

function codexPkg(ctx) {
  return ctx.isWindows
    ? path.join(ctx.toolsDir, "node_modules", "@openai", "codex")
    : path.join(ctx.toolsDir, "lib", "node_modules", "@openai", "codex");
}

/** The native binary itself (not the npm node shim), so the hook shell's parent is codex.exe. */
function codexExe(ctx) {
  const name = ctx.isWindows ? "codex.exe" : "codex";
  const found = findFiles(path.join(codexPkg(ctx), "node_modules"), name).filter((f) => /vendor/u.test(f));
  return found[0] || "";
}

function codexHome(ctx) {
  return path.join(ctx.profile, ".codex");
}

export default {
  id: "codex",
  harness: "codex",
  wire: "responses",
  installArgs: [],

  async install(ctx) {
    const npm = ctx.which(ctx.isWindows ? "npm.cmd" : "npm");
    if (!npm) return { ok: false, detail: "npm not on PATH" };
    const result = await ctx.run(npm, ["install", "-g", "--prefix", ctx.toolsDir, "--no-audit", "--no-fund", `@openai/codex@${VERSION}`],
      { timeoutMs: 10 * 60_000, label: "npm install codex" });
    if (result.code !== 0) return { ok: false, detail: result.stderr.slice(-2000) };
    // npm -g shims: the prefix itself on Windows (codex.cmd / codex.ps1), <prefix>/bin elsewhere.
    ctx.addPath(ctx.isWindows ? ctx.toolsDir : path.join(ctx.toolsDir, "bin"));
    const exe = codexExe(ctx);
    if (!exe) return { ok: false, detail: `no native codex binary under ${codexPkg(ctx)}` };
    const version = await ctx.run(exe, ["--version"], { timeoutMs: 120_000, label: "codex --version" });
    ctx.note("codexExe", exe);
    ctx.note("codexOnPath", ctx.which("codex"));
    return { ok: version.code === 0, version: version.stdout.trim(), detail: version.stderr };
  },

  async configure(ctx) {
    // A custom provider on the Responses wire with a dummy key from the environment: no login.
    // Written before the installer runs; the installer only adds its own tables to this file.
    const home = codexHome(ctx);
    mkdirSync(home, { recursive: true });
    const toml = [
      `model = "gpt-mock"`,
      `model_provider = "${PROVIDER}"`,
      `check_for_update_on_startup = false`,
      ``,
      `[model_providers.${PROVIDER}]`,
      `name = "ovsmoke mock"`,
      `base_url = ${JSON.stringify(`${ctx.modelUrl}/v1`)}`,
      `wire_api = "responses"`,
      `env_key = "${KEY_ENV}"`,
      `request_max_retries = 0`,
      `stream_max_retries = 0`,
      ``,
      `[analytics]`,
      `enabled = false`,
      ``,
      `[feedback]`,
      `enabled = false`,
      ``,
    ].join("\n");
    writeFileSync(path.join(home, "config.toml"), toml);
    // CODEX_HOME is set explicitly: on Windows Codex finds its home through the shell's known
    // Profile folder, not USERPROFILE (run 47454552515: it read C:\Users\runneradmin\.codex while
    // the installer, following USERPROFILE, wrote into the smoke profile). Both honor CODEX_HOME.
    ctx.setEnv({ [KEY_ENV]: "sk-ovsmoke-dummy", CODEX_HOME: home, RUST_LOG: "codex_hooks=debug,codex_core::hook_runtime=debug,warn" });
  },

  turn(ctx) {
    return {
      file: codexExe(ctx),
      args: ["exec", "--json", "--skip-git-repo-check", "--sandbox", "read-only", "--dangerously-bypass-hook-trust",
        "--output-last-message", path.join(ctx.artifacts, `codex-last-message-${Date.now()}.txt`), ctx.prompt],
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
      // SessionEnd (Codex >= 0.145, at exec shutdown, detached): the session is committed.
      { name: "SessionEnd (commit)", method: "POST", path: /^\/api\/v1\/sessions\/[^/]+\/commit$/u },
    ],
    userAgent: /^openviking-memory-codex\//u,
    recallReachesModel: true,
    // Codex picks the hook shell from its session shell: on Windows pwsh when on PATH (the runner has
    // PowerShell 7), then powershell.exe, then cmd.exe; elsewhere the user's shell.
    hookParent(ctx) {
      // bash -c with one simple command execs it, so off Windows the parent may be codex itself.
      if (!ctx.isWindows) return /(^|\/)((ba|da|z)?sh|codex)$/u;
      return /^pwsh\.exe$/iu;
    },
  },

  /** Hook failures Codex reported: --json events naming a hook with a failure, or hook errors on stderr. */
  hookErrors(ctx, turn) {
    const out = [];
    for (const line of turn.stdout.split(/\r?\n/u)) {
      if (!line.trim().startsWith("{") || /dangerously-bypass-hook-trust/u.test(line)) continue;
      if (/hook/iu.test(line) && /"(failed|error|blocked|trust_error)"|"status":"failed"/u.test(line)) out.push(`json: ${line.slice(0, 600)}`);
    }
    for (const line of turn.stderr.split(/\r?\n/u)) {
      if (/hook/iu.test(line) && /(error|failed|untrusted|not trusted)/iu.test(line) && !/ (DEBUG|TRACE) /u.test(line)) out.push(`stderr: ${line.slice(0, 600)}`);
    }
    return out;
  },

  observe(ctx, { turn }) {
    const types = {};
    const hookLines = [];
    for (const line of turn.stdout.split(/\r?\n/u)) {
      try {
        const event = JSON.parse(line);
        const key = event.type === "item.completed" || event.type === "item.started" ? `${event.type}:${event.item?.type}` : event.type;
        types[key] = (types[key] || 0) + 1;
        if (/hook/iu.test(line)) hookLines.push(line.slice(0, 400));
      } catch {}
    }
    ctx.note("codexJsonEvents", types);
    ctx.note("codexJsonHookLines", hookLines.slice(0, 20));
    ctx.note("codexStderrHookLines", turn.stderr.split(/\r?\n/u).filter((l) => /hook/iu.test(l)).slice(0, 40).map((l) => l.slice(0, 500)));
  },

  async uninstall(ctx) {
    // The installer leaves Codex to its own CLI (installer/hosts/codex.mjs uninstall); these are the
    // commands its next steps print.
    const exe = codexExe(ctx);
    const a = await ctx.run(exe, ["plugin", "remove", PLUGIN_ID], { label: "codex plugin remove" });
    const b = await ctx.run(exe, ["plugin", "marketplace", "remove", "openviking"], { label: "codex plugin marketplace remove" });
    ctx.check("codex plugin remove / marketplace remove", a.code === 0 && b.code === 0, `${a.code} ${a.stderr} ${b.code} ${b.stderr}`);
  },

  writtenFiles(ctx) {
    const home = codexHome(ctx);
    const out = { "config.toml": path.join(home, "config.toml"), "hooks.json (user)": path.join(home, "hooks.json") };
    findFiles(path.join(home, "plugins"), "hooks.json").forEach((file, i) => { out[`plugin-hooks-${i}.json`] = file; });
    findFiles(path.join(home, "plugins"), "plugin.json").forEach((file, i) => { out[`plugin-manifest-${i}.json`] = file; });
    return out;
  },

  collectLogs(ctx) {
    const home = codexHome(ctx);
    ctx.collect(path.join(home, "log"), "codex-log");
    ctx.collect(path.join(home, "sessions"), "codex-sessions");
    ctx.collect(path.join(home, "config.toml"), "codex-config-final.toml");
    try {
      const marketplaces = findFiles(path.join(home, "plugins"), "marketplace.json");
      ctx.note("codexMarketplaceFiles", marketplaces.map((f) => `${f}: ${readFileSync(f, "utf8").slice(0, 300)}`));
    } catch {}
  },
};
