/**
 * GitHub Copilot CLI.
 *
 * Installed from npm (@github/copilot; its optional dependency
 * @github/copilot-<os>-<arch> carries the native binary, which is run
 * directly). No GitHub login: the CLI's bring-your-own-key mode
 * (`copilot help providers-env`: "GitHub authentication isn't required")
 * points it at the mock's OpenAI chat-completions route with
 * COPILOT_PROVIDER_BASE_URL + COPILOT_MODEL, and COPILOT_OFFLINE=true turns off
 * every other network access. One turn with `copilot -p`.
 *
 * Our hooks are ~/.copilot/hooks/openviking-copilot.json in exec form
 * (exec = node.exe, args, env; installer/hosts/copilot.mjs), which Copilot is
 * documented to spawn without a shell. installer/host-shell.mjs models it as
 * spawning `exec` with `args` directly, so the parent of every hook process
 * must be the agent itself, never a shell, in both git modes.
 */

import { existsSync, readdirSync, readFileSync } from "node:fs";
import os from "node:os";
import path from "node:path";

const VERSION = process.env.OVSMOKE_COPILOT_VERSION || "1.0.121";
const MODEL = "gpt-4.1";

function findFile(dir, name, depth = 0) {
  if (depth > 6 || !existsSync(dir)) return "";
  for (const entry of readdirSync(dir, { withFileTypes: true })) {
    const full = path.join(dir, entry.name);
    if (entry.isFile() && entry.name === name) return full;
  }
  for (const entry of readdirSync(dir, { withFileTypes: true })) {
    if (!entry.isDirectory()) continue;
    const found = findFile(path.join(dir, entry.name), name, depth + 1);
    if (found) return found;
  }
  return "";
}

function modulesDir(ctx) {
  return ctx.isWindows ? path.join(ctx.toolsDir, "node_modules") : path.join(ctx.toolsDir, "lib", "node_modules");
}

/** The native binary from @github/copilot-<os>-<arch>, wherever npm placed it. */
function copilotExe(ctx) {
  const platformPkg = `copilot-${process.platform}-${process.arch}`;
  const exeName = ctx.isWindows ? "copilot.exe" : "copilot";
  for (const base of [path.join(modulesDir(ctx), "@github"), path.join(modulesDir(ctx), "@github", "copilot", "node_modules", "@github")]) {
    const candidate = path.join(base, platformPkg, exeName);
    if (existsSync(candidate)) return candidate;
  }
  return findFile(modulesDir(ctx), exeName);
}

function copilotHome(ctx) {
  return path.join(ctx.profile, ".copilot");
}

function logDir(ctx) {
  return path.join(ctx.artifacts, "copilot-logs");
}

export default {
  id: "copilot",
  harness: "copilot",
  wire: "chat",
  installArgs: [],

  async install(ctx) {
    const npm = ctx.which(ctx.isWindows ? "npm.cmd" : "npm");
    if (!npm) return { ok: false, detail: "npm not on PATH" };
    const result = await ctx.run(npm, ["install", "-g", "--prefix", ctx.toolsDir, "--no-audit", "--no-fund", `@github/copilot@${VERSION}`],
      { timeoutMs: 10 * 60_000, label: "npm install @github/copilot" });
    if (result.code !== 0) return { ok: false, detail: result.stderr.slice(-2000) };
    ctx.addPath(ctx.isWindows ? ctx.toolsDir : path.join(ctx.toolsDir, "bin"));
    const exe = copilotExe(ctx);
    ctx.note("copilotExe", exe);
    if (!exe) return { ok: false, detail: "no native copilot binary under the npm prefix" };
    const version = await ctx.run(exe, ["--version"], { timeoutMs: 120_000, label: "copilot --version" });
    // The help pages this case relies on, kept in console.log for the record.
    await ctx.run(exe, ["--help"], { timeoutMs: 60_000, label: "copilot --help" });
    await ctx.run(exe, ["help", "providers-env"], { timeoutMs: 60_000, label: "copilot help providers-env" });
    return { ok: version.code === 0, version: version.stdout.trim(), detail: version.stderr };
  },

  async configure(ctx) {
    // BYOK against the mock: OpenAI-compatible chat completions, no GitHub login, offline otherwise.
    ctx.setEnv({
      COPILOT_PROVIDER_BASE_URL: `${ctx.modelUrl}/v1`,
      COPILOT_PROVIDER_TYPE: "openai",
      COPILOT_PROVIDER_API_KEY: "sk-ovsmoke-dummy",
      COPILOT_MODEL: MODEL,
      COPILOT_OFFLINE: "true",
      COPILOT_AUTO_UPDATE: "false",
      // No GitHub token from the runner may log the CLI in.
      GITHUB_TOKEN: undefined,
      GH_TOKEN: undefined,
      COPILOT_GITHUB_TOKEN: undefined,
    });
  },

  turn(ctx) {
    return {
      file: copilotExe(ctx),
      args: ["-p", ctx.prompt, "--allow-all-tools", "--no-auto-update", "--log-level", "all", "--log-dir", logDir(ctx)],
      timeoutMs: 5 * 60_000,
    };
  },

  expect: {
    events: [
      // sessionStart: the profile block reads profile.md.
      { name: "sessionStart (profile read)", method: "GET", path: /^\/api\/v1\/content\/read$/u, query: /profile\.md/u },
      // userPromptSubmitted: recall.
      { name: "userPromptSubmitted (recall)", method: "POST", path: /^\/api\/v1\/search\/(search|find|recall)$/u },
      // agentStop: the turn is captured into the session.
      { name: "agentStop (capture)", method: "POST", path: /^\/api\/v1\/sessions\/[^/]+\/messages(\/batch)?$/u, containsPrompt: true, containsReply: true },
      // sessionEnd: the session is committed.
      { name: "sessionEnd (commit)", method: "POST", path: /^\/api\/v1\/sessions\/[^/]+\/commit$/u },
    ],
    userAgent: /^openviking-memory-copilot\//u,
    recallReachesModel: true,
    // Exec form: started without a shell, whatever shells the machine has.
    hookParent() {
      return /^(?!.*(^|[\\/])(powershell|pwsh|bash|sh|dash|cmd)(\.exe)?$)/iu;
    },
  },

  /** Hook failures Copilot printed or logged. */
  hookErrors(ctx, turn) {
    const out = [];
    if (/hook.{0,60}(error|failed|timed out)/iu.test(turn.stderr)) out.push(`stderr: ${turn.stderr.slice(-800)}`);
    return out;
  },

  observe(ctx, { probes }) {
    // Copilot's own log lines about hooks: how it started them.
    const dir = logDir(ctx);
    const lines = [];
    try {
      for (const name of readdirSync(dir)) {
        const text = readFileSync(path.join(dir, name), "utf8");
        for (const line of text.split(/\r?\n/u)) {
          // Which program Copilot launched for each hook (the probe's pid matches one of these),
          // and what its hook runner logged; the per-event notifications are noise.
          if (/process_spawn|\[rust:hooks\]|command_executor|msys/iu.test(line) && !/\[hook stdout\]/u.test(line)) {
            lines.push(line.length > 600 ? `${line.slice(0, 600)}...` : line);
          }
        }
      }
    } catch {}
    ctx.note("copilotSpawnLogLines", lines.slice(0, 80));
    ctx.note("hookPids", probes.map((p) => `${p.pid} ${p.worker ? "worker" : (p.argv || []).slice(1, 2).join(" ") || path.basename(String(p.argv?.[0] || ""))} <- ${p.ppid} ${p.parent}`));
  },

  writtenFiles(ctx) {
    const home = copilotHome(ctx);
    return {
      "openviking-copilot.json": path.join(home, "hooks", "openviking-copilot.json"),
      "mcp-config.json": path.join(home, "mcp-config.json"),
      "config.json": path.join(home, "config.json"),
      "settings.json": path.join(home, "settings.json"),
    };
  },

  collectLogs(ctx) {
    ctx.collect(path.join(copilotHome(ctx), "session-state"), "copilot-session-state");
    ctx.collect(path.join(copilotHome(ctx), "logs"), "copilot-home-logs");
    ctx.collect(path.join(copilotHome(ctx), "hooks"), "copilot-hooks-dir-final");
    // If the CLI ignored USERPROFILE/HOME, it used the runner's real home.
    const realHome = process.env.USERPROFILE || os.homedir();
    if (realHome && !realHome.startsWith(ctx.root)) ctx.collect(path.join(realHome, ".copilot"), "real-home-copilot");
  },
};
