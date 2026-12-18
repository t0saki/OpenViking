/**
 * Kimi Code (@moonshot-ai/kimi-code).
 *
 * Windows: the official native binary, installed the way the docs say
 * (`irm https://code.kimi.com/kimi-code/install.ps1 | iex`), pinned with
 * KIMI_VERSION and put in tools/kimi with KIMI_INSTALL_DIR. Elsewhere: npm.
 *
 * No login: Kimi reads a whole model + provider from the environment
 * (KIMI_MODEL_NAME, KIMI_MODEL_API_KEY, KIMI_MODEL_PROVIDER_TYPE,
 * KIMI_MODEL_BASE_URL; packages/core applyEnvModelConfig), here an "openai"
 * provider (Chat Completions) at the mock. One turn over ACP (`kimi acp`),
 * then session/close.
 *
 * Our plugin is a managed plugin under <KIMI_CODE_HOME>/plugins/managed/
 * openviking-memory; its kimi.plugin.json hooks are plain command strings
 * (`node ./agent-integrations/kimicode/scripts/hook.mjs <event> kimicode`).
 * installer/host-shell.mjs models Kimi as running them through
 * `cmd.exe /d /s /c "<command>"` (Node's shell: true) with the plugin root as
 * cwd: the hook parent is checked against cmd.exe, and the probes record the
 * real command line, cwd and environment.
 *
 * Seen on windows-2025 with kimi.exe 2.9.0 (native binary):
 * - hooks: C:\Windows\system32\cmd.exe /d /s /c "node ./agent-integrations/
 *   kimicode/scripts/hook.mjs session-start kimicode", cwd = the plugin root,
 *   env + KIMI_PLUGIN_ROOT and KIMI_CODE_HOME, `node` from PATH (as modelled);
 * - MCP: kimi.exe __plugin_run_node ./agent-integrations/kimicode/servers/
 *   mcp-proxy.mjs (Kimi's embedded Node, not `node` from PATH);
 * - no Git for Windows: session/new fails with "Git Bash was not found on this
 *   Windows host" (Kimi's own Shell tool needs it), so hosts.json runs Git present only.
 */

import { existsSync, readFileSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

import { envWith } from "../lib.mjs";

const HERE = path.dirname(fileURLToPath(import.meta.url));

const VERSION = process.env.OVSMOKE_KIMI_VERSION || "2.9.0";
const MODEL = "ovsmoke-model";

function kimiHome(ctx) {
  return path.join(ctx.profile, ".kimi-code");
}

function kimiExe(ctx) {
  if (ctx.isWindows) return path.join(ctx.toolsDir, "kimi", "bin", "kimi.exe");
  return path.join(ctx.toolsDir, "bin", "kimi");
}

function pluginRoot(ctx) {
  return path.join(kimiHome(ctx), "plugins", "managed", "openviking-memory");
}

export default {
  id: "kimicode",
  harness: "kimicode",
  wire: "chat",
  installArgs: [],

  async install(ctx) {
    if (ctx.isWindows) {
      const ps = path.join(process.env.SystemRoot || "C:\\Windows", "System32", "WindowsPowerShell", "v1.0", "powershell.exe");
      const script = "$ProgressPreference = 'SilentlyContinue'; irm https://code.kimi.com/kimi-code/install.ps1 | iex";
      const result = await ctx.run(ps, ["-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", script], {
        // No PSModulePath: the job's pwsh 7 module path makes Windows PowerShell 5.1 fail to load
        // Microsoft.PowerShell.Utility (Get-FileHash not found in Kimi's install.ps1).
        env: envWith(ctx.env, { PSModulePath: undefined, KIMI_VERSION: VERSION, KIMI_INSTALL_DIR: path.join(ctx.toolsDir, "kimi"), KIMI_NO_MODIFY_PATH: "1" }),
        timeoutMs: 10 * 60_000, label: "kimi install.ps1", stdin: "",
      });
      if (result.code !== 0 || !existsSync(kimiExe(ctx))) return { ok: false, detail: (result.stdout + result.stderr).slice(-2000) };
      ctx.addPath(path.dirname(kimiExe(ctx)));
    } else {
      const npm = ctx.which("npm");
      if (!npm) return { ok: false, detail: "npm not on PATH" };
      const result = await ctx.run(npm, ["install", "-g", "--prefix", ctx.toolsDir, "--no-audit", "--no-fund", `@moonshot-ai/kimi-code@${VERSION}`],
        { timeoutMs: 10 * 60_000, label: "npm install kimi-code" });
      if (result.code !== 0) return { ok: false, detail: result.stderr.slice(-2000) };
      ctx.addPath(path.join(ctx.toolsDir, "bin"));
    }
    const version = await ctx.run(kimiExe(ctx), ["--version"], { timeoutMs: 120_000, label: "kimi --version" });
    ctx.note("kimiExe", kimiExe(ctx));
    ctx.note("kimiOnPath", ctx.which(ctx.isWindows ? "kimi.exe" : "kimi"));
    return { ok: version.code === 0, version: version.stdout.trim(), detail: version.stderr };
  },

  async configure(ctx) {
    ctx.setEnv({
      KIMI_CODE_HOME: kimiHome(ctx),
      KIMI_MODEL_NAME: MODEL,
      KIMI_MODEL_API_KEY: "sk-ovsmoke-dummy",
      KIMI_MODEL_PROVIDER_TYPE: "openai",
      KIMI_MODEL_BASE_URL: `${ctx.modelUrl}/v1`,
      KIMI_DISABLE_TELEMETRY: "1",
      KIMI_CODE_NO_AUTO_UPDATE: "1",
      KIMI_CLI_NO_AUTO_UPDATE: "1",
    });
  },

  // ACP, not `kimi -p`: print mode never runs Stop or SessionEnd (see kimicode-acp-turn.mjs).
  turn(ctx) {
    return {
      file: process.execPath,
      args: [path.join(HERE, "kimicode-acp-turn.mjs"), kimiExe(ctx), ctx.workdir, ctx.prompt, "10000"],
      timeoutMs: 5 * 60_000,
      // The driver's probe plus ours (the environment Kimi gives each hook), forward slashes as run-host does.
      env: {
        OVSMOKE_KIMI_ENV_LOG: path.join(ctx.artifacts, "kimi-hook-env.jsonl"),
        NODE_OPTIONS: [path.join(HERE, "..", "hook-probe.cjs"), path.join(HERE, "kimicode-env-probe.cjs")]
          .map((file) => `--require "${path.resolve(file).replaceAll("\\", "/")}"`).join(" "),
      },
    };
  },

  expect: {
    events: [
      { name: "SessionStart (profile read)", method: "GET", path: /^\/api\/v1\/content\/read$/u, query: /profile\.md/u },
      { name: "UserPromptSubmit (recall)", method: "POST", path: /^\/api\/v1\/search\/(search|find|recall)$/u },
      { name: "Stop (capture)", method: "POST", path: /^\/api\/v1\/sessions\/[^/]+\/messages(\/batch)?$/u, containsPrompt: true, containsReply: true },
      { name: "SessionEnd (commit)", method: "POST", path: /^\/api\/v1\/sessions\/[^/]+\/commit$/u },
    ],
    userAgent: /^openviking-memory-kimicode\//u,
    recallReachesModel: true,
    // Our model (installer/host-shell.mjs form "cmd"): Node's shell: true, so %ComSpec% = cmd.exe.
    hookParent(ctx) {
      return ctx.isWindows ? /^cmd\.exe$/iu : /(^|\/)(ba|da)?sh$/u;
    },
  },

  /** Hook failures Kimi reported over ACP (session/update notices) or on its stderr. */
  hookErrors(ctx, turn) {
    const out = [];
    for (const line of turn.stderr.split(/\r?\n/u)) {
      if (/hook/iu.test(line) && /(error|fail|timed out|exit code [1-9])/iu.test(line)) out.push(line.slice(0, 600));
    }
    return out;
  },

  observe(ctx, { turn, probes }) {
    const updates = {};
    const hookLines = [];
    for (const line of turn.stderr.split(/\r?\n/u)) {
      if (!line.startsWith("<- ")) continue;
      try {
        const message = JSON.parse(line.slice(3));
        const key = message.method ? `${message.method}${message.params?.update?.sessionUpdate ? `/${message.params.update.sessionUpdate}` : ""}` : `response ${message.id}`;
        updates[key] = (updates[key] || 0) + 1;
      } catch {}
      if (/hook/iu.test(line)) hookLines.push(line.slice(0, 400));
    }
    ctx.note("kimiAcpMessages", updates);
    ctx.note("mcpProcesses", turn.stderr.split(/\r?\n/u).filter((l) => l.startsWith("[smoke] mcp process: ")).map((l) => l.slice(21)));
    ctx.note("kimiHookLines", hookLines.slice(0, 20));
    const hooks = probes.filter((p) => !p.worker && !/mcp-proxy\.mjs$/u.test(String(p.argv?.[0] || "")));
    ctx.note("hookEvents", hooks.map((p) => (p.argv || []).slice(1, 2).join(" ")));
    ctx.note("hookCwds", [...new Set(hooks.map((p) => p.cwd))]);
    ctx.note("hookCwdIsPluginRoot", hooks.length > 0 && hooks.every((p) => path.resolve(p.cwd).toLowerCase() === pluginRoot(ctx).toLowerCase()));
    ctx.note("hookEnvSeen", hooks.map((p) => p.env));
    const envLog = path.join(ctx.artifacts, "kimi-hook-env.jsonl");
    if (existsSync(envLog)) {
      const lines = readFileSync(envLog, "utf8").split(/\r?\n/u).filter(Boolean).map((l) => { try { return JSON.parse(l); } catch { return null; } }).filter(Boolean);
      ctx.note("kimiHookEnv", lines.map((l) => ({ script: `${path.basename(String(l.argv?.[0] || ""))} ${l.argv?.[1] || ""}`.trim(), execPath: l.execPath, env: l.env })));
    }
  },

  writtenFiles(ctx) {
    const home = kimiHome(ctx);
    return {
      "installed.json": path.join(home, "plugins", "installed.json"),
      "kimi.plugin.json": path.join(pluginRoot(ctx), "kimi.plugin.json"),
      "config.toml": path.join(home, "config.toml"),
    };
  },

  collectLogs(ctx) {
    const home = kimiHome(ctx);
    ctx.collect(path.join(home, "logs"), "kimi-logs");
    ctx.collect(path.join(home, "sessions"), "kimi-sessions");
    ctx.collect(path.join(home, "plugins", "installed.json"), "kimi-installed.json");
  },
};
