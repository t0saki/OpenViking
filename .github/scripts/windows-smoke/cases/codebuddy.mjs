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
 * this case records.
 *
 * CodeBuddy starts every hook with NODE_OPTIONS="" (buildHookSpawnOptions in
 * dist/codebuddy.js), so the driver's hook-probe never loads in a hook and
 * expect.hookParent stays null. Two other witnesses take its place:
 *  - CodeBuddy's own log (~/.codebuddy/logs/<date>/*.log) has one line per
 *    hook: `[HookExecutor] spawn pid=<n> shell=<exe> timeout=<ms> cmd=<command>`;
 *  - on Windows a PowerShell watcher polls Win32_Process during the turn and
 *    records each hook's node process with its parent and grandparent command
 *    lines (hook-shell-watch.jsonl).
 *
 * Matrix: with Git hidden, the PowerShell 5.1 cell also takes PowerShell 7
 * off PATH (a machine with Windows PowerShell only), so one cell shows what
 * CodeBuddy does with pwsh and the other without it. With Git present the
 * PowerShell column only changes the installer's shell.
 */

import { spawn } from "node:child_process";
import { existsSync, mkdirSync, openSync, readFileSync, readdirSync, rmSync, writeFileSync } from "node:fs";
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

/** Git hidden + PowerShell 5.1: the agent and the installer see no pwsh 7 on PATH. */
function noPwsh(ctx) {
  return ctx.isWindows && process.env.OVSMOKE_GIT === "hidden" && process.env.OVSMOKE_PS !== "7";
}

/** The hook shell this cell must see in CodeBuddy's log. */
function expectedShell(ctx) {
  if (!ctx.isWindows) return /(^|\/)(ba|da|z)?sh$/u;
  if (process.env.OVSMOKE_GIT === "present") return /\\Git\\bin\\bash\.exe$/iu;
  if (process.env.OVSMOKE_GIT === "hidden") return noPwsh(ctx) ? /\\WindowsPowerShell\\v1\.0\\powershell\.exe$/iu : /\\PowerShell\\7\\pwsh\.exe$/iu;
  return null;
}

/** `[HookExecutor] spawn ...` lines from CodeBuddy's own logs. */
function hookSpawnsFromLogs(ctx) {
  const out = [];
  let sessionEnd = 0;
  const visit = (dir, depth) => {
    if (depth > 3 || !existsSync(dir)) return;
    for (const entry of readdirSync(dir, { withFileTypes: true })) {
      const full = path.join(dir, entry.name);
      if (entry.isDirectory()) visit(full, depth + 1);
      else if (entry.name.endsWith(".log")) {
        for (const line of readFileSync(full, "utf8").split(/\r?\n/u)) {
          const m = /\[HookExecutor\] spawn pid=(\d+) shell=(.+?) timeout=(\d+)ms cmd=(.*)$/u.exec(line);
          if (m) out.push({ log: entry.name, pid: Number(m[1]), shell: m[2], timeoutMs: Number(m[3]), cmd: m[4] });
          if (/executeSessionEndHooks|SessionEnd hook/u.test(line)) sessionEnd += 1;
        }
      }
    }
  };
  visit(path.join(configDir(ctx), "logs"), 0);
  return { spawns: out, sessionEnd };
}

// The watcher: Windows PowerShell 5.1 polling Win32_Process for our hook scripts.
// Passed as -EncodedCommand so its own command line never matches the filter.
const WATCH_SCRIPT = String.raw`
Write-Output "watcher $PID started; log=$env:OVSMOKE_WATCH_LOG ready=$env:OVSMOKE_WATCH_READY"
$ErrorActionPreference = 'Continue'
$log = $env:OVSMOKE_WATCH_LOG; $stop = $env:OVSMOKE_WATCH_STOP
$utf8 = New-Object Text.UTF8Encoding($false)
$seen = @{}
$deadline = (Get-Date).AddMinutes(6)
[IO.File]::WriteAllText($env:OVSMOKE_WATCH_READY, 'ready', $utf8)
while ((Get-Date) -lt $deadline -and -not (Test-Path -LiteralPath $stop)) {
  $procs = Get-CimInstance Win32_Process -Filter "CommandLine LIKE '%hook.mjs%' OR CommandLine LIKE '%uri-guard.mjs%'"
  foreach ($p in $procs) {
    if ($seen.ContainsKey($p.ProcessId)) { continue }
    $seen[$p.ProcessId] = 1
    $parent = Get-CimInstance Win32_Process -Filter "ProcessId=$($p.ParentProcessId)"
    $grand = $null
    if ($parent) { $grand = Get-CimInstance Win32_Process -Filter "ProcessId=$($parent.ParentProcessId)" }
    $row = [ordered]@{
      ts = (Get-Date).ToString('o'); pid = $p.ProcessId; name = $p.Name; commandLine = $p.CommandLine
      parentPid = $p.ParentProcessId; parentName = $parent.Name; parentCommandLine = $parent.CommandLine
      grandparentName = $grand.Name; grandparentCommandLine = $grand.CommandLine
    }
    [IO.File]::AppendAllText($log, (($row | ConvertTo-Json -Compress -Depth 3) + [Environment]::NewLine), $utf8)
  }
  Start-Sleep -Milliseconds 80
}
`;

function watchFiles(ctx) {
  return {
    log: path.join(ctx.artifacts, "hook-shell-watch.jsonl"),
    stop: path.join(ctx.root, "hook-shell-watch.stop"),
    ready: path.join(ctx.root, "hook-shell-watch.ready"),
  };
}

async function startWatcher(ctx) {
  const files = watchFiles(ctx);
  for (const file of [files.stop, files.ready]) { try { rmSync(file, { force: true }); } catch {} }
  const ps = path.join(process.env.SystemRoot || "C:\\Windows", "System32", "WindowsPowerShell", "v1.0", "powershell.exe");
  const out = openSync(path.join(ctx.artifacts, "hook-shell-watch.out.txt"), "a");
  let state = "starting";
  const child = spawn(ps, ["-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-EncodedCommand", Buffer.from(WATCH_SCRIPT, "utf16le").toString("base64")], {
    env: { ...process.env, OVSMOKE_WATCH_LOG: files.log, OVSMOKE_WATCH_STOP: files.stop, OVSMOKE_WATCH_READY: files.ready },
    stdio: ["ignore", out, out], windowsHide: true,
  });
  child.on("error", (error) => { state = `spawn error: ${error.message}`; });
  child.on("exit", (code, signal) => { state = `exited ${code} ${signal || ""}`; });
  child.unref();
  for (let i = 0; i < 150 && !existsSync(files.ready) && state === "starting"; i += 1) await new Promise((r) => setTimeout(r, 200));
  ctx.note("hookShellWatcher", existsSync(files.ready) ? `running (pid ${child.pid})` : `not ready: ${state} (pid ${child.pid})`);
}

function readWatch(ctx) {
  const { log } = watchFiles(ctx);
  if (!existsSync(log)) return [];
  return readFileSync(log, "utf8").replace(/^\uFEFF/u, "").split(/\r?\n/u).filter(Boolean).map((l) => { try { return JSON.parse(l); } catch { return { bad: l }; } });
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
    if (noPwsh(ctx)) {
      const key = Object.keys(ctx.env).find((k) => k.toUpperCase() === "PATH") || "PATH";
      const kept = String(ctx.env[key] || "").split(";").filter((dir) => dir && !/[\\/]PowerShell[\\/]7[\\/]?$/iu.test(dir));
      ctx.setEnv({ [key]: kept.join(";") });
      ctx.note("pwshOnAgentPath", ctx.which("pwsh.exe") || "none (taken off PATH for this cell)");
    }
    ctx.setEnv({ CODEBUDDY_MODEL: MODEL_ID, DISABLE_AUTOUPDATER: "1", DISABLE_TELEMETRY: "1", DISABLE_ERROR_REPORTING: "1" });
  },

  async turn(ctx) {
    if (ctx.isWindows && !ctx.watcherStarted) {
      ctx.watcherStarted = true;
      await startWatcher(ctx);
    }
    const { file, args } = cli(ctx, ["-p", ctx.prompt, "--model", MODEL_ID, "--output-format", "stream-json", "--verbose"]);
    return { file, args, timeoutMs: 5 * 60_000 };
  },

  expect: {
    events: [
      { name: "SessionStart (profile read)", method: "GET", path: /^\/api\/v1\/content\/read$/u, query: /profile\.md/u },
      { name: "UserPromptSubmit (recall)", method: "POST", path: /^\/api\/v1\/search\/(search|find|recall)$/u },
      { name: "Stop (capture)", method: "POST", path: /^\/api\/v1\/sessions\/[^/]+\/messages(\/batch)?$/u, containsPrompt: true, containsReply: true },
      // No SessionEnd: CodeBuddy 2.188.1 does not run SessionEnd hooks when `-p` finishes (they run
      // on /exit, /clear and signal shutdown only); recorded as codebuddySessionEndHooks.
    ],
    userAgent: /^openviking-memory-codebuddy\//u,
    recallReachesModel: true,
    // CodeBuddy clears NODE_OPTIONS for hooks, so the probe cannot see them: checked in observe() instead.
    hookParent() { return null; },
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
    const { spawns, sessionEnd } = hookSpawnsFromLogs(ctx);
    ctx.note("codebuddyHookSpawns", spawns.map((s) => `${s.shell} | ${s.timeoutMs}ms | ${s.cmd}`));
    ctx.note("codebuddySessionEndHooks", sessionEnd);
    const want = expectedShell(ctx);
    // The log is not always flushed with these lines before the process exits: a cross-check when
    // present, the watcher below is the witness that must see the hooks.
    if (want && spawns.length) {
      ctx.check(`CodeBuddy's log: every hook spawned with ${want}`, spawns.every((s) => want.test(s.shell)),
        spawns.map((s) => `${s.shell} ${s.cmd}`).join("\n"));
    }
    if (ctx.isWindows) {
      try { writeFileSync(watchFiles(ctx).stop, "stop"); } catch {}
      const nodes = readWatch(ctx).filter((w) => w.name && /^node(\.exe)?$/iu.test(w.name));
      // A hook process carries its event (`hook.mjs" stop codebuddy`, `uri-guard.mjs" codebuddy`); the
      // detached capture worker is `node.exe "...\hook.mjs"` with nothing after it and outlives its parent.
      const isHook = (w) => /(hook|uri-guard)\.mjs"?\s+[a-z]/u.test(String(w.commandLine));
      const watched = nodes.filter(isHook);
      ctx.note("hookShellWatch", watched.map((w) => ({ hook: w.commandLine, parent: `${w.parentName}: ${w.parentCommandLine}`, grandparent: `${w.grandparentName}: ${w.grandparentCommandLine}` })));
      ctx.note("hookWorkersSeen", nodes.filter((w) => !isHook(w)).map((w) => `${w.commandLine} <- ${w.parentName}`));
      const parent = process.env.OVSMOKE_GIT === "present" ? /^bash\.exe$/iu : noPwsh(ctx) ? /^powershell\.exe$/iu : /^pwsh\.exe$/iu;
      ctx.check(`watcher: hook node processes were started by ${parent}`, watched.length > 0 && watched.every((w) => parent.test(String(w.parentName))),
        watched.map((w) => `${w.parentName} <- ${w.commandLine}`).join("\n") || "the watcher saw no hook process");
    }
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
