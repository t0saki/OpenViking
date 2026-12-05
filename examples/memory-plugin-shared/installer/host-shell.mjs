/**
 * Run a rendered registration the way its host runs it.
 *
 * Validation smoke-runs every hook through this, and the Windows replay test
 * runs every win32 golden through it. `hostInvocation` is pure, so the argv
 * each form produces is testable on Linux; `runRegistration` spawns it.
 *
 * @typedef {object} Registration  see lib/install/registrations.mjs
 * @property {string} host       catalog id
 * @property {string} client     client id passed to hook.mjs
 * @property {"hook"|"mcp"|"statusline"} role
 * @property {string} event      host event name, "" for mcp/statusline
 * @property {string} [matcher]
 * @property {"sh"|"cmd"|"powershell"|"claude-shell"|"exec"|"process"} form
 * @property {string} command    shell string (shell forms) or program (exec/process)
 * @property {string[]} [args]   exec/process forms
 * @property {Record<string,string>} [env]
 * @property {string} [cwd]      the directory the host starts it in
 * @property {number} [timeoutMs]
 * @property {string} [rootVar]  the variable the host substitutes with the plugin root
 *                               (CLAUDE_PLUGIN_ROOT, PLUGIN_ROOT, QODER_PLUGIN_ROOT, ...)
 */

import { spawn } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";

import { powershellArg as psLiteral } from "../lib/install/registrations.mjs";

/** `${NAME}` replaced from `vars`, as Claude, Codex, Qoder and CodeBuddy substitute plugin roots. */
function substitute(text, vars) {
  return String(text).replace(/\$\{([A-Za-z_][A-Za-z0-9_]*)\}/gu, (whole, name) => (name in vars ? vars[name] : whole));
}

/**
 * Cursor's own wrapper around a hook command on Windows, as Cursor 3.32.25
 * builds it (resources/app/out/vs/workbench/api/node/extensionHostProcess.js,
 * `$executeHookDirect`; the same in extensions/cursor-agent-host): the payload
 * is written to a temp file as BOM-less UTF-8 and read back with
 * `-Encoding UTF8`, the pipe to the command is UTF-8 without a BOM, and for a
 * command whose first word is a program (`node`, `node.exe`; ours always are)
 * a suffix passes its exit code on. Cursor starts it with `pwsh` when that is
 * on PATH, else Windows PowerShell 5.1, with -NoProfile -NonInteractive
 * -ExecutionPolicy Bypass.
 * Without a payload file the same pipeline reads this process's stdin.
 */
const CURSOR_ENCODING = "$OutputEncoding = [System.Text.UTF8Encoding]::new($false); "
  + "try { $global:cursorHookConsoleInputEncoding = [Console]::InputEncoding; "
  + "$null = Register-EngineEvent -SourceIdentifier PowerShell.Exiting -Action { try { [Console]::InputEncoding = $global:cursorHookConsoleInputEncoding } catch { } }; "
  + "[Console]::InputEncoding = $OutputEncoding } catch { }; ";
const CURSOR_EXIT = "; if ($null -ne $LASTEXITCODE -and $LASTEXITCODE -ne 0) { exit $LASTEXITCODE } "
  + "elseif ($null -eq $LASTEXITCODE -and @($Error | Where-Object { $_.Exception -is [System.Management.Automation.CommandNotFoundException] }).Count -gt 0) { exit 127 }";

function cursorWrapper(command, payloadFile) {
  const source = payloadFile ? `Get-Content -LiteralPath ${psLiteral(payloadFile)} -Raw -Encoding UTF8` : "[Console]::In.ReadToEnd()";
  return `${CURSOR_ENCODING}${source} | & { $input | ${command} }${CURSOR_EXIT}`;
}

/**
 * Claude Code, Codex and CodeBuddy start their PowerShell hooks with pwsh when
 * it is on PATH (Codex also tries its fixed install path), otherwise with
 * Windows PowerShell 5.1: observed with Claude Code 2.1.337, codex-cli 0.174.0
 * and CodeBuddy Code 2.188.1 on windows-2025. Other hosts keep 5.1 unless told.
 */
const PWSH_FIRST = new Set(["claude", "codex", "codebuddy"]);
const CODEX_PWSH = "C:\\Program Files\\PowerShell\\7\\pwsh.exe";

function windowsPowerShell(host, platform, shell) {
  if (shell) return shell === "pwsh" ? "pwsh.exe" : "powershell.exe";
  if (!PWSH_FIRST.has(host)) return "powershell.exe";
  if (platform.which?.("pwsh")) return "pwsh.exe";
  if (host === "codex" && platform.probe?.isFile?.(CODEX_PWSH)) return CODEX_PWSH;
  return "powershell.exe";
}

/**
 * The exact process a host starts for a registration.
 *
 * @param {Registration} registration
 * @param {{platform: object, vars?: Record<string,string>, shell?: "powershell"|"pwsh", payloadFile?: string}} options
 *   `vars`: host-provided variables (CLAUDE_PLUGIN_ROOT, ...), exported in env and substituted in text.
 *   `shell`: which Windows PowerShell runs powershell/claude-shell forms; by default
 *   the one the host picks on this machine (windowsPowerShell).
 *   `payloadFile`: Cursor only, the file its wrapper reads the payload from.
 *   `gitBash`: the Git Bash a Windows host finds. CodeBuddy and Claude Code then
 *   run their hooks (Claude also its status line) with `bash.exe -c` instead of
 *   PowerShell: observed with CodeBuddy Code 2.188.1 and Claude Code 2.1.337 on windows-2025.
 * @returns {{file: string, args: string[], options: {cwd?: string, env: object, windowsHide: true,
 *   windowsVerbatimArguments: boolean, shell: false}}}
 */
export function hostInvocation(registration, { platform, vars = {}, shell, payloadFile, gitBash = "" } = {}) {
  const env = { ...registration.env, ...vars };
  const cwd = registration.cwd === undefined ? undefined : substitute(registration.cwd, vars);
  const base = { cwd, env, windowsHide: true, windowsVerbatimArguments: false, shell: false };
  const command = substitute(registration.command, vars);
  const args = (registration.args || []).map((arg) => substitute(arg, vars));
  // Windows PowerShell 5.1 exists only on Windows; elsewhere pwsh is the only choice.
  const powershell = !platform.isWindows ? "pwsh" : windowsPowerShell(registration.host, platform, shell);
  switch (registration.form) {
    case "exec":
    case "process":
      return { file: command, args, options: base };
    case "sh":
      return { file: "/bin/sh", args: ["-c", command], options: base };
    case "cmd": {
      // Node's own shell form on Windows (Kimi, ZCode's command runner): cmd.exe /d /s /c "<command>".
      const comSpec = platform.getEnv?.("ComSpec") || "cmd.exe";
      return { file: comSpec, args: ["/d", "/s", "/c", `"${command}"`], options: { ...base, windowsVerbatimArguments: true } };
    }
    case "powershell": {
      if (registration.host === "codebuddy") {
        // CodeBuddy Code 2.188.1 on windows-2025: every hook gets NODE_OPTIONS="".
        const options = { ...base, env: { ...env, NODE_OPTIONS: "" } };
        if (platform.isWindows && gitBash) return { file: gitBash, args: ["-c", command], options };
        return { file: powershell, args: ["-NoProfile", "-NonInteractive", "-WindowStyle", "Hidden", "-Command", command], options };
      }
      if (registration.host === "codex") {
        // Observed with codex-cli 0.174.0 on windows-2025: no -NonInteractive, an exit-code suffix.
        const script = `${command}\nif ($?) { exit 0 }\nif ($LASTEXITCODE) { exit $LASTEXITCODE }\nexit 1`;
        return { file: powershell, args: ["-NoProfile", "-Command", script], options: base };
      }
      if (registration.host === "cursor") {
        return { file: powershell, args: ["-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-Command", cursorWrapper(command, payloadFile)], options: base };
      }
      return { file: powershell, args: ["-NoProfile", "-NonInteractive", "-Command", command], options: base };
    }
    case "claude-shell": {
      if (!platform.isWindows) return { file: "/bin/sh", args: ["-c", command], options: base };
      // Observed with Claude Code 2.1.337 on windows-2025. Both ways the plugin root
      // stays a variable in the text, for the shell to expand from the env.
      if (gitBash) {
        // Git Bash gets the root with forward slashes.
        const slashed = Object.fromEntries(Object.entries(vars).map(([name, value]) => [name, String(value).replace(/\\/gu, "/")]));
        return { file: gitBash, args: ["-c", registration.command], options: { ...base, env: { ...env, ...slashed } } };
      }
      // Without Git Bash: PowerShell reads ${env:CLAUDE_PLUGIN_ROOT}; an exit 2 (block) passes through.
      const script = `${registration.command.replaceAll("${CLAUDE_PLUGIN_ROOT}", "${env:CLAUDE_PLUGIN_ROOT}")}\n; if (-not $?) { if ($LASTEXITCODE -eq 2) { exit 2 } }`;
      return { file: powershell, args: ["-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-Command", script], options: base };
    }
    default:
      throw new Error(`Unknown registration form: ${registration.form}`);
  }
}

/**
 * Run a registration with `stdin` and collect its output; never rejects.
 *
 * @returns {Promise<{code: number|null, signal: string|null, stdout: string, stderr: string, error: Error|null,
 *   invocation: ReturnType<typeof hostInvocation>}>}
 */
export async function runRegistration(registration, {
  platform, vars, shell, gitBash, stdin = "{}", env = {}, timeoutMs = 30_000, spawnImpl = spawn,
} = {}) {
  // Cursor hands its payload over as a file, so the replay does too.
  let payloadDir = null;
  let payloadFile;
  if (registration.host === "cursor" && registration.form === "powershell" && platform.isWindows) {
    payloadDir = fs.mkdtempSync(path.join(platform.tmpdir || os.tmpdir(), "ov-cursor-payload-"));
    payloadFile = path.join(payloadDir, "payload.json");
    fs.writeFileSync(payloadFile, stdin);
  }
  const invocation = hostInvocation(registration, { platform, vars, shell, payloadFile, gitBash });
  try {
    return await new Promise((resolve) => {
      let stdout = "";
      let stderr = "";
      let settled = false;
      let child;
      const done = (code, signal, error = null) => {
        if (settled) return;
        settled = true;
        resolve({ code, signal, stdout, stderr, error, invocation });
      };
      try {
        child = spawnImpl(invocation.file, invocation.args, {
          ...invocation.options,
          env: { ...platform.env, ...invocation.options.env, ...env },
          stdio: ["pipe", "pipe", "pipe"],
        });
      } catch (error) {
        done(null, null, error);
        return;
      }
      const timer = setTimeout(() => { try { child.kill(); } catch {} }, registration.timeoutMs || timeoutMs);
      child.stdout.setEncoding("utf8");
      child.stderr.setEncoding("utf8");
      child.stdout.on("data", (chunk) => { stdout += chunk; });
      child.stderr.on("data", (chunk) => { stderr += chunk; });
      child.on("error", (error) => { clearTimeout(timer); done(null, null, error); });
      child.on("close", (code, signal) => { clearTimeout(timer); done(code, signal); });
      child.stdin.on("error", () => {});
      child.stdin.end(stdin);
    });
  } finally {
    if (payloadDir) fs.rmSync(payloadDir, { recursive: true, force: true });
  }
}
