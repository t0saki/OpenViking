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
 * Cursor's own wrapper around a hook command on Windows, as quoted in its bug
 * reports: the payload is written to a file and piped in.
 * Without a payload file the same pipeline reads this process's stdin.
 */
function cursorWrapper(command, payloadFile) {
  const source = payloadFile ? `Get-Content -LiteralPath ${psLiteral(payloadFile)} -Raw` : "[Console]::In.ReadToEnd()";
  return `$OutputEncoding = [System.Text.Encoding]::UTF8; ${source} | & { $input | ${command} }`;
}

/**
 * The exact process a host starts for a registration.
 *
 * @param {Registration} registration
 * @param {{platform: object, vars?: Record<string,string>, shell?: "powershell"|"pwsh", payloadFile?: string}} options
 *   `vars`: host-provided variables (CLAUDE_PLUGIN_ROOT, ...), exported in env and substituted in text.
 *   `shell`: which Windows PowerShell runs powershell/claude-shell forms (default powershell = 5.1).
 *   `payloadFile`: Cursor only, the file its wrapper reads the payload from.
 *   `gitBash`: CodeBuddy only, the Git Bash it finds on Windows; it then runs
 *   the powershell-form command with `bash.exe -c` instead (getShellConfiguration
 *   in @tencent-ai/codebuddy-code 2.188.1, dist/codebuddy.js).
 * @returns {{file: string, args: string[], options: {cwd?: string, env: object, windowsHide: true,
 *   windowsVerbatimArguments: boolean, shell: false}}}
 */
export function hostInvocation(registration, { platform, vars = {}, shell = "powershell", payloadFile, gitBash = "" } = {}) {
  const env = { ...registration.env, ...vars };
  const cwd = registration.cwd === undefined ? undefined : substitute(registration.cwd, vars);
  const base = { cwd, env, windowsHide: true, windowsVerbatimArguments: false, shell: false };
  const command = substitute(registration.command, vars);
  const args = (registration.args || []).map((arg) => substitute(arg, vars));
  // Windows PowerShell 5.1 exists only on Windows; elsewhere pwsh is the only choice.
  const powershell = !platform.isWindows ? "pwsh" : shell === "pwsh" ? "pwsh.exe" : "powershell.exe";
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
      if (platform.isWindows && gitBash && registration.host === "codebuddy") {
        return { file: gitBash, args: ["-c", command], options: base };
      }
      const script = registration.host === "cursor" ? cursorWrapper(command, payloadFile) : command;
      return { file: powershell, args: ["-NoProfile", "-NonInteractive", "-Command", script], options: base };
    }
    case "claude-shell": {
      if (!platform.isWindows) return { file: "/bin/sh", args: ["-c", command], options: base };
      // Claude Code without Git Bash: PowerShell with -EncodedCommand (UTF-16LE base64).
      const encoded = Buffer.from(command, "utf16le").toString("base64");
      return { file: powershell, args: ["-NoProfile", "-NonInteractive", "-EncodedCommand", encoded], options: base };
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
