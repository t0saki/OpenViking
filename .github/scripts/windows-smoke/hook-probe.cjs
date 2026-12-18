/**
 * Observation only: loaded into every Node process the agent starts, through
 * NODE_OPTIONS=--require <this file>. When the process is one of our hook
 * scripts it appends one JSON line to OVSMOKE_PROBE_LOG saying who started
 * it: the parent's image name (tasklist on Windows, /proc on Linux), the argv,
 * the cwd and a few environment hints of the shell in between. It never
 * changes what the hook does, and stays silent on any error.
 */
"use strict";

const PATTERN = /[\\/](hook\.mjs|uri-guard\.mjs|statusline\.mjs|statusline-launch\.mjs|skill-experience\.mjs|mcp-proxy\.mjs)$/u;

try {
  const script = process.argv[1] || "";
  const log = process.env.OVSMOKE_PROBE_LOG;
  if (log && (PATTERN.test(script) || process.env.OV_HOOK_WORKER === "1")) {
    const fs = require("node:fs");
    const { execFileSync } = require("node:child_process");
    let parent = "";
    let parentCommand = "";
    try {
      if (process.platform === "win32") {
        const out = execFileSync("tasklist.exe", ["/FI", `PID eq ${process.ppid}`, "/FO", "CSV", "/NH"], { encoding: "utf8", windowsHide: true, timeout: 3000 });
        parent = (/^"([^"]+)"/u.exec(out.trim()) || [])[1] || out.trim();
        // The parent's command line (how the agent started the shell). Costs about a second,
        // so only for the hook process itself, not for a detached worker.
        if (process.env.OV_HOOK_WORKER !== "1") {
          const ps = `${process.env.SystemRoot || "C:\\Windows"}\\System32\\WindowsPowerShell\\v1.0\\powershell.exe`;
          const query = `[Console]::OutputEncoding = [Text.Encoding]::UTF8; (Get-CimInstance Win32_Process -Filter 'ProcessId=${process.ppid}').CommandLine`;
          try {
            parentCommand = execFileSync(ps, ["-NoProfile", "-NonInteractive", "-Command", query], { encoding: "utf8", windowsHide: true, timeout: 10000 }).trim();
          } catch (error) {
            parentCommand = `? ${error.message}`;
          }
        }
      } else {
        parentCommand = fs.readFileSync(`/proc/${process.ppid}/cmdline`, "utf8").split("\0").filter(Boolean).join(" ");
        parent = parentCommand.split(" ")[0];
      }
    } catch (error) {
      parent = `? ${error.message}`;
    }
    const pick = (names) => Object.fromEntries(names.filter((n) => process.env[n] !== undefined).map((n) => [n, process.env[n]]));
    fs.appendFileSync(log, `${JSON.stringify({
      ts: new Date().toISOString(),
      pid: process.pid,
      ppid: process.ppid,
      parent,
      parentCommand,
      argv: process.argv.slice(1),
      cwd: process.cwd(),
      worker: process.env.OV_HOOK_WORKER === "1",
      env: pick(["SHLVL", "MSYSTEM", "CLAUDE_PLUGIN_ROOT", "CLAUDE_PROJECT_DIR", "OPENVIKING_HOOK_EVENT", "OPENVIKING_HOOK_SOURCE", "PSExecutionPolicyPreference"]),
      psModulePathHasCore: /PowerShell[\\/]7|powershell[\\/]Modules/iu.test(process.env.PSModulePath || ""),
    })}\n`);
  }
} catch {}
