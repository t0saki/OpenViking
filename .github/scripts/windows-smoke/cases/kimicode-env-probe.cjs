/**
 * Observation only, for the kimicode case: loaded next to ../hook-probe.cjs
 * through NODE_OPTIONS. For each of our hook / MCP scripts it appends the
 * environment Kimi gave the process (KIMI_*, ComSpec, PATH head, the node that
 * ran it) to OVSMOKE_KIMI_ENV_LOG. Never changes what the script does.
 */
"use strict";

try {
  const script = process.argv[1] || "";
  const log = process.env.OVSMOKE_KIMI_ENV_LOG;
  if (log && /[\\/](hook\.mjs|uri-guard\.mjs|mcp-proxy\.mjs)$/u.test(script)) {
    const env = {};
    for (const [key, value] of Object.entries(process.env)) {
      if (/^(KIMI_|OPENVIKING_HOOK|ComSpec$|PROMPT$|SHELL$|PSModulePath$|MSYSTEM$)/iu.test(key)) env[key] = value;
    }
    require("node:fs").appendFileSync(log, `${JSON.stringify({
      ts: new Date().toISOString(),
      pid: process.pid,
      ppid: process.ppid,
      argv: process.argv.slice(1),
      execPath: process.execPath,
      cwd: process.cwd(),
      pathHead: String(process.env.PATH || process.env.Path || "").split(require("node:path").delimiter).slice(0, 4),
      env,
    })}\n`);
  }
} catch {}
