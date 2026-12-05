#!/usr/bin/env node
/**
 * One Kimi Code turn over ACP (`kimi acp`, JSON-RPC on stdio), for the kimicode case.
 *
 * Why not `kimi -p`: print mode tears the session down right after the turn
 * without waiting for the queued Stop hook and without closing the session, so
 * Stop and SessionEnd never run there (@moonshot-ai/kimi-code 2.9.0, on every
 * OS). ACP keeps the process alive after the turn and has session/close, which
 * fires SessionEnd, the way an IDE or the TUI ends a session.
 *
 * usage: node kimicode-acp-turn.mjs <kimi executable> <cwd> <prompt> [settle ms]
 * Prints the agent's reply text to stdout and every JSON-RPC message to stderr.
 * Exit 0 when the prompt finished with stopReason end_turn and the session closed.
 */

import { execFileSync, spawn } from "node:child_process";

/** How the agent started the MCP server: every live process whose command line names mcp-proxy.mjs. */
function mcpProcesses() {
  try {
    if (process.platform !== "win32") {
      return execFileSync("ps", ["-eo", "pid,ppid,args"], { encoding: "utf8" }).split("\n").filter((l) => /kimicode.servers.mcp-proxy\.mjs/u.test(l) && !/ps -eo/u.test(l)).join("\n");
    }
    const ps = `${process.env.SystemRoot || "C:\\Windows"}\\System32\\WindowsPowerShell\\v1.0\\powershell.exe`;
    const env = { ...process.env };
    for (const key of Object.keys(env)) if (key.toLowerCase() === "psmodulepath") delete env[key];
    const query = "[Console]::OutputEncoding = [Text.Encoding]::UTF8; Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -match 'kimicode.servers.mcp-proxy' -and $_.ProcessId -ne $PID } | ForEach-Object { $p = Get-CimInstance Win32_Process -Filter \"ProcessId=$($_.ParentProcessId)\"; '{0} parent={1}({2}) exe={3} cmd={4}' -f $_.ProcessId, $p.Name, $_.ParentProcessId, $_.ExecutablePath, $_.CommandLine }";
    return execFileSync(ps, ["-NoProfile", "-NonInteractive", "-Command", query], { encoding: "utf8", env, windowsHide: true, timeout: 30_000 }).trim();
  } catch (error) {
    return `? ${error.message}`;
  }
}

const [exe, cwd, prompt, settleArg] = process.argv.slice(2);
const settleMs = Number(settleArg || 10_000);
const child = spawn(exe, ["acp"], { cwd, stdio: ["pipe", "pipe", "pipe"], windowsHide: true });
child.stderr.setEncoding("utf8");
child.stderr.on("data", (chunk) => process.stderr.write(`[kimi stderr] ${chunk}`));

let nextId = 1;
const pending = new Map();
let reply = "";
let buffer = "";
child.stdout.setEncoding("utf8");
child.stdout.on("data", (chunk) => {
  buffer += chunk;
  let index;
  while ((index = buffer.indexOf("\n")) >= 0) {
    const line = buffer.slice(0, index).trim();
    buffer = buffer.slice(index + 1);
    if (!line) continue;
    process.stderr.write(`<- ${line.slice(0, 1500)}\n`);
    let message;
    try { message = JSON.parse(line); } catch { continue; }
    if (message.id !== undefined && pending.has(message.id) && (message.result !== undefined || message.error !== undefined)) {
      const { resolve } = pending.get(message.id);
      pending.delete(message.id);
      resolve(message);
    } else if (message.method === "session/update") {
      const update = message.params?.update;
      if (update?.sessionUpdate === "agent_message_chunk" && update.content?.type === "text") reply += update.content.text;
    } else if (message.id !== undefined && message.method) {
      // A request from the agent (permission, fs): refuse politely.
      const answer = message.method === "session/request_permission"
        ? { jsonrpc: "2.0", id: message.id, result: { outcome: { outcome: "cancelled" } } }
        : { jsonrpc: "2.0", id: message.id, error: { code: -32601, message: "not supported by the smoke client" } };
      child.stdin.write(`${JSON.stringify(answer)}\n`);
    }
  }
});

function request(method, params, timeoutMs = 180_000) {
  const id = nextId++;
  const line = JSON.stringify({ jsonrpc: "2.0", id, method, params });
  process.stderr.write(`-> ${line.slice(0, 1500)}\n`);
  child.stdin.write(`${line}\n`);
  return new Promise((resolve, reject) => {
    const timer = setTimeout(() => { pending.delete(id); reject(new Error(`${method} timed out after ${timeoutMs} ms`)); }, timeoutMs);
    pending.set(id, { resolve: (m) => { clearTimeout(timer); resolve(m); } });
  });
}

const exited = new Promise((resolve) => child.on("exit", (code, signal) => resolve({ code, signal })));
let ok = false;
try {
  const init = await request("initialize", { protocolVersion: 1, clientCapabilities: { fs: { readTextFile: false, writeTextFile: false }, terminal: false } });
  if (init.error) throw new Error(`initialize: ${JSON.stringify(init.error)}`);
  const created = await request("session/new", { cwd, mcpServers: [] });
  if (created.error) throw new Error(`session/new: ${JSON.stringify(created.error)}`);
  const sessionId = created.result.sessionId;
  const result = await request("session/prompt", { sessionId, prompt: [{ type: "text", text: prompt }] });
  if (result.error) throw new Error(`session/prompt: ${JSON.stringify(result.error)}`);
  process.stderr.write(`[smoke] stopReason ${result.result?.stopReason}; waiting ${settleMs} ms for the Stop hook\n`);
  await new Promise((resolve) => setTimeout(resolve, settleMs));
  for (const line of mcpProcesses().split(/\r?\n/u).filter(Boolean)) process.stderr.write(`[smoke] mcp process: ${line}\n`);
  const closed = await request("session/close", { sessionId }, 60_000);
  if (closed.error) throw new Error(`session/close: ${JSON.stringify(closed.error)}`);
  ok = result.result?.stopReason === "end_turn";
} catch (error) {
  process.stderr.write(`[smoke] ${error.stack || error}\n`);
}
process.stdout.write(`${reply}\n`);
child.stdin.end();
const timer = setTimeout(() => child.kill(), 30_000);
const end = await exited;
clearTimeout(timer);
process.stderr.write(`[smoke] kimi acp exited ${end.code ?? end.signal}\n`);
process.exit(ok ? 0 : 1);
