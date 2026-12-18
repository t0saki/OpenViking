/**
 * Small helpers shared by the smoke driver, the mocks and the host cases.
 * Plain Node, no dependencies.
 */

import { spawn } from "node:child_process";
import { appendFileSync, existsSync, mkdirSync, readFileSync, statSync } from "node:fs";
import path from "node:path";

export const IS_WINDOWS = process.platform === "win32";

/** Append one JSON line; never throws. */
export function appendJsonl(file, value) {
  try {
    mkdirSync(path.dirname(file), { recursive: true });
    appendFileSync(file, `${JSON.stringify(value)}\n`);
  } catch {}
}

export function readJsonl(file) {
  if (!existsSync(file)) return [];
  return readFileSync(file, "utf8").split(/\r?\n/u).filter(Boolean).map((line) => {
    try { return JSON.parse(line); } catch { return { unparsed: line }; }
  });
}

/** The whole body of a request as a Buffer. */
export function readBody(req) {
  return new Promise((resolve) => {
    const chunks = [];
    req.on("data", (chunk) => chunks.push(chunk));
    req.on("end", () => resolve(Buffer.concat(chunks)));
    req.on("error", () => resolve(Buffer.concat(chunks)));
  });
}

/** A body as readable text: JSON re-serialised (so \uXXXX escapes become characters), else UTF-8. */
export function bodyText(buffer) {
  const raw = buffer.toString("utf8");
  try { return { json: JSON.parse(raw), text: JSON.stringify(JSON.parse(raw)) }; } catch { return { json: null, text: raw }; }
}

/** An env copy with names replaced case-insensitively, as Windows treats them; undefined/null deletes. */
export function envWith(base, changes) {
  const out = { ...base };
  for (const [name, value] of Object.entries(changes)) {
    for (const key of Object.keys(out)) {
      if (key.toLowerCase() === name.toLowerCase()) delete out[key];
    }
    if (value !== undefined && value !== null) out[name] = value;
  }
  return out;
}

export function getEnv(env, name) {
  const key = Object.keys(env).find((k) => k.toLowerCase() === name.toLowerCase());
  return key === undefined ? undefined : env[key];
}

/** The first `name` (with PATHEXT on Windows) on PATH of `env`, or null. */
export function which(name, env = process.env) {
  const exts = IS_WINDOWS ? String(getEnv(env, "PATHEXT") || ".COM;.EXE;.BAT;.CMD").split(";") : [""];
  for (const dir of String(getEnv(env, "PATH") || "").split(path.delimiter)) {
    if (!dir) continue;
    for (const ext of [...(IS_WINDOWS && path.extname(name) ? [""] : []), ...exts]) {
      const file = path.join(dir, name + ext);
      try { if (statSync(file).isFile()) return file; } catch {}
    }
  }
  return null;
}

/**
 * Run a program and collect its output; never rejects. A `.cmd`/`.bat` on
 * Windows goes through cmd.exe (Node refuses to spawn it directly).
 * `logFile`: stdout and stderr are also appended there as they arrive.
 */
export function run(file, args = [], { env = process.env, cwd, stdin, timeoutMs = 300_000, logFile, label } = {}) {
  return new Promise((resolve) => {
    const started = Date.now();
    let spawnFile = file;
    let spawnArgs = args;
    let verbatim = false;
    if (IS_WINDOWS && /\.(cmd|bat)$/iu.test(file)) {
      spawnFile = getEnv(env, "ComSpec") || "cmd.exe";
      const quote = (a) => (/[\s"&|<>^()%!]/u.test(a) || a === "" ? `"${String(a).replace(/"/gu, '""')}"` : a);
      spawnArgs = ["/d", "/s", "/c", `"${[file, ...args].map(quote).join(" ")}"`];
      verbatim = true;
    }
    const header = `\n$ ${label ? `[${label}] ` : ""}${[file, ...args].map((a) => JSON.stringify(a)).join(" ")}\n`;
    if (logFile) appendLog(logFile, header);
    let stdout = "";
    let stderr = "";
    let child;
    try {
      child = spawn(spawnFile, spawnArgs, {
        env, cwd, stdio: ["pipe", "pipe", "pipe"], windowsHide: true, windowsVerbatimArguments: verbatim,
      });
    } catch (error) {
      resolve({ code: null, stdout, stderr: String(error), error, ms: 0 });
      return;
    }
    const timer = setTimeout(() => {
      stderr += `\n[smoke] timed out after ${timeoutMs} ms, killing\n`;
      killTree(child);
    }, timeoutMs);
    child.stdout.setEncoding("utf8");
    child.stderr.setEncoding("utf8");
    child.stdout.on("data", (chunk) => { stdout += chunk; if (logFile) appendLog(logFile, chunk); });
    child.stderr.on("data", (chunk) => { stderr += chunk; if (logFile) appendLog(logFile, chunk); });
    child.stdin.on("error", () => {});
    child.stdin.end(stdin ?? "");
    child.on("error", (error) => {
      clearTimeout(timer);
      resolve({ code: null, stdout, stderr: `${stderr}${error}`, error, ms: Date.now() - started });
    });
    child.on("close", (code, signal) => {
      clearTimeout(timer);
      if (logFile) appendLog(logFile, `\n[exit ${code}${signal ? ` signal ${signal}` : ""} after ${Date.now() - started} ms]\n`);
      resolve({ code, signal, stdout, stderr, ms: Date.now() - started });
    });
  });
}

function appendLog(file, text) {
  try {
    mkdirSync(path.dirname(file), { recursive: true });
    appendFileSync(file, text);
  } catch {}
}

function killTree(child) {
  if (IS_WINDOWS && child.pid) {
    try { spawn("taskkill", ["/pid", String(child.pid), "/t", "/f"], { windowsHide: true }); return; } catch {}
  }
  try { child.kill("SIGKILL"); } catch {}
}

export const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

/** Poll `check` until it returns truthy or `ms` passes; returns the last value. */
export async function waitFor(check, { ms = 30_000, every = 500 } = {}) {
  const deadline = Date.now() + ms;
  for (;;) {
    const value = await check();
    if (value || Date.now() > deadline) return value;
    await sleep(every);
  }
}
