#!/usr/bin/env node
/**
 * A mock OpenViking server for the real-agent smoke.
 *
 * Answers every route the plugin's client uses (examples/agent-hook-plugin/lib:
 * ov-http, recall-core, flow/*, mcp-proxy-core) with a small valid body, and
 * appends every request to a JSONL file:
 *   {ts, method, path, query, ua, auth, ovHeaders, status, bytes, body}
 * `body` is the request body as text (JSON re-serialised so CJK is readable),
 * cut at BODY_LIMIT characters.
 *
 * Recall: /api/v1/search/search answers 503 and /api/v1/search/recall 404, so
 * the client falls back to /api/v1/search/find, which returns one memory whose
 * abstract carries RECALL_MARKER (the replay test's mock does the same). A
 * case can then check that the marker reached the model.
 *
 * CLI: node mock-openviking.mjs <log.jsonl> [port]  (prints the URL)
 */

import http from "node:http";
import path from "node:path";
import { fileURLToPath } from "node:url";

import { appendJsonl, bodyText, readBody } from "./lib.mjs";

export const RECALL_MARKER = "OVSMOKE-RECALL-记忆-7f3a";
const BODY_LIMIT = 8000;

function json(res, value, status = 200) {
  const body = Buffer.from(JSON.stringify(value), "utf8");
  res.writeHead(status, { "Content-Type": "application/json; charset=utf-8", "Content-Length": body.length });
  res.end(body);
  return status;
}

const ok = (result = {}) => ({ status: "ok", result });

function memoryHit() {
  return {
    uri: "viking://user/default/memories/events/ovsmoke.md",
    score: 0.95,
    abstract: `${RECALL_MARKER}: the user prefers short answers (用户喜欢简短的回答)`,
    level: 1,
    category: "events",
  };
}

function answerMcp(res, rpc) {
  if (!rpc || rpc.id === undefined || rpc.id === null) {
    res.writeHead(202).end();
    return 202;
  }
  let result = {};
  if (rpc.method === "initialize") {
    result = {
      protocolVersion: rpc.params?.protocolVersion || "2025-03-26",
      capabilities: { tools: {} },
      serverInfo: { name: "mock-openviking", version: "0.0.0" },
    };
  } else if (rpc.method === "tools/list") {
    result = { tools: [] };
  } else if (rpc.method === "resources/list") {
    result = { resources: [] };
  } else if (rpc.method === "prompts/list") {
    result = { prompts: [] };
  }
  return json(res, { jsonrpc: "2.0", id: rpc.id, result });
}

function route(req, res, pathname, parsed) {
  const method = req.method || "GET";
  if (pathname === "/mcp" || pathname.startsWith("/mcp/")) {
    if (method === "GET") { res.writeHead(405).end(); return 405; }
    if (method === "DELETE") { res.writeHead(200).end(); return 200; }
    return answerMcp(res, parsed);
  }
  if (pathname === "/health" || pathname === "/api/v1/health") return json(res, { status: "ok", healthy: true });
  if (pathname === "/api/v1/system/status") return json(res, ok({ initialized: true, version: "0.0.0-smoke" }));
  if (pathname === "/api/v1/search/search") return json(res, { status: "error", error: { message: "not in this mock" } }, 503);
  if (pathname === "/api/v1/search/recall") return json(res, { status: "error", error: { message: "not in this mock" } }, 404);
  if (pathname === "/api/v1/search/find") return json(res, ok({ memories: [memoryHit()], resources: [], skills: [] }));
  if (pathname === "/api/v1/fs/ls") return json(res, ok([]));
  if (pathname === "/api/v1/content/read") return json(res, ok(""));
  if (pathname.startsWith("/api/v1/skills")) return json(res, ok([]));
  if (/^\/api\/v1\/sessions\/[^/]+\/context$/u.test(pathname)) return json(res, ok({ messages: [], latest_archive_overview: "", pre_archive_abstracts: [] }));
  if (/^\/api\/v1\/sessions\/[^/]+\/messages(\/batch)?$/u.test(pathname)) {
    return method === "GET" ? json(res, ok({ messages: [] })) : json(res, ok({ added: 1 }));
  }
  if (/^\/api\/v1\/sessions\/[^/]+\/commit$/u.test(pathname)) return json(res, ok({ status: "accepted", task_id: "ovsmoke-task" }));
  if (pathname.startsWith("/api/v1/privacy-configs/")) return json(res, ok({}));
  return json(res, ok({}));
}

/**
 * Start the mock on 127.0.0.1. Returns {url, port, close()}.
 */
export async function startMockOpenViking({ logFile, port = 0 } = {}) {
  const server = http.createServer(async (req, res) => {
    const url = new URL(req.url || "/", "http://127.0.0.1");
    const raw = await readBody(req);
    const { json: parsed, text } = bodyText(raw);
    let status = 500;
    try {
      status = route(req, res, url.pathname, parsed);
    } catch (error) {
      status = json(res, { status: "error", error: { message: String(error?.message || error) } }, 500);
    }
    const ovHeaders = {};
    for (const [name, value] of Object.entries(req.headers)) {
      if (name.startsWith("x-openviking-") || name === "x-api-key") ovHeaders[name] = name === "x-api-key" ? "<set>" : value;
    }
    appendJsonl(logFile, {
      ts: new Date().toISOString(),
      method: req.method,
      path: url.pathname,
      query: url.search,
      ua: req.headers["user-agent"] || "",
      auth: req.headers.authorization ? "<set>" : "",
      ovHeaders,
      status,
      bytes: raw.length,
      body: text.length > BODY_LIMIT ? `${text.slice(0, BODY_LIMIT)}...<cut>` : text,
    });
  });
  await new Promise((resolve) => server.listen(port, "127.0.0.1", resolve));
  const actual = server.address().port;
  return {
    url: `http://127.0.0.1:${actual}`,
    port: actual,
    close: () => new Promise((resolve) => { server.closeAllConnections?.(); server.close(() => resolve()); }),
  };
}

const isDirectRun = process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url);
if (isDirectRun) {
  const mock = await startMockOpenViking({ logFile: process.argv[2] || "openviking-requests.jsonl", port: Number(process.argv[3] || 0) });
  process.stdout.write(`${mock.url}\n`);
}
