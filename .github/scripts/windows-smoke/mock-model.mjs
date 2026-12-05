#!/usr/bin/env node
/**
 * A mock model endpoint for the real-agent smoke. Every request gets one short
 * assistant text and no tool call, streamed (SSE) when the client asks for it:
 *
 *   POST /v1/messages              Anthropic Messages (stream: true -> SSE)
 *   POST /v1/messages/count_tokens Anthropic token count
 *   POST /v1/responses             OpenAI Responses (stream: true -> SSE)
 *   POST /v1/chat/completions      OpenAI Chat Completions (stream: true -> SSE)
 *   GET  /v1/models                a one-model list in both shapes
 *
 * The same routes answer without the /v1 prefix, for clients whose base URL
 * already ends in /v1. Every request is appended to a JSONL file:
 *   {ts, method, path, wire, stream, model, ua, status, bytes, found, tail}
 * `found` says which of the `watch` strings appear anywhere in the body (so a
 * case can check that recalled context or the prompt reached the model);
 * `tail` is the last characters of the body.
 *
 * CLI: node mock-model.mjs <log.jsonl> [port]  (prints the base URL)
 */

import http from "node:http";
import path from "node:path";
import { fileURLToPath } from "node:url";

import { appendJsonl, bodyText, readBody } from "./lib.mjs";

export const REPLY_TEXT = "好的，已记下。OK, noted (ovsmoke).";
const TAIL = 1500;

let counter = 0;
const nextId = (prefix) => `${prefix}_ovsmoke_${Date.now().toString(36)}${(counter += 1)}`;

function sendJson(res, value, status = 200) {
  const body = Buffer.from(JSON.stringify(value), "utf8");
  res.writeHead(status, { "Content-Type": "application/json; charset=utf-8", "Content-Length": body.length });
  res.end(body);
  return status;
}

function sse(res) {
  res.writeHead(200, { "Content-Type": "text/event-stream; charset=utf-8", "Cache-Control": "no-cache", Connection: "keep-alive" });
  return {
    event(name, data) { res.write(`event: ${name}\ndata: ${JSON.stringify(data)}\n\n`); },
    data(data) { res.write(`data: ${typeof data === "string" ? data : JSON.stringify(data)}\n\n`); },
    end() { res.end(); },
  };
}

// --- Anthropic Messages -----------------------------------------------------

function anthropic(res, body) {
  const model = body?.model || "claude-mock";
  const id = nextId("msg");
  const usage = { input_tokens: 12, output_tokens: 8, cache_creation_input_tokens: 0, cache_read_input_tokens: 0 };
  if (!body?.stream) {
    return sendJson(res, {
      id, type: "message", role: "assistant", model,
      content: [{ type: "text", text: REPLY_TEXT }],
      stop_reason: "end_turn", stop_sequence: null, usage,
    });
  }
  const out = sse(res);
  out.event("message_start", { type: "message_start", message: { id, type: "message", role: "assistant", model, content: [], stop_reason: null, stop_sequence: null, usage: { ...usage, output_tokens: 1 } } });
  out.event("content_block_start", { type: "content_block_start", index: 0, content_block: { type: "text", text: "" } });
  out.event("ping", { type: "ping" });
  const half = Math.ceil(REPLY_TEXT.length / 2);
  for (const part of [REPLY_TEXT.slice(0, half), REPLY_TEXT.slice(half)]) {
    out.event("content_block_delta", { type: "content_block_delta", index: 0, delta: { type: "text_delta", text: part } });
  }
  out.event("content_block_stop", { type: "content_block_stop", index: 0 });
  out.event("message_delta", { type: "message_delta", delta: { stop_reason: "end_turn", stop_sequence: null }, usage: { output_tokens: 8 } });
  out.event("message_stop", { type: "message_stop" });
  out.end();
  return 200;
}

// --- OpenAI Responses -------------------------------------------------------

function responses(res, body) {
  const model = body?.model || "gpt-mock";
  const id = nextId("resp");
  const itemId = nextId("msg");
  const created = Math.floor(Date.now() / 1000);
  const usage = { input_tokens: 12, input_tokens_details: { cached_tokens: 0 }, output_tokens: 8, output_tokens_details: { reasoning_tokens: 0 }, total_tokens: 20 };
  const message = { id: itemId, type: "message", status: "completed", role: "assistant", content: [{ type: "output_text", text: REPLY_TEXT, annotations: [] }] };
  const full = { id, object: "response", created_at: created, status: "completed", model, output: [message], usage, error: null, incomplete_details: null };
  if (!body?.stream) return sendJson(res, full);
  const out = sse(res);
  let seq = 0;
  const ev = (type, data) => out.event(type, { type, sequence_number: (seq += 1) - 1, ...data });
  const pending = { ...full, status: "in_progress", output: [], usage: null };
  ev("response.created", { response: pending });
  ev("response.in_progress", { response: pending });
  ev("response.output_item.added", { output_index: 0, item: { ...message, status: "in_progress", content: [] } });
  ev("response.content_part.added", { item_id: itemId, output_index: 0, content_index: 0, part: { type: "output_text", text: "", annotations: [] } });
  const half = Math.ceil(REPLY_TEXT.length / 2);
  for (const delta of [REPLY_TEXT.slice(0, half), REPLY_TEXT.slice(half)]) {
    ev("response.output_text.delta", { item_id: itemId, output_index: 0, content_index: 0, delta, logprobs: [] });
  }
  ev("response.output_text.done", { item_id: itemId, output_index: 0, content_index: 0, text: REPLY_TEXT, logprobs: [] });
  ev("response.content_part.done", { item_id: itemId, output_index: 0, content_index: 0, part: { type: "output_text", text: REPLY_TEXT, annotations: [] } });
  ev("response.output_item.done", { output_index: 0, item: message });
  ev("response.completed", { response: full });
  out.end();
  return 200;
}

// --- OpenAI Chat Completions --------------------------------------------------

function chat(res, body) {
  const model = body?.model || "gpt-mock";
  const id = nextId("chatcmpl");
  const created = Math.floor(Date.now() / 1000);
  const usage = { prompt_tokens: 12, completion_tokens: 8, total_tokens: 20 };
  if (!body?.stream) {
    return sendJson(res, {
      id, object: "chat.completion", created, model,
      choices: [{ index: 0, message: { role: "assistant", content: REPLY_TEXT }, finish_reason: "stop", logprobs: null }],
      usage,
    });
  }
  const out = sse(res);
  const chunk = (delta, finish = null, extra = {}) => out.data({ id, object: "chat.completion.chunk", created, model, choices: [{ index: 0, delta, finish_reason: finish, logprobs: null }], ...extra });
  chunk({ role: "assistant", content: "" });
  const half = Math.ceil(REPLY_TEXT.length / 2);
  chunk({ content: REPLY_TEXT.slice(0, half) });
  chunk({ content: REPLY_TEXT.slice(half) });
  chunk({}, "stop");
  if (body?.stream_options?.include_usage) out.data({ id, object: "chat.completion.chunk", created, model, choices: [], usage });
  out.data("[DONE]");
  out.end();
  return 200;
}

function models(res) {
  const list = [
    { id: "claude-mock", type: "model", display_name: "Mock", created_at: "2026-01-01T00:00:00Z", object: "model", created: 1767225600, owned_by: "ovsmoke" },
    { id: "gpt-mock", type: "model", display_name: "Mock", created_at: "2026-01-01T00:00:00Z", object: "model", created: 1767225600, owned_by: "ovsmoke" },
  ];
  return sendJson(res, { object: "list", data: list, has_more: false, first_id: list[0].id, last_id: list.at(-1).id, models: list.map((m) => ({ ...m, slug: m.id })) });
}

function wireOf(pathname) {
  const p = pathname.replace(/^\/v1(?=\/)/u, "");
  if (p === "/messages/count_tokens") return "anthropic-count";
  if (p === "/messages") return "anthropic";
  if (p === "/responses") return "responses";
  if (p === "/chat/completions") return "chat";
  if (p === "/models" || p.startsWith("/models/")) return "models";
  return "other";
}

/** Start the mock on 127.0.0.1. Returns {url, port, close()}; `url` has no /v1. */
export async function startMockModel({ logFile, port = 0, watch = [] } = {}) {
  const server = http.createServer(async (req, res) => {
    const url = new URL(req.url || "/", "http://127.0.0.1");
    const raw = await readBody(req);
    const { json, text } = bodyText(raw);
    const wire = wireOf(url.pathname);
    let status = 404;
    try {
      if (wire === "anthropic") status = anthropic(res, json);
      else if (wire === "anthropic-count") status = sendJson(res, { input_tokens: 12 });
      else if (wire === "responses") status = responses(res, json);
      else if (wire === "chat") status = chat(res, json);
      else if (wire === "models") status = models(res);
      else status = sendJson(res, { error: { type: "not_found_error", message: `ovsmoke mock has no ${req.method} ${url.pathname}` } }, 404);
    } catch (error) {
      if (!res.headersSent) status = sendJson(res, { error: { type: "api_error", message: String(error?.message || error) } }, 500);
      else res.end();
    }
    const found = {};
    for (const needle of watch) found[needle] = text.includes(needle) || raw.toString("utf8").includes(needle);
    appendJsonl(logFile, {
      ts: new Date().toISOString(),
      method: req.method,
      path: url.pathname,
      query: url.search,
      wire,
      stream: Boolean(json?.stream),
      model: json?.model || "",
      ua: req.headers["user-agent"] || "",
      status,
      bytes: raw.length,
      found,
      tail: text.length > TAIL ? `...${text.slice(-TAIL)}` : text,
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
  const mock = await startMockModel({ logFile: process.argv[2] || "model-requests.jsonl", port: Number(process.argv[3] || 0) });
  process.stdout.write(`${mock.url}\n`);
}
