import assert from "node:assert/strict";
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import http from "node:http";
import { tmpdir } from "node:os";
import { join } from "node:path";
import test from "node:test";
import { pathToFileURL } from "node:url";

import { curlHeaderLine, httpGet, needsCurl, nodeSupportsEnvProxy } from "./http.mjs";
import { createPlatform } from "./platform.mjs";

const platform = createPlatform({ os: "linux", env: { HOME: "/h" } });

test("a proxy goes through curl unless this Node's fetch honours NODE_USE_ENV_PROXY", () => {
  const p = (env) => createPlatform({ os: "win32", env: { USERPROFILE: "C:\\U", ...env } });
  assert.equal(needsCurl(p({})), false);
  assert.equal(needsCurl(p({ HTTPS_PROXY: "http://proxy:8080" }), "22.20.0"), true);
  assert.equal(needsCurl(p({ HTTPS_PROXY: "http://proxy:8080", NODE_USE_ENV_PROXY: "1" }), "22.21.0"), false);
  assert.equal(needsCurl(p({ https_proxy: "http://proxy:8080", NODE_USE_ENV_PROXY: "1" }), "22.19.0"), true);
  assert.equal(needsCurl(p({ HTTP_PROXY: "http://proxy:8080" }), "24.11.0"), true, "without NODE_USE_ENV_PROXY fetch ignores the proxy");
  assert.equal(nodeSupportsEnvProxy("24.0.0"), true);
  assert.equal(nodeSupportsEnvProxy("22.20.1"), false);
});

test("curl header lines escape quotes and backslashes (install.sh:1853-1857)", () => {
  assert.equal(curlHeaderLine("Authorization", 'Bearer a"b\\c'), 'header = "Authorization: Bearer a\\"b\\\\c"\n');
});

test("file URLs are read from disk; a missing file is no answer", async (t) => {
  const dir = mkdtempSync(join(tmpdir(), "ov-http-"));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  writeFileSync(join(dir, "a.json"), "{}");
  const ok = await httpGet(platform, pathToFileURL(join(dir, "a.json")).href, { toFile: join(dir, "copy") });
  assert.equal(ok.status, 200);
  assert.equal(readFileSync(join(dir, "copy"), "utf8"), "{}");
  assert.equal((await httpGet(platform, pathToFileURL(join(dir, "none")).href)).status, 0);
});

test("HTTP: status, headers, user agent; a refused connection and a timeout are status 0", async (t) => {
  const seen = [];
  const server = http.createServer((req, res) => {
    seen.push({ url: req.url, auth: req.headers.authorization, agent: req.headers["user-agent"] });
    if (req.url === "/slow") return setTimeout(() => res.end("late"), 2000).unref();
    res.statusCode = req.url === "/missing" ? 404 : 200;
    res.end("body");
  });
  await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
  t.after(() => { server.closeAllConnections(); server.close(); });
  const base = `http://127.0.0.1:${server.address().port}`;
  const ok = await httpGet(platform, `${base}/ok`, { headers: { Authorization: "Bearer k" }, userAgent: "ua/1" });
  assert.deepEqual([ok.status, ok.ok, ok.body.toString()], [200, true, "body"]);
  assert.deepEqual(seen[0], { url: "/ok", auth: "Bearer k", agent: "ua/1" });
  const missing = await httpGet(platform, `${base}/missing`);
  assert.deepEqual([missing.status, missing.ok], [404, false]);
  assert.equal((await httpGet(platform, `${base}/slow`, { timeoutMs: 100 })).status, 0);
  assert.equal((await httpGet(platform, "http://127.0.0.1:9/", { timeoutMs: 2000 })).status, 0);
});

const WIN = process.platform === "win32";
// win32: System32\curl.exe by its full path, found through SystemRoot.
const hasCurl = WIN || (() => { try { return createPlatform({ os: "linux", env: { HOME: "/h", PATH: process.env.PATH } }).which("curl") !== null; } catch { return false; } })();
// Every byte value, a CR LF and a trailing newline: curl's status line is cut off the end of the body.
const BINARY = Buffer.concat([Buffer.from(Array.from({ length: 256 }, (_, i) => i)), Buffer.from("\r\n\n")]);

test("behind a proxy without env-proxy support, curl fetches; the key goes in on stdin, never in argv", { skip: !hasCurl }, async (t) => {
  const seen = [];
  const proxy = http.createServer((req, res) => {
    seen.push({ url: req.url, auth: req.headers.authorization });
    if (req.url.endsWith("/short")) return res.writeHead(200, { "Content-Length": 100 }).write("{}", () => res.destroy());
    res.statusCode = req.url.endsWith("/missing") ? 404 : 200;
    res.end(req.url.endsWith("/binary") ? BINARY : "via proxy");
  });
  await new Promise((resolve) => proxy.listen(0, "127.0.0.1", resolve));
  t.after(() => { proxy.closeAllConnections(); proxy.close(); });
  const dir = mkdtempSync(join(tmpdir(), "ov-curl-"));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  const proxyUrl = `http://127.0.0.1:${proxy.address().port}`;
  // No NODE_USE_ENV_PROXY: fetch would ignore the proxy on every Node, which
  // is the case of a user's own Node 22 below 22.21 under the launcher.
  const env = WIN
    ? { USERPROFILE: process.env.USERPROFILE, SystemRoot: process.env.SystemRoot, http_proxy: proxyUrl }
    : { HOME: "/h", PATH: process.env.PATH, http_proxy: proxyUrl };
  const behind = createPlatform({ os: WIN ? "win32" : "linux", env });
  assert.equal(needsCurl(behind), true);
  assert.equal(needsCurl(createPlatform({ os: behind.os, env: { ...env, NODE_USE_ENV_PROXY: "1" } }), "22.20.0"), true);
  const ok = await httpGet(behind, "http://openviking.invalid/api/v1/system/status", { headers: { Authorization: "Bearer secret" }, timeoutMs: 5000, toFile: join(dir, "f") });
  assert.deepEqual([ok.status, ok.ok, ok.body?.toString(), ok.error], [200, true, "via proxy", null]);
  assert.equal(readFileSync(join(dir, "f"), "utf8"), "via proxy");
  assert.deepEqual(seen[0], { url: "http://openviking.invalid/api/v1/system/status", auth: "Bearer secret" });
  const binary = await httpGet(behind, "http://openviking.invalid/dl/binary", { timeoutMs: 5000, toFile: join(dir, "b") });
  assert.equal(binary.status, 200);
  assert.ok(binary.body.equals(BINARY), "the body comes back byte for byte");
  assert.ok(readFileSync(join(dir, "b")).equals(BINARY));
  const missing = await httpGet(behind, "http://openviking.invalid/missing", { timeoutMs: 5000 });
  assert.deepEqual([missing.status, missing.ok], [404, false]);
  // A body cut off after a 200 is a failed download, as `curl -f ... || return 1` makes it in install.sh.
  const short = await httpGet(behind, "http://openviking.invalid/short", { timeoutMs: 5000 });
  assert.deepEqual([short.ok, short.error], [false, "curl exit 18"]);
});
