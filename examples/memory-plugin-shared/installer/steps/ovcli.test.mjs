import assert from "node:assert/strict";
import { existsSync, mkdirSync, mkdtempSync, readFileSync, readdirSync, rmSync, statSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import test from "node:test";

import { UNSET } from "../catalog.mjs";
import { createContext } from "../context.mjs";
import { StepFailure } from "../errors.mjs";
import { createPlatform } from "../platform.mjs";
import {
  KEEP, checkServer, gatherCredentials, maskSecret, mergeOvcli, probeServer, readConfField, sameConnectionUrl, writeOvcli,
} from "./ovcli.mjs";

const t = (en) => en;

function merge({ home, file, url, apiKey, account, user, env = {}, lang = "en" }) {
  const read = (path) => { try { return readFileSync(path, "utf8"); } catch { return null; } };
  return mergeOvcli({
    currentText: read(file), url, apiKey, account, user, lang, home,
    env: (name) => env[name], readText: read, join: (...parts) => join(...parts),
  });
}

// What install.sh's json_merge_ovcli gave for each case.
const REUSED = "The new connection could reuse a key from another server. Set its API key and pair any environment key with its own URL, or use a separate connection configuration.";
const CASES = [
  { name: "new file", url: "http://a:1", apiKey: "k1", account: "", user: "", value: { url: "http://a:1", api_key: "k1" } },
  { name: "keep everything", before: { url: "http://a:1", api_key: "old", account: "acc", extra: 1 }, url: "http://a:1/", apiKey: KEEP, account: KEEP, user: KEEP, value: { url: "http://a:1/", api_key: "old", account: "acc", extra: 1 } },
  { name: "url change strips auth, keeps the rest", before: { url: "http://a:1", api_key: "old", account: "x", user_id: "u", extra_headers: { a: 1 }, extra: 1, plugin: { apiKey: "p", claude: { apiKey: "q", keep: true } } }, url: "http://b:2", apiKey: KEEP, account: KEEP, user: KEEP, value: { url: "http://b:2", extra: 1, plugin: { claude: { keep: true } } } },
  { name: "legacy key for another server refuses", legacy: { server: { port: 1999, root_api_key: "r" } }, url: "http://127.0.0.1:1933", apiKey: "", account: "", user: "", refused: REUSED },
  { name: "legacy key on the same server is fine", legacy: { server: { host: "0.0.0.0", port: 1933, root_api_key: "r" } }, url: "http://127.0.0.1:1933/", apiKey: "", account: "", user: "", value: { url: "http://127.0.0.1:1933/", api_key: "" } },
  { name: "env key without URL refuses without a new key", env: { OPENVIKING_API_KEY: "envk" }, url: "http://b:2", apiKey: "", account: "", user: "", refused: REUSED },
  { name: "env key without URL only warns with a new key", env: { OPENVIKING_BEARER_TOKEN: "envk" }, url: "http://b:2", apiKey: "new", account: "", user: "", lang: "zh", value: { url: "http://b:2", api_key: "new" }, warned: "未指定 URL 的环境变量密钥可能覆盖已保存的 API Key，并被发送到新服务。启动 Agent 前，请清除该环境变量或为此密钥指定其服务地址。" },
  { name: "paired env key is fine", env: { OPENVIKING_API_KEY: "envk", OPENVIKING_URL: "http://env" }, url: "http://b:2", apiKey: "", account: "", user: "", value: { url: "http://b:2", api_key: "" } },
  { name: "account cleared, user kept", before: { url: "http://a:1", api_key: "k", account: "acc", user: "usr" }, url: "", apiKey: KEEP, account: "", user: KEEP, value: { url: "http://a:1", api_key: "k", user: "usr" } },
  { name: "malformed file is replaced", raw: "{ not json", url: "http://a:1", apiKey: "k", account: "", user: "", value: { url: "http://a:1", api_key: "k" } },
  { name: "custom legacy path under ~", legacyAt: "cfg/ov.conf", legacy: { api_key: "x" }, url: "http://b:2", apiKey: KEEP, account: KEEP, user: KEEP, refused: REUSED },
];

test("mergeOvcli case by case", (t) => {
  for (const testCase of CASES) {
    const home = mkdtempSync(join(tmpdir(), "ov-merge-"));
    t.after(() => rmSync(home, { recursive: true, force: true }));
    const file = join(home, ".openviking", "ovcli.conf");
    mkdirSync(dirname(file), { recursive: true });
    if (testCase.before) writeFileSync(file, `${JSON.stringify(testCase.before, null, 2)}\n`);
    if (testCase.raw) writeFileSync(file, testCase.raw);
    const env = { ...testCase.env };
    if (testCase.legacy) {
      const legacyFile = join(home, testCase.legacyAt || ".openviking/ov.conf");
      mkdirSync(dirname(legacyFile), { recursive: true });
      writeFileSync(legacyFile, JSON.stringify(testCase.legacy));
      if (testCase.legacyAt) env.OPENVIKING_CONFIG_FILE = `~/${testCase.legacyAt}`;
    }
    const merged = merge({ home, file, url: testCase.url, apiKey: testCase.apiKey, account: testCase.account, user: testCase.user, env, lang: testCase.lang });
    assert.deepEqual(
      { refused: merged.refused || null, value: merged.value || null, warned: merged.warning || null },
      { refused: testCase.refused || null, value: testCase.value || null, warned: testCase.warned || null },
      testCase.name,
    );
  }
});

test("maskSecret, readConfField and URL comparison follow install.sh", () => {
  assert.equal(maskSecret(t, ""), "(not set)");
  assert.equal(maskSecret(t, "12345678"), "****");
  assert.equal(maskSecret(t, "abcdefghijkl"), "abcd…ijkl (12)");
  assert.equal(readConfField('{"url":"x","api_key":"","n":0}', "url"), "x");
  assert.equal(readConfField('{"url":"x","api_key":"","n":0}', "api_key"), "");
  assert.equal(readConfField('{"n":0}', "n"), "0");
  assert.equal(readConfField("{bad", "url"), "");
  assert.equal(readConfField(null, "url"), "");
  assert.equal(sameConnectionUrl("http://a//", "http://a"), true);
  assert.equal(sameConnectionUrl("", ""), false, "an absent URL identifies no server");
});

function setup(t, { conf, env = {}, ui } = {}) {
  const home = mkdtempSync(join(tmpdir(), "ov-cred-"));
  t.after(() => rmSync(home, { recursive: true, force: true }));
  const out = [];
  const io = { stdout: { write: (s) => out.push(s) }, stderr: { write: (s) => out.push(s) }, color: false };
  const platform = createPlatform({ env: { PATH: process.env.PATH, HOME: home, USERPROFILE: home, ...env } });
  if (conf !== undefined) {
    mkdirSync(join(home, ".openviking"), { recursive: true });
    writeFileSync(join(home, ".openviking", "ovcli.conf"), typeof conf === "string" ? conf : JSON.stringify(conf));
  }
  const ctx = createContext({ platform, io, ui, now: () => new Date(1_800_000_000_000) });
  return { home, ctx, out };
}

const flags = (over = {}) => ({ url: "", apiKey: UNSET, account: UNSET, user: UNSET, ...over });

test("credentials without a terminal: flags, then the stored file, then the local default", async (t) => {
  const none = setup(t);
  const conn = await gatherCredentials(none.ctx, flags());
  assert.equal(conn.url, "http://127.0.0.1:1933");
  assert.equal(conn.key, "", "a new default URL inherits no key");

  const stored = setup(t, { conf: { url: "http://s:1", api_key: "storedkey123", account: "a" } });
  const kept = await gatherCredentials(stored.ctx, flags());
  assert.deepEqual([kept.url, kept.key, kept.account], ["http://s:1", KEEP, KEEP]);
  assert.match(stored.out.join(""), /api_key: stor…y123 \(12\)/u);

  const moved = await gatherCredentials(stored.ctx, flags({ url: "http://other:1" }));
  assert.deepEqual([moved.key, moved.account, moved.user], ["", "", ""], "a URL change clears inherited credentials");

  const keyOnly = setup(t, { conf: { api_key: "k-without-url" } });
  const implicit = await gatherCredentials(keyOnly.ctx, flags());
  assert.equal(implicit.url, "", "a stored key without URL pins no URL");
  await checkServer(keyOnly.ctx, implicit, { get: async () => assert.fail("no request without a URL") });
  assert.match(keyOnly.out.join(""), /Skipping the server check/u);
});

test("the server check sends the key as a header only and records each failure class", async (t) => {
  const seen = [];
  const answers = { health: 200, status: 401 };
  const get = async (platform, url, { headers = {} } = {}) => {
    seen.push({ url, headers });
    const code = url.endsWith("/health") ? answers.health : answers.status;
    return { status: code, ok: code >= 200 && code < 300 };
  };
  const platform = createPlatform({ env: { HOME: "/h" } });
  const probe = (key) => probeServer(platform, { url: "http://s:1/", key, account: "acc", user: "" }, { get });
  assert.deepEqual(await probe("secret"), { result: "rejected", code: 401 });
  assert.deepEqual(seen[1], { url: "http://s:1/api/v1/system/status", headers: { Authorization: "Bearer secret", "X-OpenViking-Account": "acc" } });
  assert.ok(!seen.some((call) => call.url.includes("secret")), "the key never appears in a URL");
  assert.equal((await probe("")).result, "key-required");
  answers.status = 500;
  assert.deepEqual(await probe("k"), { result: "http", code: 500 });
  answers.status = 204;
  assert.equal((await probe("k")).result, "ok");
  answers.health = 0;
  assert.equal((await probe("k")).result, "unreachable");

  const { ctx } = setup(t);
  const conn = { url: "http://s:1", key: "k", account: KEEP, user: KEEP, curUrl: "", curKey: "", curAccount: "", curUser: "" };
  answers.health = 0;
  await checkServer(ctx, conn, { get });
  assert.deepEqual(ctx.records.notDone, ["Cannot reach http://s:1. If the server is not running yet, start it before using the plugin."]);
});

test("writeOvcli: backup, merge, 0600, messages; a refusal writes nothing and exits 1", async (t) => {
  const { home, ctx, out } = setup(t, { conf: { url: "http://a:1", api_key: "oldkey12345", extra: true } });
  const file = join(home, ".openviking", "ovcli.conf");
  const conn = { url: "http://b:2", key: "newkey67890", account: "", user: "", curUrl: "http://a:1", curKey: "oldkey12345", curAccount: "", curUser: "" };
  assert.throws(() => writeOvcli(ctx, conn), /before the plan is confirmed/u);
  ctx.confirm();
  writeOvcli(ctx, conn);
  assert.deepEqual(JSON.parse(readFileSync(file, "utf8")), { extra: true, url: "http://b:2", api_key: "newkey67890" });
  assert.ok(existsSync(`${file}.bak.1800000000`));
  if (process.platform !== "win32") {
    assert.equal(statSync(file).mode & 0o777, 0o600);
    assert.equal(statSync(join(home, ".openviking")).mode & 0o777, 0o700);
  }
  const text = out.join("");
  assert.match(text, /Updated: url: http:\/\/a:1 -> http:\/\/b:2/u);
  assert.match(text, /Updated: api_key: oldk…2345 \(11\) -> newk…7890 \(11\)/u);
  assert.ok(!text.includes("newkey67890"), "the key is never printed whole");

  const env = setup(t, { conf: { url: "http://a:1" }, env: { OPENVIKING_API_KEY: "envkey" } });
  env.ctx.confirm();
  const before = readFileSync(join(env.home, ".openviking", "ovcli.conf"), "utf8");
  assert.throws(() => writeOvcli(env.ctx, { url: "http://b:2", key: "", account: "", user: "", curUrl: "http://a:1", curKey: "", curAccount: "", curUser: "" }),
    (error) => error instanceof StepFailure && error.exitCode === 1);
  assert.equal(readFileSync(join(env.home, ".openviking", "ovcli.conf"), "utf8"), before);
  assert.match(env.out.join(""), /could reuse a key from another server/u);
  assert.equal(readdirSync(join(env.home, ".openviking")).filter((name) => name.startsWith("ovcli.conf.bak")).length, 1);
});
