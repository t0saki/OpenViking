import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { existsSync, mkdirSync, mkdtempSync, readFileSync, readdirSync, rmSync, statSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";

import { UNSET } from "../catalog.mjs";
import { createContext } from "../context.mjs";
import { StepFailure } from "../errors.mjs";
import { createPlatform } from "../platform.mjs";
import {
  KEEP, checkServer, gatherCredentials, maskSecret, mergeOvcli, probeServer, readConfField, sameConnectionUrl, writeOvcli,
} from "./ovcli.mjs";

const here = dirname(fileURLToPath(import.meta.url));
const t = (en) => en;

// install.sh's own json_merge_ovcli program, so a change to either side fails here.
function shMergeProgram() {
  const sh = readFileSync(join(here, "..", "..", "install.sh"), "utf8");
  const start = sh.indexOf("node - \"$file\" <<'NODE'\n", sh.indexOf("json_merge_ovcli() {"));
  const body = sh.slice(sh.indexOf("\n", start) + 1);
  return body.slice(0, body.indexOf("\nNODE\n"));
}

function runSh({ home, file, url, apiKey, account, user, env = {}, lang = "en" }) {
  const result = spawnSync(process.execPath, ["-", file], {
    input: shMergeProgram(),
    encoding: "utf8",
    // USERPROFILE: os.homedir() on Windows, which this program reads.
    env: { PATH: process.env.PATH, HOME: home, USERPROFILE: home, OVCLI_URL: url, OVCLI_API_KEY: apiKey, OVCLI_ACCOUNT: account, OVCLI_USER: user, OVCLI_LANG: lang, ...env },
  });
  return { status: result.status, stderr: result.stderr.trim(), text: existsSync(file) ? readFileSync(file, "utf8") : null };
}

function runOurs({ home, file, url, apiKey, account, user, env = {}, lang = "en" }) {
  const read = (path) => { try { return readFileSync(path, "utf8"); } catch { return null; } };
  const merged = mergeOvcli({
    currentText: read(file), url, apiKey, account, user, lang, home,
    env: (name) => env[name], readText: read, join: (...parts) => join(...parts),
  });
  return merged;
}

const CASES = [
  { name: "new file", url: "http://a:1", apiKey: "k1", account: "", user: "" },
  { name: "keep everything", before: { url: "http://a:1", api_key: "old", account: "acc", extra: 1 }, url: "http://a:1/", apiKey: KEEP, account: KEEP, user: KEEP },
  { name: "url change strips auth, keeps the rest", before: { url: "http://a:1", api_key: "old", account: "x", user_id: "u", extra_headers: { a: 1 }, extra: 1, plugin: { apiKey: "p", claude: { apiKey: "q", keep: true } } }, url: "http://b:2", apiKey: KEEP, account: KEEP, user: KEEP },
  { name: "legacy key for another server refuses", legacy: { server: { port: 1999, root_api_key: "r" } }, url: "http://127.0.0.1:1933", apiKey: "", account: "", user: "" },
  { name: "legacy key on the same server is fine", legacy: { server: { host: "0.0.0.0", port: 1933, root_api_key: "r" } }, url: "http://127.0.0.1:1933/", apiKey: "", account: "", user: "" },
  { name: "env key without URL refuses without a new key", env: { OPENVIKING_API_KEY: "envk" }, url: "http://b:2", apiKey: "", account: "", user: "" },
  { name: "env key without URL only warns with a new key", env: { OPENVIKING_BEARER_TOKEN: "envk" }, url: "http://b:2", apiKey: "new", account: "", user: "", lang: "zh" },
  { name: "paired env key is fine", env: { OPENVIKING_API_KEY: "envk", OPENVIKING_URL: "http://env" }, url: "http://b:2", apiKey: "", account: "", user: "" },
  { name: "account cleared, user kept", before: { url: "http://a:1", api_key: "k", account: "acc", user: "usr" }, url: "", apiKey: KEEP, account: "", user: KEEP },
  { name: "malformed file is replaced", raw: "{ not json", url: "http://a:1", apiKey: "k", account: "", user: "" },
  { name: "custom legacy path under ~", legacyAt: "cfg/ov.conf", legacy: { api_key: "x" }, url: "http://b:2", apiKey: KEEP, account: KEEP, user: KEEP },
];

test("mergeOvcli matches install.sh's json_merge_ovcli case by case", (t) => {
  for (const testCase of CASES) {
    const results = [];
    for (const side of ["sh", "ours"]) {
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
      const args = { home, file, url: testCase.url, apiKey: testCase.apiKey, account: testCase.account, user: testCase.user, env, lang: testCase.lang };
      if (side === "sh") {
        const sh = runSh(args);
        results.push({ refused: sh.status === 1 ? sh.stderr : null, text: sh.status === 0 ? sh.text : null, warned: sh.status === 0 && sh.stderr ? sh.stderr : null });
      } else {
        const ours = runOurs(args);
        results.push({
          refused: ours.refused,
          text: ours.value ? `${JSON.stringify(ours.value, null, 2)}\n` : null,
          warned: ours.warning,
        });
      }
    }
    assert.deepEqual(results[1], results[0], testCase.name);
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
    // A StepFailure: install.sh's refusal trips its ERR trap report, exit 1.
    (error) => error instanceof StepFailure && error.exitCode === 1);
  assert.equal(readFileSync(join(env.home, ".openviking", "ovcli.conf"), "utf8"), before);
  assert.match(env.out.join(""), /could reuse a key from another server/u);
  assert.equal(readdirSync(join(env.home, ".openviking")).filter((name) => name.startsWith("ovcli.conf.bak")).length, 1);
});

test("writeOvcli on win32 restricts the backup that holds the old key, as well as the file", () => {
  const platform = createPlatform({ os: "win32", env: { USERPROFILE: "C:\\Users\\j", OPENVIKING_HOME: "D:\\ov" } });
  const file = "D:\\ov\\ovcli.conf";
  const restricted = [];
  const ctx = {
    platform, lang: "en", t: (en) => en, paths: { ovcliConf: file },
    mkdir() {}, info() {}, stderr() {},
    readText: (path) => (path === file ? JSON.stringify({ url: "http://a:1", api_key: "old" }) : null),
    backup: (path) => `${path}.bak.1800000000`,
    writeText() {},
    restrictToUser: (path) => { restricted.push(path); return true; },
  };
  writeOvcli(ctx, { url: "http://a:1", key: "new", account: "", user: "", curUrl: "http://a:1", curKey: "old", curAccount: "", curUser: "" });
  assert.deepEqual(restricted, [`${file}.bak.1800000000`, file]);
});
