import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { createHash } from "node:crypto";
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import test from "node:test";
import { pathToFileURL } from "node:url";

import {
  createBundle, downloadBases, fetchArchive, parseResolverAnswers, resolveRelease, resolveSourceMode, resolverNames,
  selectDownloadBase, userAgent,
} from "./bundle.mjs";
import { createContext } from "./context.mjs";
import { InstallerExit } from "./errors.mjs";
import { createPlatform } from "./platform.mjs";

const BASES = ["https://docs.openviking.net/dl", "https://docs.openviking.ai/dl"];
const SHA = "a".repeat(64);
const answer = (value) => JSON.stringify(value);

test("resolver: schema 1 and every *_url under a configured base, rebased onto the base in use", () => {
  const parsed = parseResolverAnswers([
    ["claude", answer({ schema: 1, version: "20261204-abc", bundle_url: "https://docs.openviking.ai/dl/releases/x.zip", sha256: SHA.toUpperCase() })],
  ], "https://docs.openviking.net/dl", BASES);
  assert.deepEqual(parsed, {
    version: "20261204-abc",
    bundle_url: "https://docs.openviking.net/dl/releases/x.zip",
    sha256: SHA,
  });
});

test("resolver: answers that break a trust rule are ignored whole", () => {
  const base = BASES[0];
  const cases = [
    { schema: 2, version: "v1" },
    { schema: 1, version: "v1", bundle_url: "https://evil.example/dl/x.zip", sha256: SHA },
    { schema: 1, version: "v1", git_url: "https://docs.openviking.net/dl/x y.git" },
    { schema: 1, version: "v1", source_url: 42 },
    // A prefix that only looks like a base: "dl" vs "dl-evil".
    { schema: 1, version: "v1", bundle_url: "https://docs.openviking.net/dl-evil/x.zip", sha256: SHA },
  ];
  for (const body of cases) {
    assert.deepEqual(parseResolverAnswers([["claude", answer(body)]], base, BASES), {}, JSON.stringify(body));
  }
  assert.deepEqual(parseResolverAnswers([["claude", "<html>"], ["codex", null]], base, BASES), {});
});

test("resolver: a bundle needs a 64-hex sha256; a bad version is skipped; first valid of each wins", () => {
  const base = BASES[0];
  const parsed = parseResolverAnswers([
    ["claude", answer({ schema: 1, version: "bad version!", bundle_url: `${base}/a.zip` })],
    ["codex", answer({ schema: 1, version: "v2", git_url: `${base}/plugins/memory-plugins.git` })],
    ["cursor", answer({ schema: 1, version: "v3", bundle_url: `${base}/b.zip`, sha256: SHA, git_url: `${base}/other.git` })],
  ], base, BASES);
  assert.deepEqual(parsed, { version: "v2", git_url: `${base}/plugins/memory-plugins.git`, bundle_url: `${base}/b.zip`, sha256: SHA });
});

test("resolveRelease asks once per resolver name, honours the skip switch and an explicit Codex URL", async () => {
  const asked = [];
  const get = async (platform, url, { userAgent: agent }) => {
    asked.push([url, agent]);
    if (url.endsWith("/codex.json")) return { ok: true, body: Buffer.from(answer({ schema: 1, version: "v9", git_url: `${BASES[0]}/g.git` })) };
    return { ok: false, status: 404, body: null };
  };
  const platform = createPlatform({ os: "linux", arch: "x64", env: { HOME: "/h", OPENVIKING_INSTALL_SITE: "https://site.test/" } });
  const release = await resolveRelease(platform, { mode: "archive", names: ["claude", "codex"], base: BASES[0], bases: BASES, get });
  assert.deepEqual(release, { version: "v9", bundleUrl: "", sha256: "", gitUrl: `${BASES[0]}/g.git` });
  assert.deepEqual(asked.map(([url]) => url), ["https://site.test/install/v1/claude.json", "https://site.test/install/v1/codex.json"]);
  assert.match(asked[0][1], /^openviking-installer\/\S+ \(linux; x86_64\)$/u);

  const pinned = createPlatform({ os: "linux", env: { HOME: "/h", OPENVIKING_CODEX_TOS_GIT_URL: "https://mine/g.git" } });
  assert.equal((await resolveRelease(pinned, { mode: "archive", names: ["codex"], base: BASES[0], bases: BASES, get })).gitUrl, "");
  asked.length = 0;
  for (const skip of ["1", "yes"]) {
    const skipped = createPlatform({ os: "linux", env: { HOME: "/h", OPENVIKING_SKIP_VERSION_CHECK: skip } });
    assert.equal((await resolveRelease(skipped, { mode: "archive", names: ["claude"], base: BASES[0], bases: BASES, get })).version, "");
  }
  assert.equal((await resolveRelease(platform, { mode: "dev", names: ["claude"], base: "", bases: BASES, get })).version, "");
  assert.equal(asked.length, 0);
});

test("resolver names: cli dropped, Desktop asks for dsh, a TraeCode command for trae-cli", () => {
  assert.deepEqual(resolverNames(["claude", "codex", "dsh-desktop", "dsh", "cli", "cursor"], ["codex", "/opt/traex", "my-codex"]),
    ["claude", "codex", "trae-cli", "dsh", "cursor"]);
});

test("user agent names the OS and architecture the way uname does on POSIX", () => {
  assert.match(userAgent(createPlatform({ os: "darwin", arch: "arm64", env: { HOME: "/h" } }), "v"), /\(darwin; arm64\)$/u);
  assert.match(userAgent(createPlatform({ os: "linux", arch: "arm64", env: { HOME: "/h" } }), "v"), /\(linux; aarch64\)$/u);
  assert.equal(userAgent(createPlatform({ os: "win32", arch: "x64", env: { USERPROFILE: "C:\\u" } }), "v"), "openviking-installer/v (windows; x86_64)");
});

test("source mode: dev from a checkout unless --dist tos, an archive URL or --source; bad values exit 2", () => {
  const env = (vars = {}) => (name) => vars[name];
  assert.deepEqual(resolveSourceMode({}, { checkoutDir: "/repo", env: env() }), { mode: "dev", retired: false });
  assert.equal(resolveSourceMode({ dist: "tos" }, { checkoutDir: "/repo", env: env() }).mode, "archive");
  assert.equal(resolveSourceMode({}, { checkoutDir: "/repo", env: env({ OPENVIKING_MARKETPLACE_ARCHIVE_URL: "x" }) }).mode, "archive");
  assert.equal(resolveSourceMode({}, { checkoutDir: null, env: env() }).mode, "archive");
  assert.equal(resolveSourceMode({ source: "dev", dist: "tos" }, { checkoutDir: "/repo", env: env() }).mode, "dev");
  assert.deepEqual(resolveSourceMode({ source: "remote" }, { checkoutDir: null, env: env() }), { mode: "archive", retired: true });
  assert.equal(resolveSourceMode({ dist: "github" }, { checkoutDir: null, env: env() }).retired, true);
  assert.equal(resolveSourceMode({}, { checkoutDir: null, env: env({ OPENVIKING_REPO_REF: "x" }) }).retired, true);
  for (const bad of [{ dist: "gitlab" }, { source: "git" }]) {
    assert.throws(() => resolveSourceMode(bad, { checkoutDir: null, env: env() }), (error) => error.exitCode === 2);
  }
});

test("download bases: env list, legacy name, defaults; the first base to answer wins, else the first", async () => {
  assert.deepEqual(downloadBases(createPlatform({ os: "linux", env: { HOME: "/h" } })), BASES);
  assert.deepEqual(downloadBases(createPlatform({ os: "linux", env: { HOME: "/h", OPENVIKING_TOS_BASE: "a b" } })), ["a", "b"]);
  const platform = createPlatform({ os: "linux", env: { HOME: "/h", OPENVIKING_DOWNLOAD_BASE: "https://slow/dl/ https://fast/dl" } });
  const get = (p, url) => new Promise((resolve) => setTimeout(() => resolve({ ok: true }), url.startsWith("https://slow") ? 50 : 1));
  const chosen = await selectDownloadBase(platform, { get });
  assert.deepEqual(chosen, {
    base: "https://fast/dl",
    codexGitUrl: "https://fast/dl/plugins/memory-plugins.git",
    claudeMarketplaceUrl: "https://fast/dl/plugins/claude/marketplace.json",
  });
  const down = await selectDownloadBase(platform, { get: async () => ({ ok: false }) });
  assert.equal(down.base, "https://slow/dl", "no answer: the first base, one trailing slash dropped");
});

function zipTree(t, files) {
  const dir = mkdtempSync(join(tmpdir(), "ov-zip-"));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  for (const [rel, text] of Object.entries(files)) {
    mkdirSync(join(dir, "src", rel, ".."), { recursive: true });
    writeFileSync(join(dir, "src", rel), text);
  }
  const zip = join(dir, "bundle.zip");
  execFileSync("zip", ["-qr", zip, "."], { cwd: join(dir, "src") });
  return { zip, sha: createHash("sha256").update(readFileSync(zip)).digest("hex") };
}

function context(t) {
  const home = mkdtempSync(join(tmpdir(), "ov-bundle-home-"));
  t.after(() => rmSync(home, { recursive: true, force: true }));
  const out = [];
  const io = { stdout: { write: (s) => out.push(s) }, stderr: { write: (s) => out.push(s) }, color: false };
  const platform = createPlatform({ env: { ...process.env, HOME: home, USERPROFILE: home, OPENVIKING_HOME: "" } });
  return { home, out, ctx: createContext({ platform, io }) };
}

const hasZip = (() => { try { execFileSync("zip", ["-v"], { stdio: "ignore" }); return true; } catch { return false; } })();

test("bundle: download from a file URL, checksum, single top directory, marker; then refuses a foreign dir", { skip: !hasZip || process.platform === "win32" }, async (t) => {
  const { zip, sha } = zipTree(t, { "top/.claude-plugin/marketplace.json": "{}", "top/agent-hook-plugin/a.txt": "x" });
  const { home, ctx, out } = context(t);
  const dest = join(home, ".openviking", "memory-plugin-marketplace");
  await assert.rejects(fetchArchive(ctx, pathToFileURL(zip).href, dest, ".claude-plugin/marketplace.json", sha));
  ctx.confirm();
  assert.equal(await fetchArchive(ctx, pathToFileURL(zip).href, dest, ".claude-plugin/marketplace.json", sha), true);
  assert.ok(existsSync(join(dest, ".openviking-archive-source")));
  assert.equal(readFileSync(join(dest, "agent-hook-plugin", "a.txt"), "utf8"), "x");

  await assert.rejects(fetchArchive(ctx, pathToFileURL(zip).href, dest, ".claude-plugin/marketplace.json", "b".repeat(64)),
    (error) => error instanceof InstallerExit && error.exitCode === 1);
  assert.match(out.join(""), /does not match the checksum/u);
  assert.match(out.join(""), new RegExp(`expected sha256 ${"b".repeat(64)}, got ${sha}`, "u"));

  rmSync(join(dest, ".openviking-archive-source"));
  await assert.rejects(fetchArchive(ctx, pathToFileURL(zip).href, dest, ".claude-plugin/marketplace.json"),
    /exists and is not an OpenViking archive/u);
  assert.equal(await fetchArchive(ctx, pathToFileURL(join(home, "missing.zip")).href, join(home, "other"), "x"), false);
});

test("bundle: a zip without the required file is refused; a root-level layout is accepted", { skip: !hasZip || process.platform === "win32" }, async (t) => {
  const { ctx, home } = context(t);
  ctx.confirm();
  const bad = zipTree(t, { "top/readme.txt": "x" });
  await assert.rejects(fetchArchive(ctx, pathToFileURL(bad.zip).href, join(home, "b1"), ".claude-plugin/marketplace.json"),
    /unexpected archive layout/u);
  const flat = zipTree(t, { ".claude-plugin/marketplace.json": "{}", "agent-hook-plugin/x": "1" });
  assert.equal(await fetchArchive(ctx, pathToFileURL(flat.zip).href, join(home, "b2"), ".claude-plugin/marketplace.json"), true);
  assert.ok(existsSync(join(home, "b2", "agent-hook-plugin", "x")));
});

test("createBundle: plans without fetching, fetches once after confirm, override skips the checksum", async (t) => {
  const { ctx, home } = context(t);
  const calls = [];
  ctx.state.downloadBase = "https://base/dl";
  ctx.state.release = { bundleUrl: "https://base/dl/releases/v.zip", sha256: SHA };
  const fetch = async (c, url, dest, need, sha) => {
    calls.push([url, sha]);
    mkdirSync(join(dest, ".claude-plugin"), { recursive: true });
    writeFileSync(join(dest, ".claude-plugin", "marketplace.json"), "{}");
    return true;
  };
  const bundle = createBundle(ctx, { mode: "archive", checkoutDir: null, fetch });
  assert.equal(bundle.plannedRoot, join(home, ".openviking", "memory-plugin-marketplace"));
  await assert.rejects(bundle.ensure(), /only after the plan is confirmed/u);
  ctx.confirm();
  assert.equal(await bundle.ensure(), bundle.plannedRoot);
  await bundle.ensure();
  assert.deepEqual(calls, [["https://base/dl/releases/v.zip", SHA]]);
  assert.equal(bundle.dir(".claude-plugin"), join(bundle.plannedRoot, ".claude-plugin"));
  assert.equal(bundle.dir("absent"), null);

  const failing = createBundle(ctx, { mode: "archive", checkoutDir: null, fetch: async () => false });
  await assert.rejects(failing.ensure(), (error) => error.exitCode === 1 && /Plugin bundle download failed/u.test(error.userMessage));

  const overridden = createContext({ platform: createPlatform({ env: { HOME: home, USERPROFILE: home, OPENVIKING_MARKETPLACE_ARCHIVE_URL: "https://mine/b.zip" } }), io: { stdout: { write() {} }, stderr: { write() {} } } });
  overridden.state.release = { bundleUrl: "https://base/dl/releases/v.zip", sha256: SHA };
  overridden.confirm();
  calls.length = 0;
  await createBundle(overridden, { mode: "archive", checkoutDir: null, fetch }).ensure();
  assert.deepEqual(calls, [["https://mine/b.zip", ""]], "an override bundle is not checksum-verified");
});

test("createBundle in dev mode uses the checkout's examples", async (t) => {
  const { ctx } = context(t);
  const checkout = mkdtempSync(join(tmpdir(), "ov-checkout-"));
  t.after(() => rmSync(checkout, { recursive: true, force: true }));
  mkdirSync(join(checkout, "examples", ".claude-plugin"), { recursive: true });
  writeFileSync(join(checkout, "examples", ".claude-plugin", "marketplace.json"), "{}");
  const bundle = createBundle(ctx, { mode: "dev", checkoutDir: checkout });
  assert.equal(bundle.plannedRoot, join(checkout, "examples"));
  ctx.confirm();
  assert.equal(await bundle.ensure(), join(checkout, "examples"));
});
