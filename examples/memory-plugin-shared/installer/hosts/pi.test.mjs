import assert from "node:assert/strict";
import { chmodSync, existsSync, mkdirSync, mkdtempSync, readFileSync, readdirSync, rmSync, writeFileSync } from "node:fs";
import { EventEmitter } from "node:events";
import { tmpdir } from "node:os";
import path from "node:path";
import test from "node:test";

import { harness } from "../catalog.mjs";
import { WriteBeforeConfirmError, createContext } from "../context.mjs";
import { resolveHarnessPaths } from "../detect.mjs";
import { createPlatform } from "../platform.mjs";
import { memoryProbe } from "../../testing/memory-probe.mjs";
import { createPiHost, listsExtensionPackage, piRemoveHint, versionAtLeast } from "./pi.mjs";

// Skipped on Windows: the fake CLIs here are #! scripts on a ":"-separated PATH,
// which Windows cannot start. Linux runs these; the win32 tests in this file
// drive the same step down its Windows branch.
const POSIX_FAKE_CLIS = { skip: process.platform === "win32" && "fake CLIs are #! scripts Windows cannot start" };

const SPEC = harness("pi");

function fakeCli(binDir, name, body) {
  mkdirSync(binDir, { recursive: true });
  const file = path.join(binDir, name);
  writeFileSync(file, `#!${process.execPath}\n${body}\n`);
  chmodSync(file, 0o755);
}

// Each fake appends its argv and cwd to $FAKE_LOG.
const LOG_LINE = 'require("node:fs").appendFileSync(process.env.FAKE_LOG, JSON.stringify({ cli: require("node:path").basename(process.argv[1]), argv: process.argv.slice(2), cwd: process.cwd() }) + "\\n");';

function setup(t, { npmExit = 0, withPi = true, withNpm = true, nodeVersion = "22.19.0", listOutput = "" } = {}) {
  const parent = mkdtempSync(path.join(tmpdir(), "ov-pi-"));
  t.after(() => rmSync(parent, { recursive: true, force: true }));
  const home = path.join(parent, "Jane O'Doe 张三");
  const bin = path.join(home, "bin");
  mkdirSync(home);
  const log = path.join(parent, "calls.log");
  writeFileSync(log, "");
  if (withPi) fakeCli(bin, "pi", `${LOG_LINE}\nif (process.argv[2] === "list") process.stdout.write(${JSON.stringify(listOutput)});`);
  if (withNpm) {
    fakeCli(bin, "npm", `${LOG_LINE}\nconst fs = require("node:fs");\nif (${npmExit}) process.exit(${npmExit});\nfs.mkdirSync("node_modules/@modelcontextprotocol", { recursive: true });\nfs.writeFileSync("node_modules/@modelcontextprotocol/marker", "ci");`);
  }
  const bundle = path.join(parent, "bundle");
  const ext = path.join(bundle, "pi-coding-agent-extension");
  for (const [file, text] of Object.entries({
    "index.ts": "export default function () {}\n",
    "lib/mcp-bridge.mjs": "export {};\n",
    "shared/credentials.mjs": "export {};\n",
    "shared/ov-http.mjs": "export {};\n",
    "shared/mcp-proxy-config.mjs": "export {};\n",
    "shared/recall-core.mjs": "export {};\n",
    "package.json": "{\"name\":\"x\",\"type\":\"module\"}\n",
    "node_modules/old/index.js": "\n",
  })) {
    mkdirSync(path.dirname(path.join(ext, file)), { recursive: true });
    writeFileSync(path.join(ext, file), text);
  }
  const out = [];
  const io = { stdout: { write: (s) => out.push(s) }, stderr: { write: (s) => out.push(s) }, color: false };
  const platform = createPlatform({
    // Without npm, PATH holds only our bin and node: a system npm must not be found.
    env: { HOME: home, USERPROFILE: home, FAKE_LOG: log, PATH: withNpm ? `${bin}:${path.dirname(process.execPath)}:/usr/bin:/bin` : bin },
  });
  const ensure = async () => {
    if (!ctx.confirmed) throw new WriteBeforeConfirmError("download", bundle);
    return bundle;
  };
  const ctx = createContext({ platform, io, state: { sourceMode: "archive" }, bundle: { mode: "archive", root: bundle, plannedRoot: bundle, ensure } });
  const sel = { id: "pi", publicId: "pi", spec: SPEC, bin: null, label: "pi", paths: resolveHarnessPaths(platform, SPEC) };
  const host = createPiHost({ syncSharedRuntime: async () => true, nodeVersion });
  const calls = () => readFileSync(log, "utf8").trim().split("\n").filter(Boolean).map((line) => JSON.parse(line));
  return { home, ctx, sel, host, out, calls };
}

test("install copies the extension, runs npm ci in the staged copy, swaps it in and drops a stale package entry", POSIX_FAKE_CLIS, async (t) => {
  const { ctx, sel, host, home, calls } = setup(t);
  await assert.rejects(host.install(ctx, sel), WriteBeforeConfirmError);
  assert.equal(existsSync(path.join(home, ".pi")), false);
  ctx.confirm();
  assert.deepEqual(await host.install(ctx, sel), { status: "done" });
  const dest = path.join(home, ".pi", "agent", "extensions", "openviking");
  assert.ok(existsSync(path.join(dest, "index.ts")));
  assert.ok(existsSync(path.join(dest, "node_modules", "@modelcontextprotocol", "marker")), "dependencies come from npm ci");
  assert.equal(existsSync(path.join(dest, "node_modules", "old")), false, "the bundle's node_modules is not copied");
  assert.deepEqual(readdirSync(path.join(home, ".pi", "agent")), ["extensions"], "no staging left");
  const [npm, pi] = calls();
  assert.deepEqual(npm.argv, ["ci", "--omit=dev", "--ignore-scripts", "--no-audit", "--no-fund"]);
  assert.match(npm.cwd, /\.openviking-extension\.\d+\.tmp$/u);
  assert.deepEqual(pi.argv, ["remove", dest]);
  assert.deepEqual(await host.validate(ctx, sel), { level: "ok", agentFatal: false, problems: [] });
});

test("a failed npm ci keeps the existing extension and is fatal", POSIX_FAKE_CLIS, async (t) => {
  const { ctx, sel, host, home } = setup(t, { npmExit: 1 });
  ctx.confirm();
  const dest = path.join(home, ".pi", "agent", "extensions", "openviking");
  mkdirSync(dest, { recursive: true });
  writeFileSync(path.join(dest, "index.ts"), "// previous\n");
  assert.deepEqual(await host.install(ctx, sel), { status: "failed", fatal: true });
  assert.equal(readFileSync(path.join(dest, "index.ts"), "utf8"), "// previous\n");
  assert.deepEqual(readdirSync(path.join(home, ".pi", "agent")), ["extensions"]);
});

test("missing pi is not done; missing npm or an old Node is fatal, as in install.sh", POSIX_FAKE_CLIS, async (t) => {
  const noPi = setup(t, { withPi: false });
  noPi.ctx.confirm();
  assert.deepEqual(await noPi.host.install(noPi.ctx, noPi.sel), { status: "skipped" });
  assert.equal(noPi.ctx.records.notDone.length, 1);
  assert.equal(noPi.host.nextSteps(noPi.ctx, noPi.sel), null);

  const noNpm = setup(t, { withNpm: false });
  noNpm.ctx.confirm();
  assert.deepEqual(await noNpm.host.install(noNpm.ctx, noNpm.sel), { status: "failed", fatal: true });

  const oldNode = setup(t, { nodeVersion: "22.18.1" });
  oldNode.ctx.confirm();
  assert.deepEqual(await oldNode.host.install(oldNode.ctx, oldNode.sel), { status: "failed", fatal: true });
  assert.match(oldNode.out.join(""), /22\.19\.0 or newer/u);
});

test("validation warns when pi still lists the extension as a package", async (t) => {
  const { ctx, sel, host } = setup(t, { listOutput: "C:\\Users\\a\\.pi\\agent\\extensions\\openviking\n" });
  ctx.confirm();
  await host.install(ctx, sel);
  const result = await host.validate(ctx, sel);
  assert.equal(result.level, "warn");
  assert.equal(result.agentFatal, false);
});

test("version floor and package listing parsers", () => {
  assert.equal(versionAtLeast("22.19.0", "22.19.0"), true);
  assert.equal(versionAtLeast("v24.1.0", "22.19.0"), true);
  assert.equal(versionAtLeast("22.18.9", "22.19.0"), false);
  assert.equal(listsExtensionPackage("~/.pi/agent/extensions/openviking"), true);
  assert.equal(listsExtensionPackage("C:\\Users\\a\\.pi\\agent\\extensions\\openviking"), true);
  assert.equal(listsExtensionPackage("npm:other"), false);
});

test("win32 paths and next steps", () => {
  const home = "C:\\Users\\Jane O'Doe 张三";
  const platform = createPlatform({
    os: "win32", env: { USERPROFILE: home, PATH: "C:\\npm", PATHEXT: ".EXE;.CMD" },
    probe: memoryProbe({ files: ["C:\\npm\\pi.cmd"], caseInsensitive: true, pathFlavour: path.win32 }),
  });
  const ctx = createContext({ platform, io: { stdout: { write() {} }, stderr: { write() {} } } });
  const sel = { id: "pi", paths: resolveHarnessPaths(platform, SPEC) };
  assert.equal(sel.paths.extension, `${home}\\.pi\\agent\\extensions\\openviking`);
  const step = createPiHost().nextSteps(ctx, sel);
  assert.equal(step.uninstall, `Remove-Item -Recurse -Force "$env:USERPROFILE\\.pi\\agent\\extensions\\openviking"`);
  assert.equal(step.verify, `node "$env:USERPROFILE\\.pi\\agent\\extensions\\openviking\\scripts\\ov-memory-doctor.mjs"`);
});

test("a leftover <dest>.tmp from an interrupted install.sh is removed, since pi would load it", POSIX_FAKE_CLIS, async (t) => {
  const { ctx, sel, host, home } = setup(t);
  const leftover = path.join(home, ".pi", "agent", "extensions", "openviking.tmp");
  mkdirSync(leftover, { recursive: true });
  writeFileSync(path.join(leftover, "index.ts"), "// half copied\n");
  ctx.confirm();
  assert.deepEqual(await host.install(ctx, sel), { status: "done" });
  assert.deepEqual(readdirSync(path.join(home, ".pi", "agent", "extensions")), ["openviking"]);
});

// ---------------------------------------------------------------------------
// win32, exercised on any OS through an injected platform.

const WIN_HOMES = ["C:\\Users\\Jane Doe", "C:\\Users\\张三"];
const WIN_NODE = "C:\\Program Files\\nodejs\\node.exe";
// npm's global bin on Windows: inside the profile, so the user name (space, CJK) is in every shim path.
const npmBin = (home) => `${home}\\AppData\\Roaming\\npm`;

/** A win32 context over an in-memory disk; every spawn is recorded and answered by `answer(argv)`. */
function win32Setup(home, { files = [], nodeVersion = "22.19.0", answer = () => ({}) } = {}) {
  const probe = memoryProbe({ files, caseInsensitive: true, pathFlavour: path.win32 });
  const platform = createPlatform({
    os: "win32",
    env: { USERPROFILE: home, PATH: `C:\\Program Files\\nodejs;${npmBin(home)}`, PATHEXT: ".COM;.EXE;.BAT;.CMD", ComSpec: "C:\\Windows\\system32\\cmd.exe" },
    execPath: WIN_NODE,
    probe,
  });
  const spawned = [];
  const spawnImpl = (command, args, options) => {
    spawned.push({ command, args, cwd: options.cwd, shell: options.shell });
    const { status = 0, stdout = "" } = answer([command, ...args]);
    const child = new EventEmitter();
    child.stdout = new EventEmitter();
    child.stderr = new EventEmitter();
    child.stdin = { on() {}, end() { setImmediate(() => { if (stdout) child.stdout.emit("data", stdout); child.emit("close", status); }); } };
    return child;
  };
  const out = [];
  const io = { stdout: { write: (s) => out.push(s) }, stderr: { write: (s) => out.push(s) }, color: false };
  const fsImpl = { existsSync: (file) => probe.exists(file) };
  const bundle = { mode: "archive", root: null, plannedRoot: null, ensure: async () => { throw new Error("no download in this test"); } };
  const ctx = createContext({ platform, io, fsImpl, spawnImpl, bundle, state: {} });
  const sel = { id: "pi", publicId: "pi", spec: SPEC, bin: null, label: "pi", paths: resolveHarnessPaths(platform, SPEC) };
  return { platform, ctx, sel, host: createPiHost({ syncSharedRuntime: async () => true, nodeVersion }), spawned, out };
}

for (const home of WIN_HOMES) {
  const dest = `${home}\\.pi\\agent\\extensions\\openviking`;

  test(`win32 (${home}): the extension goes under %USERPROFILE%\\.pi, and next steps are PowerShell commands`, () => {
    const { ctx, sel, host } = win32Setup(home, { files: [`${npmBin(home)}\\pi.cmd`] });
    assert.equal(sel.paths.extension, dest);
    host.plan(ctx, sel);
    assert.deepEqual(ctx.records.plan.map((entry) => entry.paths), [[dest]]);
    const step = host.nextSteps(ctx, sel);
    assert.equal(step.verify, `node "$env:USERPROFILE\\.pi\\agent\\extensions\\openviking\\scripts\\ov-memory-doctor.mjs"`);
    assert.equal(step.uninstall, `Remove-Item -Recurse -Force "$env:USERPROFILE\\.pi\\agent\\extensions\\openviking"`);
    assert.equal(step.next, "restart pi");
  });

  test(`win32 (${home}): validation runs pi.cmd through cmd.exe, node checks with the installer's node.exe, and hints a quoted pi remove`, async () => {
    const { ctx, sel, host, spawned } = win32Setup(home, {
      files: [
        `${npmBin(home)}\\pi.cmd`,
        `${dest}\\index.ts`,
        `${dest}\\shared\\recall-core.mjs`,
        `${dest}\\shared\\mcp-proxy-config.mjs`,
      ],
      // pi stores the path it was given; on Windows that has backslashes.
      answer: (argv) => (/\blist\b/u.test(argv.join(" ")) ? { stdout: `User packages:\n  ${dest}\n` } : {}),
    });
    const result = await host.validate(ctx, sel);
    assert.equal(result.level, "warn");
    assert.equal(result.agentFatal, false);
    assert.deepEqual(result.problems, [
      `pi: openviking-memory still registered as a package (duplicate load); run pi remove "${dest}"`,
    ]);
    const [list, ...node] = spawned;
    assert.equal(list.command, "C:\\Windows\\system32\\cmd.exe", "a .cmd shim runs through cmd.exe, never a .ps1");
    assert.ok(list.args.join(" ").includes("pi.cmd"), list.args.join(" "));
    assert.match(list.args.join(" "), /pi\.cmd.*list/u);
    assert.equal(list.shell, false);
    assert.deepEqual(node.map((call) => call.command), [WIN_NODE, WIN_NODE, WIN_NODE]);
    assert.deepEqual(node.map((call) => call.args[0]), ["--check", "--check", "--input-type=module"]);
    assert.equal(node[2].cwd, dest, "the import check resolves the extension's own node_modules");
  });

  test(`win32 (${home}): pi.exe (the standalone build) is found and run directly`, async () => {
    const { ctx, sel, host, spawned } = win32Setup(home, { files: [`${npmBin(home)}\\pi.exe`, `${dest}\\index.ts`] });
    await host.validate(ctx, sel);
    assert.equal(spawned[0].command, `${npmBin(home)}\\pi.exe`);
    assert.deepEqual(spawned[0].args, ["list"]);
  });
}

test("win32: only pi.ps1 on PATH counts as no pi (execution policy can block it); install records it under Not done", async () => {
  const { ctx, sel, host, spawned } = win32Setup("C:\\Users\\Jane Doe", { files: [`${npmBin("C:\\Users\\Jane Doe")}\\pi.ps1`, "C:\\Program Files\\nodejs\\npm.cmd"] });
  host.plan(ctx, sel);
  assert.deepEqual(ctx.records.plan, []);
  assert.deepEqual(await host.install(ctx, sel), { status: "skipped" });
  assert.deepEqual(ctx.records.notDone, ["pi CLI not found; skipping pi extension install."]);
  assert.equal(host.nextSteps(ctx, sel), null);
  assert.deepEqual(spawned, []);
});

test("win32: a Node 22 older than pi's floor stops with how to update Node, in en and zh", async () => {
  const files = [`${npmBin("C:\\Users\\张三")}\\pi.cmd`, "C:\\Program Files\\nodejs\\npm.cmd"];
  const en = win32Setup("C:\\Users\\张三", { files, nodeVersion: "22.12.0" });
  assert.deepEqual(await en.host.install(en.ctx, en.sel), { status: "failed", fatal: true });
  assert.match(en.out.join(""), /pi: Node\.js 22\.19\.0 or newer is required/u);
  assert.match(en.out.join(""), /winget upgrade OpenJS\.NodeJS\.LTS/u);
  assert.deepEqual(en.spawned, [], "nothing runs before the floor check");

  const zh = win32Setup("C:\\Users\\张三", { files, nodeVersion: "22.12.0" });
  const zhCtx = createContext({ platform: zh.platform, lang: "zh", io: { stdout: { write: (s) => zh.out.push(s) }, stderr: { write: (s) => zh.out.push(s) }, color: false } });
  await zh.host.install(zhCtx, zh.sel);
  assert.match(zh.out.join(""), /需要 Node\.js 22\.19\.0 或更新版本/u);
  assert.match(zh.out.join(""), /请更新 Node\.js/u);
});

test("win32: no npm next to Node is fatal, as install.sh's npm check", async () => {
  const { ctx, sel, host } = win32Setup("C:\\Users\\Jane Doe", { files: [`${npmBin("C:\\Users\\Jane Doe")}\\pi.cmd`] });
  assert.deepEqual(await host.install(ctx, sel), { status: "failed", fatal: true });
});

test("the pi remove hint: ~ on POSIX (install.sh:3806), a quoted full path on Windows", () => {
  const posix = createPlatform({ os: "linux", env: { HOME: "/home/jane" } });
  assert.equal(piRemoveHint(posix, "/home/jane/.pi/agent/extensions/openviking"), "pi remove ~/.pi/agent/extensions/openviking");
  const win = createPlatform({ os: "win32", env: { USERPROFILE: "C:\\Users\\Jane Doe" } });
  assert.equal(piRemoveHint(win, "C:\\Users\\Jane Doe\\.pi\\agent\\extensions\\openviking"), 'pi remove "C:\\Users\\Jane Doe\\.pi\\agent\\extensions\\openviking"');
});
