import assert from "node:assert/strict";
import { chmodSync, existsSync, mkdirSync, mkdtempSync, readFileSync, readdirSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import test from "node:test";

import { BusyDirectoryError, WriteBeforeConfirmError, createContext, localStamp } from "./context.mjs";
import { createPlatform } from "./platform.mjs";

function setup(t, extraEnv = {}) {
  const home = mkdtempSync(join(tmpdir(), "ov-context-"));
  t.after(() => rmSync(home, { recursive: true, force: true }));
  const out = [];
  const io = { stdout: { write: (s) => out.push(s) }, stderr: { write: (s) => out.push(s) }, color: false };
  const platform = createPlatform({ env: { ...process.env, HOME: home, USERPROFILE: home, OPENVIKING_HOME: "", ...extraEnv } });
  const ctx = createContext({ platform, lang: "zh", io, now: () => new Date(2026, 11, 4, 9, 8, 7) });
  return { home, ctx, out };
}

test("nothing is written before confirm; reads and read-only CLIs are allowed", async (t) => {
  const { home, ctx } = setup(t);
  const file = join(home, ".cursor", "hooks.json");
  assert.deepEqual(ctx.readJson(file), {});
  assert.throws(() => ctx.writeJson(file, {}), WriteBeforeConfirmError);
  assert.throws(() => ctx.mkdir(join(home, "x")), WriteBeforeConfirmError);
  assert.throws(() => ctx.remove(join(home, "x")), WriteBeforeConfirmError);
  assert.throws(() => ctx.runCli("node", ["-e", "0"]), WriteBeforeConfirmError);
  const probe = await ctx.runCli(process.execPath, ["-e", "process.stdout.write(process.argv.slice(1).join('|'))", "a b", ""], { readOnly: true });
  assert.equal(probe.status, 0);
  assert.equal(probe.stdout, "a b|");
  assert.deepEqual(readdirSync(home), []);
});

test("after confirm: atomic JSON writes, backups by style, malformed JSON refused", (t) => {
  const { home, ctx } = setup(t);
  ctx.confirm();
  const file = join(home, ".cursor", "hooks.json");
  assert.equal(ctx.writeJson(file, { a: "值" }), true);
  assert.equal(ctx.writeJson(file, { a: "值" }), false, "unchanged content is not rewritten");
  ctx.writeJson(file, { a: 2 }, { backup: "stamp" });
  assert.ok(existsSync(`${file}.bak.20261204-090807`));
  ctx.editJson(file, (value) => { value.b = true; }, { backup: "plain" });
  assert.deepEqual(JSON.parse(readFileSync(file, "utf8")), { a: 2, b: true });
  assert.deepEqual(JSON.parse(readFileSync(`${file}.bak`, "utf8")), { a: 2 });
  writeFileSync(file, "{ not json");
  assert.throws(() => ctx.editJson(file, () => ({})), /Cannot safely update/);
  assert.equal(readFileSync(file, "utf8"), "{ not json");
});

test("JSONC and BOM-prefixed files read cleanly", (t) => {
  const { home, ctx } = setup(t);
  const file = join(home, "opencode.jsonc");
  writeFileSync(file, "﻿{\n  // comment\n  \"plugin\": [\"x\"]\n}\n");
  assert.deepEqual(ctx.readJsonc(file).value, { plugin: ["x"] });
  assert.equal(ctx.readText(file).charCodeAt(0), "{".charCodeAt(0));
  assert.deepEqual(ctx.readJsonc(join(home, "absent.jsonc")), { text: null, value: {} });
});

test("plan, not-done and next-step records; messages in the chosen language", (t) => {
  const { ctx, out } = setup(t);
  ctx.plan({ harness: "cursor", label: "Cursor", paths: ["/x"] });
  ctx.notDone(ctx.t("Skipped", "已跳过"));
  ctx.nextStep({ harness: "cursor", title: "Cursor", next: "restart" });
  assert.deepEqual(ctx.records.plan, [{ harness: "cursor", label: "Cursor", paths: ["/x"], commands: [] }]);
  assert.deepEqual(ctx.records.notDone, ["已跳过"]);
  assert.equal(ctx.records.nextSteps[0].verify, null);
  assert.ok(out.join("").includes("!!  已跳过"));
});

test("runCli logs argv, passes env and stdin, and reports a missing CLI", async (t) => {
  const { home, ctx } = setup(t);
  ctx.confirm();
  const bin = join(home, "bin");
  mkdirSync(bin);
  const body = 'let s="";process.stdin.on("data",d=>s+=d).on("end",()=>{process.stdout.write(JSON.stringify({argv:process.argv.slice(2),key:process.env.K,s}))});\n';
  // Windows starts no #! script: there the CLI is a .cmd wrapper, as npm makes them.
  const script = join(bin, process.platform === "win32" ? "fakecli.cmd" : "fakecli");
  if (process.platform === "win32") {
    writeFileSync(join(bin, "fakecli.cjs"), body);
    writeFileSync(script, `@"${process.execPath}" "%~dp0fakecli.cjs" %*\r\n`);
  } else {
    writeFileSync(script, `#!${process.execPath}\n${body}`);
    chmodSync(script, 0o755);
  }
  const result = await ctx.runCli(script, ["plugin", "add", "x y"], { env: { K: "secret" }, input: "in" });
  assert.deepEqual(JSON.parse(result.stdout), { argv: ["plugin", "add", "x y"], key: "secret", s: "in" });
  assert.deepEqual(ctx.records.calls.at(-1).argv, [script, "plugin", "add", "x y"]);
  const missing = await ctx.runCli("openviking-no-such-cli", []);
  assert.equal(missing.error?.code, "ENOENT");
  assert.equal(ctx.hasCli("openviking-no-such-cli"), false);
});

test("swapDir on win32: a held dest is a BusyDirectoryError and is never deleted; a staged tree that cannot move in brings the old one back", () => {
  const calls = [];
  let failOn = "C:\\dest";
  const fsImpl = {
    rmSync: (target) => calls.push(["rm", target]),
    mkdirSync: () => {},
    renameSync: (from, to) => {
      calls.push(["rename", from, to]);
      if (from === failOn) throw Object.assign(new Error(`EBUSY: resource busy or locked, rename '${from}'`), { code: "EBUSY" });
    },
  };
  const ctx = createContext({ platform: createPlatform({ os: "win32", env: { USERPROFILE: "C:\\Users\\U" } }), fsImpl, io: { stdout: { write() {} }, stderr: { write() {} } } });
  ctx.confirm();
  assert.throws(() => ctx.swapDir("C:\\staged", "C:\\dest", { aside: "C:\\aside" }), (error) => error instanceof BusyDirectoryError && error.dir === "C:\\dest");
  assert.deepEqual(calls.filter(([op]) => op === "rm"), [["rm", "C:\\aside"]]);
  failOn = "C:\\staged";
  assert.throws(() => ctx.swapDir("C:\\staged", "C:\\dest", { aside: "C:\\aside" }), BusyDirectoryError);
  assert.deepEqual(calls.at(-1), ["rename", "C:\\aside", "C:\\dest"]);
});

test("localStamp matches date +%Y%m%d-%H%M%S", () => {
  assert.equal(localStamp(new Date(2026, 0, 2, 3, 4, 5)), "20260102-030405");
});

test("questions: defaults without a UI; ctx.menu and ctx.ask go to the UI", async (t) => {
  const { ctx } = setup(t);
  assert.equal(ctx.interactive, false);
  assert.equal(await ctx.menu("Q", ["a", "b"], { defaultIndex: 1 }), 1);
  assert.equal(await ctx.ask("Name: "), "");
  const asked = [];
  const ui = {
    interactive: true,
    raw: false,
    menu: async (title, def, choices, opts) => { asked.push(["menu", title, def, choices, opts]); return 0; },
    ask: async (question, opts) => { asked.push(["ask", question, opts]); return "x"; },
  };
  const platform = createPlatform({ env: { ...process.env, HOME: ctx.paths.home, USERPROFILE: ctx.paths.home } });
  const withUi = createContext({ platform, ui, io: { stdout: { write() {} }, stderr: { write() {} } } });
  assert.equal(withUi.interactive, true);
  assert.equal(await withUi.menu("Pick", ["a", "b"], { defaultIndex: 1, quit: 1 }), 0);
  assert.equal(await withUi.ask("Key: ", { hidden: true }), "x");
  assert.deepEqual(asked, [["menu", "Pick", 1, ["a", "b"], { quit: 1 }], ["ask", "Key: ", { hidden: true }]]);
});

test("runCli timeout on win32 ends the whole tree with taskkill and settles on exit", async () => {
  const { EventEmitter } = await import("node:events");
  const { PassThrough } = await import("node:stream");
  const { win32 } = await import("node:path");
  const { memoryProbe } = await import("../testing/memory-probe.mjs");
  const killed = [];
  const platform = createPlatform({
    os: "win32",
    env: { USERPROFILE: "C:\\Users\\j", SystemRoot: "C:\\Windows", PATH: "" },
    probe: memoryProbe({ files: ["C:\\tools\\npm.exe"], caseInsensitive: true, pathFlavour: win32 }),
    spawnSync: (cmd, args) => { killed.push([cmd, ...args]); return { status: 0 }; },
  });
  let child;
  const spawnImpl = () => {
    child = new EventEmitter();
    child.pid = 4321;
    child.stdout = new PassThrough();
    child.stderr = new PassThrough();
    child.stdin = new PassThrough();
    child.kill = () => { throw new Error("kill() must not run before taskkill"); };
    return child;
  };
  const ctx = createContext({ platform, spawnImpl, io: { stdout: { write() {} }, stderr: { write() {} } } });
  ctx.confirm();
  const pending = ctx.runCli("C:\\tools\\npm.exe", ["install"], { timeoutMs: 20 });
  await new Promise((resolve) => setTimeout(resolve, 60));
  assert.deepEqual(killed, [["C:\\Windows\\System32\\taskkill.exe", "/PID", "4321", "/T", "/F"]]);
  // The root ends; a grandchild still holds the pipes, so 'close' never comes.
  child.emit("exit", 1);
  const result = await pending;
  assert.equal(result.status, 1);
});
