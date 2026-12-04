import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import path from "node:path";
import test from "node:test";

import { createContext } from "../context.mjs";
import { knownLocationsFor } from "../install.mjs";
import { createPlatform, memoryProbe } from "../platform.mjs";
import { marketplaceRegistrations, renderMarketplaceHooks } from "../steps/marketplace-host.mjs";
import qoder, { qoderClis, qoderExecAllowed } from "./qoder.mjs";
import { EXAMPLES, WIN_HOME, fakeSpawn, linuxCtx, readCliLog, selection, win32Ctx } from "./support.test.mjs";

// Skipped on Windows: the fake CLIs here are #! scripts on a ":"-separated PATH,
// which Windows cannot start. Linux runs these; the win32 tests in this file
// drive the same step down its Windows branch.
const POSIX_FAKE_CLIS = { skip: process.platform === "win32" && "fake CLIs are #! scripts Windows cannot start" };

test("every Qoder build on PATH is served; qodercli is named when none is (install.sh:582-587)", POSIX_FAKE_CLIS, (t) => {
  const none = linuxCtx(t);
  assert.deepEqual(qoderClis(none.ctx), ["qodercli"]);
  const both = linuxCtx(t, { clis: { qodercli: [], qoderclicn: [] }, env: { QODER_CONFIG_DIR: "", QODERCN_CONFIG_DIR: "" } });
  assert.deepEqual(qoderClis(both.ctx), ["qodercli", "qoderclicn"]);
  qoder.plan(both.ctx, selection(both.ctx.platform, "qoder"));
  assert.deepEqual(both.ctx.records.plan.map((entry) => [entry.label, entry.paths[0]]), [
    ["Qoder CLI (qodercli)", `${both.home}/.qoder/plugins`],
    ["Qoder CLI (qoderclicn)", `${both.home}/.qoder-cn/plugins`],
  ]);
  assert.match(qoder.nextSteps(both.ctx, selection(both.ctx.platform, "qoder")).next, /^start a new qodercli or qoderclicn session$/u);
});

test("exec-form gate: a readable version below 1.1.88 keeps the shell form", () => {
  assert.equal(qoderExecAllowed(["1.1.105"]), true);
  assert.equal(qoderExecAllowed(["qodercli 1.1.88"]), true);
  assert.equal(qoderExecAllowed(["1.1.105", "1.0.9"]), false);
  assert.equal(qoderExecAllowed(["unknown"]), true);
  assert.equal(qoderExecAllowed([]), true);
});

test("POSIX asks no version (install.sh does not); win32 reads it once before the plan", async (t) => {
  const { ctx, home } = linuxCtx(t, { clis: { qodercli: [{ prefix: ["--version"], stdout: "1.0.0" }] }, confirmed: false });
  await qoder.prepare(ctx, selection(ctx.platform, "qoder"));
  assert.deepEqual(readCliLog(home), []);
  assert.equal(ctx.state.qoderExecHooks, undefined);

  const exe = `${WIN_HOME}\\.qoder\\bin\\qodercli\\qodercli.exe`;
  const { ctx: winCtx, calls, out } = win32Ctx({ files: [exe], respond: () => ({ stdout: "1.0.0\n" }) });
  await qoder.prepare(winCtx, selection(winCtx.platform, "qoder"));
  await qoder.prepare(winCtx, selection(winCtx.platform, "qoder"));
  assert.equal(calls.length, 1);
  assert.equal(calls[0].command, exe, "the native installer's qodercli.exe");
  assert.equal(winCtx.state.qoderExecHooks, false);
  assert.match(out.join(""), /older than 1\.1\.88 runs plugin hooks through Git Bash/u);
});

// ---------------------------------------------------------------------------
// win32, on Linux: a win32 platform over memoryProbe with spawn faked, and the
// engine's own known-locations lookup (install.mjs), not the test helper's.

const JANE = "C:\\Users\\Jane Doe";
const CJK = "C:\\Users\\张三";

function winQoder({ home = JANE, files = [], dirs = [], env = {}, respond, lang = "en", state = {} } = {}) {
  const probe = memoryProbe({ files, dirs, caseInsensitive: true, pathFlavour: path.win32 });
  const platform = createPlatform({
    os: "win32",
    env: {
      USERPROFILE: home, APPDATA: `${home}\\AppData\\Roaming`, LOCALAPPDATA: `${home}\\AppData\\Local`,
      PATH: `C:\\Program Files\\nodejs;${home}\\AppData\\Roaming\\npm;C:\\Windows\\System32`, PATHEXT: ".COM;.EXE;.BAT;.CMD",
      ComSpec: "C:\\Windows\\System32\\cmd.exe", SystemRoot: "C:\\Windows", ...env,
    },
    execPath: "C:\\Program Files\\nodejs\\node.exe",
    probe,
  });
  const out = [];
  const io = { stdout: { write: (s) => out.push(s) }, stderr: { write: (s) => out.push(s) }, color: false };
  const fake = fakeSpawn(respond);
  const bundleRoot = path.win32.join(platform.ovHome, "memory-plugin-marketplace");
  const ctx = createContext({
    platform, lang, io, spawnImpl: fake.spawn, knownLocations: knownLocationsFor(platform),
    bundle: { mode: "archive", root: null, plannedRoot: bundleRoot, ensure: async () => bundleRoot },
    state: { sourceMode: "archive", ...state },
  });
  return { ctx, platform, out, calls: fake.calls, sel: selection(platform, "qoder") };
}

const nativeExe = (home) => `${home}\\.qoder\\bin\\qodercli\\qodercli.exe`;
const npmShim = (home, name) => `${home}\\AppData\\Roaming\\npm\\${name}.cmd`;

for (const home of [JANE, CJK]) {
  test(`win32 (${home}): the native qodercli.exe serves qodercli only, never qoderclicn`, () => {
    const { ctx, sel } = winQoder({ home, files: [nativeExe(home)] });
    assert.deepEqual(qoderClis(ctx), ["qodercli"]);
    qoder.plan(ctx, sel);
    assert.deepEqual(ctx.records.plan.map((entry) => [entry.label, entry.paths]), [
      ["Qoder CLI (qodercli)", [`${home}\\.qoder\\plugins`, `${home}\\.openviking\\agent-integrations\\qoder`]],
    ]);
    assert.equal(qoder.nextSteps(ctx, sel).next, "start a new qodercli session");
  });

  test(`win32 (${home}): npm shims for both builds are both served, each with its own config root`, () => {
    const { ctx, sel } = winQoder({ home, files: [npmShim(home, "qodercli"), npmShim(home, "qoderclicn")] });
    assert.deepEqual(qoderClis(ctx), ["qodercli", "qoderclicn"]);
    qoder.plan(ctx, sel);
    assert.deepEqual(ctx.records.plan.map((entry) => entry.paths[0]), [`${home}\\.qoder\\plugins`, `${home}\\.qoder-cn\\plugins`]);
  });

  test(`win32 (${home}): next steps name the doctor with a quoted full path and the engine copy for uninstall`, () => {
    const { ctx, sel } = winQoder({ home, files: [nativeExe(home)] });
    const steps = qoder.nextSteps(ctx, sel);
    const runtime = `${home}\\.openviking\\agent-integrations\\qoder\\marketplace\\openviking-memory\\agent-integrations\\qoder`;
    assert.equal(steps.verify, `node "$env:USERPROFILE\\.openviking\\agent-integrations\\qoder\\marketplace\\openviking-memory\\agent-integrations\\qoder\\scripts\\ov-memory-doctor.mjs"`);
    assert.equal(steps.uninstall,
      `node "$env:USERPROFILE\\.openviking\\installer\\memory-plugin-shared\\installer\\install.mjs" --uninstall --yes --harness qoder`);
  });
}

test("win32: the CN build alone on PATH is served even when the native qodercli.exe is also there", () => {
  const { ctx } = winQoder({ files: [nativeExe(JANE), npmShim(JANE, "qoderclicn")] });
  assert.deepEqual(qoderClis(ctx), ["qodercli", "qoderclicn"]);
});

test("win32: QODER_CONFIG_DIR and QODERCN_CONFIG_DIR move each build's config root (install.sh:589-595)", () => {
  const { ctx, sel } = winQoder({
    files: [npmShim(JANE, "qodercli"), npmShim(JANE, "qoderclicn")],
    env: { QODER_CONFIG_DIR: "D:\\qoder cfg", QODERCN_CONFIG_DIR: "D:\\千问\\qoder-cn" },
  });
  qoder.plan(ctx, sel);
  assert.deepEqual(ctx.records.plan.map((entry) => entry.paths[0]), ["D:\\qoder cfg\\plugins", "D:\\千问\\qoder-cn\\plugins"]);
});

test("win32: the exec-form gate reads each build's version once, floor 1.1.88", async () => {
  const cases = [
    { stdout: "1.1.105\n", exec: true },
    { stdout: "qodercli version 1.1.88\n", exec: true },
    { stdout: "1.1.87\n", exec: false },
    { stdout: "", status: 1, exec: true },
  ];
  for (const { stdout, status = 0, exec } of cases) {
    const { ctx, sel, calls, out } = winQoder({ files: [nativeExe(JANE)], respond: () => ({ stdout, status }) });
    await qoder.prepare(ctx, sel);
    assert.equal(ctx.state.qoderExecHooks, exec, JSON.stringify(stdout));
    assert.deepEqual(calls.map((call) => [call.command, call.args]), [[nativeExe(JANE), ["--version"]]]);
    assert.equal(/Git Bash/u.test(out.join("")), !exec, "only an old build is warned about");
  }
});

test("win32: an old build is warned about in zh too, and one old build of two keeps the shell form", async () => {
  const { ctx, sel, out } = winQoder({
    lang: "zh",
    files: [npmShim(CJK, "qodercli"), npmShim(CJK, "qoderclicn")],
    home: CJK,
    respond: ({ args }) => ({ stdout: args.some((a) => /qoderclicn/u.test(a)) ? "1.0.3\n" : "1.1.105\n" }),
  });
  await qoder.prepare(ctx, sel);
  assert.equal(ctx.state.qoderExecHooks, false);
  assert.match(out.join(""), /早于 1\.1\.88 的 Qoder CLI 在 Windows 上通过 Git Bash 运行插件 hook/u);
});

test("win32: the staged hooks use the exec form with Qoder's own placeholder, so no home path is in them", () => {
  const template = readFileSync(path.join(EXAMPLES, "agent-hook-plugin", "hosts", "qoder", "hooks.json"), "utf8");
  for (const home of [JANE, CJK]) {
    const { platform } = winQoder({ home });
    const pluginRoot = path.win32.join(platform.ovHome, "agent-integrations", "qoder", "marketplace", "openviking-memory");
    const text = renderMarketplaceHooks(template, { host: "qoder", platform, pluginRoot, qoderExec: true });
    assert.ok(!text.includes(home) && !text.includes("Jane") && !text.includes("张三"));
    const regs = marketplaceRegistrations({ host: "qoder", platform, hooksText: text });
    assert.ok(regs.length >= 7);
    for (const reg of regs) {
      assert.equal(reg.form, "exec");
      assert.equal(reg.command, "node");
      assert.match(reg.args[0], /^\$\{QODER_PLUGIN_ROOT\}\/agent-integrations\/qoder\/scripts\/[\w-]+\.mjs$/u);
      assert.equal(reg.args.at(-1), "qoder");
    }
    const guard = regs.find((reg) => reg.matcher?.includes("Bash"));
    assert.ok(guard.matcher.split("|").includes("PowerShell"), "the URI guard covers Qoder's PowerShell tool");

    // Below the floor: the template's shell strings, which Qoder runs through Git Bash.
    const shell = marketplaceRegistrations({
      host: "qoder", platform, hooksText: renderMarketplaceHooks(template, { host: "qoder", platform, pluginRoot, qoderExec: false }),
    });
    const fromTemplate = marketplaceRegistrations({ host: "qoder", platform, hooksText: template });
    assert.deepEqual(shell.map((reg) => reg.command), fromTemplate.map((reg) => reg.command));
    assert.ok(shell.every((reg) => reg.form === "sh"));
  }
});

test("win32: uninstall with no Qoder CLI left names PowerShell commands for the files it keeps", async () => {
  const integration = `${JANE}\\.openviking\\agent-integrations\\qoder`;
  const { ctx, sel, out, calls } = winQoder({ dirs: [integration] });
  ctx.confirm();
  await qoder.uninstall(ctx, sel);
  assert.deepEqual(calls, []);
  assert.ok(out.join("").includes(
    `Remove-Item -Recurse -Force "${JANE}\\.qoder\\plugins\\cache\\openviking", "${integration}"`,
  ), out.join(""));
});
