import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import path from "node:path";
import test from "node:test";

import { harness } from "../catalog.mjs";
import { createContext } from "../context.mjs";
import { detectHarness } from "../detect.mjs";
import { knownLocationsFor } from "../install.mjs";
import { createPlatform, memoryProbe } from "../platform.mjs";
import { marketplacePaths, renderMarketplaceHooks } from "../steps/marketplace-host.mjs";
import codebuddy, { configDir, pluginRootIsSafe } from "./codebuddy.mjs";
import { EXAMPLES, WIN_HOME, fakeSpawn, linuxCtx, selection, win32Ctx } from "./support.test.mjs";

const JANE = "C:\\Users\\Jane Doe";
const CJK = "C:\\Users\\张三";
const NODE_EXE = "C:\\Program Files\\nodejs\\node.exe";
const TEMPLATE_DIR = path.join(EXAMPLES, "agent-hook-plugin", "hosts", "codebuddy");
const npmShim = (home) => `${home}\\AppData\\Roaming\\npm\\codebuddy.cmd`;

/** A win32 context for one home over memoryProbe, spawn faked; `extra` overrides ctx members. */
function winCodebuddy({ home = JANE, files = [], dirs = [], env = {}, respond, lang = "en", extra = {} } = {}) {
  const probe = memoryProbe({ files, dirs, caseInsensitive: true, pathFlavour: path.win32 });
  const platform = createPlatform({
    os: "win32",
    env: {
      USERPROFILE: home, APPDATA: `${home}\\AppData\\Roaming`, LOCALAPPDATA: `${home}\\AppData\\Local`,
      PATH: `C:\\Program Files\\nodejs;${home}\\AppData\\Roaming\\npm;C:\\Windows\\System32`, PATHEXT: ".COM;.EXE;.BAT;.CMD",
      ComSpec: "C:\\Windows\\System32\\cmd.exe", SystemRoot: "C:\\Windows", ...env,
    },
    execPath: NODE_EXE,
    probe,
  });
  const out = [];
  const io = { stdout: { write: (s) => out.push(s) }, stderr: { write: (s) => out.push(s) }, color: false };
  const fake = fakeSpawn(respond);
  const bundleRoot = path.win32.join(platform.ovHome, "memory-plugin-marketplace");
  const ctx = createContext({
    platform, lang, io, spawnImpl: fake.spawn, knownLocations: knownLocationsFor(platform),
    bundle: { mode: "archive", root: null, plannedRoot: bundleRoot, ensure: async () => bundleRoot },
    state: { sourceMode: "archive" },
  });
  Object.assign(ctx, extra);
  return { ctx, platform, out, calls: fake.calls, sel: selection(platform, "codebuddy") };
}

test("plan names CodeBuddy's plugins dir and our integration dir (install.sh:4089-4091)", (t) => {
  const { ctx, home } = linuxCtx(t, { confirmed: false });
  codebuddy.plan(ctx, selection(ctx.platform, "codebuddy"));
  assert.deepEqual(ctx.records.plan, [{
    harness: "codebuddy", label: "CodeBuddy Code", commands: [],
    paths: [`${home}/.codebuddy/plugins`, `${home}/.openviking/agent-integrations/codebuddy`],
  }]);
});

test("POSIX ignores CODEBUDDY_CONFIG_DIR, as install.sh does (install.sh:3006)", (t) => {
  const { ctx, home } = linuxCtx(t, { confirmed: false, env: { CODEBUDDY_CONFIG_DIR: "/opt/cb" } });
  assert.equal(configDir(ctx.platform, selection(ctx.platform, "codebuddy")), `${home}/.codebuddy`);
});

test("next steps: doctor and uninstall in the form each OS's shell takes", (t) => {
  const { ctx } = linuxCtx(t);
  const posix = codebuddy.nextSteps(ctx, selection(ctx.platform, "codebuddy"));
  assert.equal(posix.verify, "node ~/.openviking/agent-integrations/codebuddy/marketplace/openviking-memory/agent-integrations/codebuddy/scripts/ov-memory-doctor.mjs");
  assert.equal(posix.uninstall, "curl -fsSL https://openviking.ai/install | bash -s -- --uninstall --yes --harness codebuddy");
  const { ctx: winCtx } = win32Ctx();
  const win = codebuddy.nextSteps(winCtx, selection(winCtx.platform, "codebuddy"));
  assert.equal(win.verify, `node "$env:USERPROFILE\\.openviking\\agent-integrations\\codebuddy\\marketplace\\openviking-memory\\agent-integrations\\codebuddy\\scripts\\ov-memory-doctor.mjs"`);
  assert.match(win.uninstall, /^node "\$env:USERPROFILE\\.openviking\\installer\\memory-plugin-shared\\installer\\install\.mjs" --uninstall --yes --harness codebuddy$/u);
});

for (const home of [JANE, CJK]) {
  const integration = `${home}\\.openviking\\agent-integrations\\codebuddy`;
  const pluginRoot = `${integration}\\marketplace\\openviking-memory`;
  const forward = pluginRoot.replaceAll("\\", "/");

  test(`win32 (${home}): detected from codebuddy.cmd on PATH or from ~/.codebuddy alone (install.sh:637)`, () => {
    const spec = harness("codebuddy");
    const shim = winCodebuddy({ home, files: [npmShim(home)] });
    assert.deepEqual(detectHarness(shim.platform, spec), { detected: true, via: npmShim(home) });
    assert.equal(shim.ctx.hasCli("codebuddy"), true);
    const dir = winCodebuddy({ home, dirs: [`${home}\\.codebuddy`] });
    assert.deepEqual(detectHarness(dir.platform, spec), { detected: true, via: `${home}\\.codebuddy` });
    assert.equal(dir.ctx.hasCli("codebuddy"), false);
    // A PowerShell-only shim is not something we can start without a shell.
    const ps1 = winCodebuddy({ home, files: [`${home}\\AppData\\Roaming\\npm\\codebuddy.ps1`] });
    assert.deepEqual(detectHarness(ps1.platform, spec), { detected: false, via: null });
  });

  test(`win32 (${home}): plan names native paths, with no skip note`, () => {
    const { ctx, sel } = winCodebuddy({ home });
    codebuddy.plan(ctx, sel);
    assert.deepEqual(ctx.records.plan, [{ harness: "codebuddy", label: "CodeBuddy Code", commands: [], paths: [`${home}\\.codebuddy\\plugins`, integration] }]);
  });

  test(`win32 (${home}): staged hooks run node on the absolute forward-slash path, double-quoted; MCP keeps CodeBuddy's variable`, () => {
    const { ctx, platform } = winCodebuddy({ home });
    assert.equal(marketplacePaths(platform, "codebuddy").pluginRoot, pluginRoot);
    assert.equal(pluginRootIsSafe(platform, pluginRoot), true);
    const hooksText = renderMarketplaceHooks(readFileSync(path.join(TEMPLATE_DIR, "hooks.json"), "utf8"), { host: "codebuddy", platform, pluginRoot });
    const mcpText = readFileSync(path.join(TEMPLATE_DIR, ".mcp.json"), "utf8");
    const files = { [`${pluginRoot}\\hooks\\hooks.json`]: hooksText, [`${pluginRoot}\\.mcp.json`]: mcpText };
    ctx.readText = (file) => files[file] ?? null;
    const regs = codebuddy.registrations(ctx);
    const hooks = regs.filter((reg) => reg.role === "hook");
    assert.equal(hooks.length, 6);
    assert.deepEqual(hooks.find((reg) => reg.event === "SessionStart"), {
      host: "codebuddy", client: "codebuddy", role: "hook", event: "SessionStart", form: "powershell",
      command: `node "${forward}/agent-integrations/codebuddy/scripts/hook.mjs" session-start codebuddy`, timeoutMs: 120000,
      rootVar: "CODEBUDDY_PLUGIN_ROOT",
    });
    assert.equal(hooks.find((reg) => reg.event === "PreToolUse").command, `node "${forward}/agent-integrations/codebuddy/scripts/uri-guard.mjs" codebuddy`);
    assert.ok(hooks.every((reg) => !reg.command.includes("${") && !reg.command.includes("\\")), "no variable, no backslash");
    assert.deepEqual(regs.find((reg) => reg.role === "mcp"), {
      host: "codebuddy", client: "codebuddy", role: "mcp", event: "", form: "exec", command: "node",
      args: ["${CODEBUDDY_PLUGIN_ROOT}/agent-integrations/codebuddy/servers/mcp-proxy.mjs"], env: { OPENVIKING_HOOK_SOURCE: "codebuddy" },
      rootVar: "CODEBUDDY_PLUGIN_ROOT",
    });
  });

  test(`win32 (${home}): uninstall through the npm shim, then the cache and our files go`, async () => {
    const removed = [];
    const { ctx, sel, calls, out } = winCodebuddy({ home, files: [npmShim(home)], extra: { remove: (file) => removed.push(file) } });
    ctx.confirm();
    assert.deepEqual(await codebuddy.uninstall(ctx, sel), { status: "done" });
    assert.deepEqual(ctx.records.calls.map((call) => call.argv), [
      ["codebuddy", "plugin", "uninstall", "openviking-memory@openviking"],
      ["codebuddy", "plugin", "marketplace", "remove", "openviking"],
    ]);
    assert.ok(calls.every((call) => !/\.ps1$/iu.test(call.command)), "never a .ps1 shim");
    assert.deepEqual(removed, [`${home}\\.codebuddy\\plugins\\cache\\openviking`, integration]);
    assert.match(out.join(""), /Removed the CodeBuddy Code plugin and its local marketplace\./u);
  });

  test(`win32 (${home}): uninstall with no CLI left names PowerShell commands for the files it keeps`, async () => {
    const { ctx, sel, calls, out } = winCodebuddy({ home, dirs: [integration], lang: "zh" });
    ctx.confirm();
    await codebuddy.uninstall(ctx, sel);
    assert.deepEqual(calls, []);
    const text = out.join("");
    assert.match(text, /未能通过 codebuddy 卸载 CodeBuddy Code 插件/u);
    assert.ok(text.includes(`Remove-Item -Recurse -Force "${home}\\.codebuddy\\plugins\\cache\\openviking", "${integration}"`), text);
  });

  test(`win32 (${home}): next steps quote the doctor's full path and name the engine copy for uninstall`, () => {
    const { ctx, sel } = winCodebuddy({ home });
    const steps = codebuddy.nextSteps(ctx, sel);
    assert.equal(steps.verify, `node "$env:USERPROFILE\\.openviking\\agent-integrations\\codebuddy\\marketplace\\openviking-memory\\agent-integrations\\codebuddy\\scripts\\ov-memory-doctor.mjs"`);
    assert.equal(steps.uninstall, `node "$env:USERPROFILE\\.openviking\\installer\\memory-plugin-shared\\installer\\install.mjs" --uninstall --yes --harness codebuddy`);
  });
}

test("win32: CODEBUDDY_CONFIG_DIR moves the plugins dir and the cache uninstall removes; a relative value is ignored", async () => {
  const custom = "D:\\配置 cb";
  const removed = [];
  const { ctx, sel } = winCodebuddy({ files: [npmShim(JANE)], env: { CODEBUDDY_CONFIG_DIR: custom }, extra: { remove: (file) => removed.push(file) } });
  codebuddy.plan(ctx, sel);
  assert.equal(ctx.records.plan[0].paths[0], `${custom}\\plugins`);
  ctx.confirm();
  await codebuddy.uninstall(ctx, sel);
  assert.equal(removed[0], `${custom}\\plugins\\cache\\openviking`);
  const relative = winCodebuddy({ env: { CODEBUDDY_CONFIG_DIR: "cb" } });
  assert.equal(configDir(relative.platform, relative.sel), `${JANE}\\.codebuddy`);
  const tilde = winCodebuddy({ env: { CODEBUDDY_CONFIG_DIR: "~\\cb" } });
  assert.equal(configDir(tilde.platform, tilde.sel), `${JANE}\\cb`);
});

for (const bad of ["C:\\Users\\a$b", "C:\\Users\\a`b", "C:\\Users\\Jane \u201CJ\u201D Doe"]) {
  test(`win32: a home like ${bad} is refused with a clear message before anything is downloaded`, async () => {
    const { ctx, sel } = winCodebuddy({ home: bad });
    codebuddy.plan(ctx, sel);
    assert.match(ctx.records.plan[0].note, /contains ", `, \$ or a typographic double quote/u);
    let ensured = false;
    ctx.bundle.ensure = async () => { ensured = true; return "C:\\x"; };
    ctx.confirm();
    assert.deepEqual(await codebuddy.install(ctx, sel), { status: "skipped" });
    assert.equal(ensured, false);
    assert.equal(ctx.records.notDone.length, 1);
    assert.match(ctx.records.notDone[0], /Set OPENVIKING_HOME to a folder without them/u);
  });
}

test("win32: the refusal reads in zh too, and an apostrophe or CJK home is accepted", () => {
  const { ctx, sel } = winCodebuddy({ home: "C:\\Users\\a$b", lang: "zh" });
  codebuddy.plan(ctx, sel);
  assert.match(ctx.records.plan[0].note, /将跳过：OpenViking 目录路径含有/u);
  for (const home of [WIN_HOME, CJK, "C:\\Users\\O\u2019Doe"]) {
    const { platform } = winCodebuddy({ home });
    assert.equal(pluginRootIsSafe(platform, marketplacePaths(platform, "codebuddy").pluginRoot), true, home);
  }
});

test("POSIX never refuses a plugin root: install.sh copies the template verbatim", (t) => {
  const { ctx } = linuxCtx(t, { confirmed: false });
  assert.equal(pluginRootIsSafe(ctx.platform, "/home/a$b/.openviking/x"), true);
});
