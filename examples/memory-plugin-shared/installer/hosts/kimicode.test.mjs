import assert from "node:assert/strict";
import { existsSync, mkdirSync, mkdtempSync, readFileSync, readdirSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";

import { harness } from "../catalog.mjs";
import { createContext } from "../context.mjs";
import { resolveHarnessPaths } from "../detect.mjs";
import { copyTree, createPlatform } from "../platform.mjs";
import { memoryProbe } from "../../testing/memory-probe.mjs";
import { hostInvocation } from "../host-shell.mjs";
import { createKimicodeHost, kimiInstallState, kimiPluginRoot, kimiRegistrations } from "./kimicode.mjs";
import { BusyDirectoryError, isBusyOutput } from "./opencode.mjs";

const HERE = path.dirname(fileURLToPath(import.meta.url));
const HOST_SRC = path.resolve(HERE, "..", "..", "..", "agent-hook-plugin", "hosts", "kimicode");
const MANIFEST = JSON.parse(readFileSync(path.join(HOST_SRC, "kimi.plugin.json"), "utf8"));
const SPEC = harness("kimicode");

// The assembled generic plugin root, as assemble_agent_integration leaves it
// for a Kimi bundle (install.sh:2766-2821), with a hook that exits 0.
function writeFakeRoot(root) {
  mkdirSync(path.join(root, "hosts"), { recursive: true });
  // Not fs.cpSync: on Windows, Node 22's leaves nothing under a non-ASCII path.
  copyTree(createPlatform(), HOST_SRC, path.join(root, "hosts", "kimicode"));
  for (const name of ["README.md", "README_CN.md", "DESIGN.md"]) writeFileSync(path.join(root, name), "doc\n");
  writeFileSync(path.join(root, "plugin.json"), "{\"version\":\"1.0.0\"}\n");
  const hook = 'import fs from "node:fs"; fs.readFileSync(0); process.exit(Number(process.env.FAKE_HOOK_EXIT || 0));\n';
  for (const file of ["scripts/hook.mjs", "scripts/uri-guard.mjs", "servers/mcp-proxy.mjs", "lib/agent-hook-runtime.mjs"]) {
    mkdirSync(path.dirname(path.join(root, file)), { recursive: true });
    writeFileSync(path.join(root, file), file.startsWith("scripts/") ? hook : "export {};\n");
  }
  mkdirSync(path.join(root, "skills", "openviking-memory"), { recursive: true });
  writeFileSync(path.join(root, "skills", "openviking-memory", "SKILL.md"), "# skill\n");
}

function setup(t, env = {}) {
  const parent = mkdtempSync(path.join(tmpdir(), "ov-kimicode-"));
  t.after(() => rmSync(parent, { recursive: true, force: true }));
  const home = path.join(parent, "Jane O'Doe 张三");
  mkdirSync(home);
  const out = [];
  const io = { stdout: { write: (s) => out.push(s) }, stderr: { write: (s) => out.push(s) }, color: false };
  const platform = createPlatform({ env: { ...process.env, HOME: home, USERPROFILE: home, OPENVIKING_HOME: "", KIMI_CODE_HOME: "", ...env } });
  const ctx = createContext({ platform, io, state: { sourceMode: "archive" } });
  const sel = { id: "kimicode", publicId: "kimicode", spec: SPEC, bin: null, label: "Kimi Code", paths: resolveHarnessPaths(platform, SPEC) };
  const host = createKimicodeHost({
    async assembleAgentIntegration(context, { host: name, destName, bundleRoot }) {
      assert.equal(name, "kimicode");
      const root = path.join(bundleRoot, "agent-integrations", destName);
      writeFakeRoot(root);
      return root;
    },
  });
  return { home, ctx, sel, host, out };
}

test("install builds the self-contained bundle and registers it with Kimi", async (t) => {
  const { ctx, sel, host, home } = setup(t);
  ctx.confirm();
  assert.deepEqual(await host.install(ctx, sel), { status: "done" });
  const root = path.join(home, ".kimi-code", "plugins", "managed", "openviking-memory");
  assert.deepEqual(JSON.parse(readFileSync(path.join(root, "kimi.plugin.json"), "utf8")), MANIFEST);
  assert.ok(existsSync(path.join(root, "skills", "openviking-memory", "SKILL.md")), "skills at the plugin root");
  const runtime = path.join(root, "agent-integrations", "kimicode");
  assert.equal(existsSync(path.join(runtime, "skills")), false);
  for (const name of ["README.md", "README_CN.md", "DESIGN.md", "plugin.json"]) assert.equal(existsSync(path.join(runtime, name)), false);
  assert.deepEqual(readdirSync(path.join(runtime, "hosts", "kimicode")).sort(), ["decode.mjs", "host.mjs"]);
  const registry = JSON.parse(readFileSync(path.join(home, ".kimi-code", "plugins", "installed.json"), "utf8"));
  assert.equal(registry.plugins[0].root, root);
  assert.equal(registry.plugins[0].enabled, true);
  // The uninstall helper is kept; no staging, backup or bundle directory is left.
  assert.ok(existsSync(path.join(ctx.paths.integration("kimicode"), "lib", "install", "kimicode-plugin.mjs")));
  assert.deepEqual(readdirSync(ctx.paths.agentIntegrations), ["kimicode"]);
  assert.deepEqual(readdirSync(path.join(ctx.paths.integration("kimicode"), "lib")), ["install"]);

  assert.deepEqual(await host.validate(ctx, sel), { level: "ok", agentFatal: false, problems: [] });
});

test("a re-install keeps a switched-off plugin off; validation notes it without a problem (install.sh:3719-3724)", async (t) => {
  const { ctx, sel, host, home, out } = setup(t);
  ctx.confirm();
  await host.install(ctx, sel);
  const file = path.join(home, ".kimi-code", "plugins", "installed.json");
  const registry = JSON.parse(readFileSync(file, "utf8"));
  registry.plugins[0].enabled = false;
  writeFileSync(file, JSON.stringify(registry));
  await host.install(ctx, sel);
  assert.equal(JSON.parse(readFileSync(file, "utf8")).plugins[0].enabled, false);
  assert.deepEqual(await host.validate(ctx, sel), { level: "ok", agentFatal: false, problems: [] });
  assert.match(out.join(""), /switched off in Kimi Code/u);
});

test("a failed registration restores the previous helper and is fatal", async (t) => {
  const { ctx, sel, host, home } = setup(t);
  ctx.confirm();
  await host.install(ctx, sel);
  const helper = path.join(ctx.paths.integration("kimicode"), "lib", "install", "kimicode-plugin.mjs");
  writeFileSync(helper, "// previous helper\n");
  writeFileSync(path.join(home, ".kimi-code", "plugins", "installed.json"), "{\"plugins\": 5}");
  assert.deepEqual(await host.install(ctx, sel), { status: "failed", fatal: true });
  assert.equal(readFileSync(helper, "utf8"), "// previous helper\n");
  assert.deepEqual(readdirSync(ctx.paths.agentIntegrations), ["kimicode"]);
});

test("validation fails fatally when the hook does not run", async (t) => {
  const { ctx, sel, host } = setup(t);
  ctx.confirm();
  await host.install(ctx, sel);
  const failing = createContext({
    platform: createPlatform({ env: { ...ctx.platform.env, FAKE_HOOK_EXIT: "2" } }),
    io: { stdout: { write() {} }, stderr: { write() {} } },
  });
  const result = await host.validate(failing, sel);
  assert.equal(result.agentFatal, true);
  rmSync(path.join(sel.paths.home, "plugins", "managed", "openviking-memory", "kimi.plugin.json"));
  assert.equal((await host.validate(ctx, sel)).agentFatal, true);
});

test("uninstall: an invalid registry is refused untouched; a valid one is cleaned", async (t) => {
  const { ctx, sel, host, home } = setup(t);
  ctx.confirm();
  const file = path.join(home, ".kimi-code", "plugins", "installed.json");
  mkdirSync(path.dirname(file), { recursive: true });
  writeFileSync(file, "{ broken");
  assert.equal(kimiInstallState(ctx, sel.paths.home), "invalid");
  assert.deepEqual(await host.uninstall(ctx, sel), { status: "failed", fatal: true });
  assert.equal(readFileSync(file, "utf8"), "{ broken");

  rmSync(file);
  await host.install(ctx, sel);
  assert.equal(kimiInstallState(ctx, sel.paths.home), "yes");
  assert.deepEqual(await host.uninstall(ctx, sel), { status: "done" });
  assert.deepEqual(JSON.parse(readFileSync(file, "utf8")).plugins, []);
  assert.equal(existsSync(path.join(home, ".kimi-code", "plugins", "managed", "openviking-memory")), false);
  assert.equal(existsSync(ctx.paths.integration("kimicode")), false);
  // Nothing installed: uninstall still succeeds.
  assert.deepEqual(await host.uninstall(ctx, sel), { status: "done" });
});

test("a managed copy counts as installed even when the registry is unreadable (install.sh:2991)", async (t) => {
  const { ctx, sel, home } = setup(t);
  mkdirSync(path.join(home, ".kimi-code", "plugins", "managed", "openviking-memory"), { recursive: true });
  writeFileSync(path.join(home, ".kimi-code", "plugins", "installed.json"), "{ broken");
  assert.equal(kimiInstallState(ctx, sel.paths.home), "yes");
  // The helper then reads the registry and refuses it, which stops the uninstall.
  writeFileSync(path.join(home, ".kimi-code", "plugins", "installed.json"), "{\"plugins\": 5}");
  assert.equal(kimiInstallState(ctx, sel.paths.home), "yes");
  rmSync(path.join(home, ".kimi-code", "plugins", "managed"), { recursive: true });
  assert.equal(kimiInstallState(ctx, sel.paths.home), "no");
});

test("KIMI_CODE_HOME is honoured", async (t) => {
  const { sel, host, home } = setup(t);
  const custom = path.join(home, "kimi home");
  const platform = createPlatform({ env: { HOME: home, PATH: process.env.PATH, KIMI_CODE_HOME: custom } });
  const ctx2 = createContext({ platform, io: { stdout: { write() {} }, stderr: { write() {} } }, state: { sourceMode: "archive" } });
  ctx2.confirm();
  const sel2 = { ...sel, paths: resolveHarnessPaths(platform, SPEC) };
  assert.equal(sel2.paths.home, custom);
  assert.deepEqual(await host.install(ctx2, sel2), { status: "done" });
  assert.ok(existsSync(path.join(custom, "plugins", "managed", "openviking-memory", "kimi.plugin.json")));
});

test("win32: Kimi runs the unchanged manifest literal through cmd.exe in the plugin root", () => {
  const platform = createPlatform({ os: "win32", env: { USERPROFILE: "C:\\Users\\Jane O'Doe 张三" }, probe: memoryProbe({ pathFlavour: path.win32 }) });
  const root = "C:\\Users\\Jane O'Doe 张三\\.kimi-code\\plugins\\managed\\openviking-memory";
  const regs = kimiRegistrations(platform, MANIFEST, root);
  const start = regs.find((reg) => reg.event === "SessionStart");
  assert.deepEqual(start, {
    host: "kimicode", client: "kimicode", role: "hook", event: "SessionStart", form: "cmd",
    command: "node ./agent-integrations/kimicode/scripts/hook.mjs session-start kimicode", cwd: root, timeoutMs: 30_000,
  });
  // The home with a space only ever appears as the cwd.
  for (const reg of regs) assert.equal(String(reg.command).includes("Jane"), false);
  const mcp = regs.find((reg) => reg.role === "mcp");
  assert.equal(mcp.command, "node");
  assert.deepEqual(mcp.args, ["./agent-integrations/kimicode/servers/mcp-proxy.mjs"]);
});

test("busy output is recognised on win32 only", () => {
  const win = createPlatform({ os: "win32", env: { USERPROFILE: "C:\\Users\\a" }, probe: memoryProbe({ pathFlavour: path.win32 }) });
  const linux = createPlatform({ os: "linux", env: { HOME: "/home/a" }, probe: memoryProbe() });
  const message = "EBUSY: resource busy or locked, rename 'C:\\x' -> 'C:\\y'";
  assert.equal(isBusyOutput(win, message), true);
  assert.equal(isBusyOutput(win, "invalid Kimi plugin registry"), false);
  assert.equal(isBusyOutput(linux, message), false);
});

test("next steps on win32 print a quoted doctor path and the engine-copy uninstall", () => {
  const platform = createPlatform({ os: "win32", env: { USERPROFILE: "C:\\Users\\Jane O'Doe 张三" }, probe: memoryProbe({ pathFlavour: path.win32 }) });
  const ctx = createContext({ platform, lang: "zh", io: { stdout: { write() {} }, stderr: { write() {} } } });
  const host = createKimicodeHost({});
  const step = host.nextSteps(ctx, { id: "kimicode", paths: resolveHarnessPaths(platform, SPEC) });
  assert.equal(step.verify, 'node "$env:USERPROFILE\\.kimi-code\\plugins\\managed\\openviking-memory\\agent-integrations\\kimicode\\scripts\\ov-memory-doctor.mjs"');
  assert.equal(step.uninstall, '& ([scriptblock]::Create((irm https://docs.openviking.ai/dl/memory-plugin-shared/install.ps1))) --uninstall --yes --harness kimicode');
  assert.equal(step.next, "新建会话（不要用 /reload）");
});

// ---------------------------------------------------------------------------
// win32 decisions, with an injected platform.

const JANE = "C:\\Users\\Jane Doe";
const CJK = "C:\\Users\\张三";
const silent = { stdout: { write() {} }, stderr: { write() {} } };

function winPlatform(home, env = {}) {
  return createPlatform({ os: "win32", env: { USERPROFILE: home, ComSpec: "C:\\Windows\\system32\\cmd.exe", ...env }, probe: memoryProbe({ pathFlavour: path.win32 }) });
}

/** A win32 context whose file system and Node are stand-ins: `files` lists what exists. */
function winContext(platform, { files = [], runNode, lang = "en" } = {}) {
  const ctx = createContext({ platform, lang, io: silent });
  ctx.confirm();
  const removed = [];
  return Object.assign(Object.create(ctx), {
    exists: (file) => files.includes(file),
    readText: () => null,
    remove: (file) => removed.push(file),
    mkdir() {},
    runNode,
    bundle: { async ensure() {} },
    removed,
  });
}

test("win32: the data dir is %USERPROFILE%\\.kimi-code, or KIMI_CODE_HOME", () => {
  for (const home of [JANE, CJK]) {
    const paths = resolveHarnessPaths(winPlatform(home), SPEC);
    assert.equal(paths.home, `${home}\\.kimi-code`);
    assert.equal(paths.plugins, `${home}\\.kimi-code\\plugins`);
    assert.equal(kimiPluginRoot(winPlatform(home), paths.home), `${home}\\.kimi-code\\plugins\\managed\\openviking-memory`);
  }
  const custom = resolveHarnessPaths(winPlatform(JANE, { KIMI_CODE_HOME: "D:\\Kimi Home" }), SPEC);
  assert.equal(custom.home, "D:\\Kimi Home");
  assert.equal(custom.plugins, "D:\\Kimi Home\\plugins");
});

test("win32: the plan lists Kimi's plugins dir and the integration dir", () => {
  const platform = winPlatform(JANE);
  const ctx = createContext({ platform, io: silent });
  createKimicodeHost({}).plan(ctx, { id: "kimicode", label: "Kimi Code", paths: resolveHarnessPaths(platform, SPEC) });
  assert.deepEqual(ctx.records.plan[0].paths, [`${JANE}\\.kimi-code\\plugins`, `${JANE}\\.openviking\\agent-integrations\\kimicode`]);
});

test("win32: the SessionStart smoke runs cmd.exe /d /s /c with the plugin root as cwd, as Kimi does", () => {
  for (const home of [JANE, CJK]) {
    const platform = winPlatform(home);
    const root = kimiPluginRoot(platform, `${home}\\.kimi-code`);
    const start = kimiRegistrations(platform, MANIFEST, root).find((reg) => reg.event === "SessionStart");
    const run = hostInvocation(start, { platform });
    assert.equal(run.file, "C:\\Windows\\system32\\cmd.exe");
    assert.deepEqual(run.args, ["/d", "/s", "/c", '"node ./agent-integrations/kimicode/scripts/hook.mjs session-start kimicode"']);
    assert.equal(run.options.cwd, root);
    assert.equal(run.options.windowsVerbatimArguments, true);
    assert.equal(run.options.windowsHide, true);
  }
});

test("win32: every manifest hook is a cmd form with no absolute path; MCP stays a PATH command", () => {
  const platform = winPlatform(CJK);
  const regs = kimiRegistrations(platform, MANIFEST, kimiPluginRoot(platform, `${CJK}\\.kimi-code`));
  assert.equal(regs.filter((reg) => reg.role === "hook").length, MANIFEST.hooks.length);
  for (const reg of regs) {
    assert.equal(reg.form, reg.role === "hook" ? "cmd" : "exec");
    for (const text of [reg.command, ...(reg.args || [])]) {
      assert.doesNotMatch(text, /[A-Za-z]:\\|张三/u, `${text} carries no absolute path`);
      // cmd.exe would expand these inside the /s /c string.
      assert.doesNotMatch(text, /[%^&|<>"]/u);
    }
  }
  // Kimi rejects an absolute MCP command: "must be a PATH command or start with ./".
  const mcp = regs.find((reg) => reg.role === "mcp");
  assert.equal(mcp.command, "node");
  assert.equal(mcp.env.OPENVIKING_HOOK_SOURCE, "kimicode");
});

test("win32: an uninstall Kimi blocks says to quit Kimi Code and keeps the helper for the re-run", async () => {
  const platform = winPlatform(CJK);
  const kimiHome = `${CJK}\\.kimi-code`;
  const helper = `${CJK}\\.openviking\\agent-integrations\\kimicode\\lib\\install\\kimicode-plugin.mjs`;
  const calls = [];
  const ctx = winContext(platform, {
    lang: "zh",
    files: [kimiPluginRoot(platform, kimiHome), helper],
    async runNode(script, args) {
      calls.push([script, ...args]);
      return { status: 1, stdout: "", stderr: `EBUSY: resource busy or locked, rmdir '${kimiHome}\\plugins\\managed\\openviking-memory'\n` };
    },
  });
  const sel = { id: "kimicode", paths: resolveHarnessPaths(platform, SPEC) };
  assert.deepEqual(await createKimicodeHost({}).uninstall(ctx, sel), { status: "failed" });
  assert.deepEqual(calls, [[helper, "remove", kimiHome]]);
  assert.deepEqual(ctx.records.notDone, ["Kimi Code 正在使用 ~\\.kimi-code\\plugins\\managed\\openviking-memory。请退出 Kimi Code 后重新运行卸载。"]);
  assert.deepEqual(ctx.removed, [], "the integration dir and its helper stay");
});

test("win32: a registry failure that is not a held file stays fatal", async () => {
  const platform = winPlatform(JANE);
  const kimiHome = `${JANE}\\.kimi-code`;
  const ctx = winContext(platform, {
    files: [kimiPluginRoot(platform, kimiHome), `${JANE}\\.openviking\\agent-integrations\\kimicode\\lib\\install\\kimicode-plugin.mjs`],
    async runNode() { return { status: 1, stdout: "", stderr: `invalid Kimi plugin registry: ${kimiHome}\\plugins\\installed.json\n` }; },
  });
  assert.deepEqual(await createKimicodeHost({}).uninstall(ctx, { id: "kimicode", paths: resolveHarnessPaths(platform, SPEC) }), { status: "failed", fatal: true });
  assert.deepEqual(ctx.records.notDone, []);
});

test("win32: an install that finds its staging dir held says to quit Kimi Code, not fatal", async () => {
  const platform = winPlatform(JANE);
  const held = `${JANE}\\.openviking\\agent-integrations\\kimicode-bundle.1`;
  const ctx = winContext(platform);
  const host = createKimicodeHost({
    async assembleAgentIntegration() { throw new BusyDirectoryError(held, Object.assign(new Error("EBUSY"), { code: "EBUSY" })); },
  });
  assert.deepEqual(await host.install(ctx, { id: "kimicode", paths: resolveHarnessPaths(platform, SPEC) }), { status: "failed" });
  assert.deepEqual(ctx.records.notDone, ["Kimi Code is using ~\\.openviking\\agent-integrations\\kimicode-bundle.1. Quit Kimi Code and run the installer again."]);
});

test("win32: next steps for Jane Doe and KIMI_CODE_HOME quote the doctor path in full", () => {
  const platform = winPlatform(JANE, { KIMI_CODE_HOME: "D:\\Kimi Home" });
  const ctx = createContext({ platform, io: silent });
  const step = createKimicodeHost({}).nextSteps(ctx, { id: "kimicode", paths: resolveHarnessPaths(platform, SPEC) });
  assert.equal(step.verify, "node 'D:\\Kimi Home\\plugins\\managed\\openviking-memory\\agent-integrations\\kimicode\\scripts\\ov-memory-doctor.mjs'");
  assert.equal(step.uninstall, `& ([scriptblock]::Create((irm https://docs.openviking.ai/dl/memory-plugin-shared/install.ps1))) --uninstall --yes --harness kimicode`);
  assert.equal(step.next, "start a new session (not /reload)");
  assert.equal(step.title, "Kimi Code");
});
