import assert from "node:assert/strict";
import { EventEmitter } from "node:events";
import fs from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";

import { HOST_SKILLS, harness } from "../catalog.mjs";
import { createContext } from "../context.mjs";
import { detectHarness, resolveHarnessPaths } from "../detect.mjs";
import { createPlatform } from "../platform.mjs";
import { memoryProbe } from "../../testing/memory-probe.mjs";
import { mergeZcode, renderHost } from "../../lib/install/registrations.mjs";
import { deps } from "./cursor.mjs";
import zcode, { cleanZcodeConfig } from "./zcode.mjs";

// Skipped on Windows: this drives the POSIX branch (os "linux") over the real
// file system, whose paths are Windows paths there. Linux runs it; the win32
// tests in this file cover the Windows branch.
const POSIX_ON_DISK = { skip: process.platform === "win32" && "the POSIX branch over a Windows file system" };

const EXAMPLES = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..", "..", "..");
const WIN_HOME = "C:\\Users\\Jane O'Doe 张三";
// A plain name with a space, a CJK name, and both with an apostrophe.
const WIN_HOMES = ["C:\\Users\\Jane Doe", "C:\\Users\\张三", WIN_HOME];
const WIN_NODE = "C:\\Program Files\\nodejs\\node.exe";
const slashes = (file) => file.replaceAll("\\", "/");

function quietIo(lines = []) {
  const stream = { write: (text) => lines.push(text) };
  return { stdout: stream, stderr: stream, color: false };
}

function selection(platform) {
  const spec = harness("zcode");
  return { id: "zcode", publicId: "zcode", spec, bin: null, label: spec.label, paths: resolveHarnessPaths(platform, spec) };
}

function realSetup(t, lines = []) {
  const home = fs.mkdtempSync(path.join(tmpdir(), "ov-zcode-"));
  t.after(() => fs.rmSync(home, { recursive: true, force: true }));
  const platform = createPlatform({ os: "linux", env: { ...process.env, HOME: home, OPENVIKING_HOME: "" } });
  const bundle = { mode: "dev", root: EXAMPLES, plannedRoot: EXAMPLES, ensure: async () => EXAMPLES, dir: (s) => path.join(EXAMPLES, s) };
  const ctx = createContext({ platform, io: quietIo(lines), bundle, state: { sourceMode: "dev" } });
  return { home, ctx, sel: selection(platform) };
}

const PROCESS_GROUP = { hooks: [{ type: "process", command: "C:/Program Files/nodejs/node.exe",
  args: ["C:/Users/Jane/.openviking/agent-integrations/zcode/scripts/hook.mjs", "session-start", "zcode"], timeoutMs: 30000 }] };
const TAGGED_GROUP = { hooks: [{ type: "command", command: "X='1' 'node' 'hook.mjs' session-start zcode # openviking-memory" }] };
const FOREIGN_GROUP = { hooks: [{ type: "command", command: "echo mine" }] };

test("uninstall cleanup: install.sh's rules on POSIX, the process form also recognised on win32", () => {
  const config = {
    theme: "dark",
    hooks: { enabled: true, events: { SessionStart: [FOREIGN_GROUP, TAGGED_GROUP, PROCESS_GROUP], Stop: [TAGGED_GROUP] } },
    mcp: { servers: { openviking: { env: { OPENVIKING_INTEGRATION_ID: "openviking-memory" } } } },
  };
  const posix = JSON.parse(cleanZcodeConfig(JSON.stringify(config), { isWindows: false }));
  assert.deepEqual(posix.hooks, { enabled: true, events: { SessionStart: [FOREIGN_GROUP, PROCESS_GROUP] } });
  assert.equal(posix.mcp, undefined);
  assert.equal(posix.theme, "dark");
  const win = JSON.parse(cleanZcodeConfig(JSON.stringify(config), { isWindows: true }));
  assert.deepEqual(win.hooks.events, { SessionStart: [FOREIGN_GROUP] });

  // A server of the same name that is not ours stays.
  const foreign = { mcp: { servers: { openviking: { command: "theirs" } } } };
  assert.deepEqual(JSON.parse(cleanZcodeConfig(JSON.stringify(foreign), { isWindows: true })), foreign);
  // Nothing safe to write: absent, malformed, not an object.
  assert.equal(cleanZcodeConfig(null, { isWindows: false }), null);
  assert.equal(cleanZcodeConfig("{ broken", { isWindows: false }), null);
  assert.equal(cleanZcodeConfig("[]", { isWindows: false }), null);
});

/** A win32 context over an in-memory probe and file map: pure logic only. */
function win32Setup({ home = WIN_HOME, files = {}, dirs = [], bins = [], env = {} } = {}) {
  const winEnv = {
    USERPROFILE: home, APPDATA: `${home}\\AppData\\Roaming`, LOCALAPPDATA: `${home}\\AppData\\Local`,
    PATH: path.win32.dirname(WIN_NODE), PATHEXT: ".COM;.EXE;.BAT;.CMD", ...env,
  };
  const probe = memoryProbe({ files: [WIN_NODE, ...bins, ...Object.keys(files)], dirs, caseInsensitive: true, pathFlavour: path.win32 });
  const platform = createPlatform({ os: "win32", env: winEnv, execPath: WIN_NODE, probe });
  const fsImpl = {
    readFileSync(file) {
      if (file in files) return files[file];
      throw Object.assign(new Error("ENOENT"), { code: "ENOENT" });
    },
    existsSync: (file) => probe.exists(file),
  };
  const spawnImpl = () => {
    const child = new EventEmitter();
    child.stdout = new EventEmitter();
    child.stderr = new EventEmitter();
    child.stdin = { on() {}, end() { setImmediate(() => child.emit("close", 0)); } };
    return child;
  };
  const lines = [];
  const ctx = createContext({ platform, io: quietIo(lines), fsImpl, spawnImpl, state: {} });
  return { platform, ctx, sel: selection(platform), lines };
}

/** The checkout's templates stand in for the installed integration's copy. */
function useCheckoutTemplates(t) {
  const saved = { ...deps };
  t.after(() => Object.assign(deps, saved));
  deps.templateRoot = () => path.join(EXAMPLES, "agent-hook-plugin");
}

test("win32: paths and plan under the profile, for every home", () => {
  for (const home of WIN_HOMES) {
    const { ctx, sel } = win32Setup({ home });
    // ZCode resolves config.json through os.homedir(), which is USERPROFILE.
    assert.equal(sel.paths.config, `${home}\\.zcode\\cli\\config.json`);
    assert.equal(sel.paths.skills, `${home}\\.zcode\\skills`);
    zcode.plan(ctx, sel);
    assert.deepEqual(ctx.records.plan[0].paths, [
      `${home}\\.zcode\\cli\\config.json`,
      `${home}\\.zcode\\hooks.json`,
      `${home}\\.zcode\\mcp.json`,
      `${home}\\.openviking\\agent-integrations\\zcode`,
      ...HOST_SKILLS.map((skill) => `${home}\\.zcode\\skills\\${skill}`),
    ]);
  }
  // A stray HOME (set by MSYS tools) never moves the config.
  const { sel } = win32Setup({ env: { HOME: "/c/msys/home/jane" } });
  assert.equal(sel.paths.config, `${WIN_HOME}\\.zcode\\cli\\config.json`);
});

test("win32: detected by ~/.zcode or a zcode executable on PATH, never by a PowerShell shim alone", () => {
  const spec = harness("zcode");
  const home = "C:\\Users\\张三";
  assert.equal(detectHarness(win32Setup({ home }).platform, spec).detected, false);
  assert.deepEqual(detectHarness(win32Setup({ home, dirs: [`${home}\\.zcode`] }).platform, spec),
    { detected: true, via: `${home}\\.zcode` });
  const bin = "C:\\tools";
  assert.deepEqual(detectHarness(win32Setup({ home, bins: [`${bin}\\zcode.cmd`], env: { PATH: bin } }).platform, spec),
    { detected: true, via: `${bin}\\zcode.cmd` });
  assert.deepEqual(detectHarness(win32Setup({ home, bins: [`${bin}\\ZCode.EXE`], env: { PATH: bin } }).platform, spec).detected, true);
  assert.equal(detectHarness(win32Setup({ home, bins: [`${bin}\\zcode.ps1`], env: { PATH: bin } }).platform, spec).detected, false);
});

test("win32: hooks are the shell-free process form with timeoutMs; MCP carries the integration env", (t) => {
  useCheckoutTemplates(t);
  for (const home of WIN_HOMES) {
    const { ctx, sel } = win32Setup({ home });
    const regs = zcode.registrations(ctx, sel);
    const root = `${slashes(home)}/.openviking/agent-integrations/zcode`;
    const hooks = regs.filter((reg) => reg.role === "hook");
    // One group per event, the same timeouts as the POSIX template, in milliseconds.
    assert.deepEqual(hooks.map(({ event, matcher, form, command, args, timeoutMs }) => ({ event, matcher, form, command, args, timeoutMs })), [
      { event: "SessionStart", matcher: undefined, form: "process", command: "C:/Program Files/nodejs/node.exe",
        args: [`${root}/scripts/hook.mjs`, "session-start", "zcode"], timeoutMs: 30000 },
      { event: "UserPromptSubmit", matcher: undefined, form: "process", command: "C:/Program Files/nodejs/node.exe",
        args: [`${root}/scripts/hook.mjs`, "user-prompt-submit", "zcode"], timeoutMs: 20000 },
      { event: "PreToolUse", matcher: "Read|Glob|Grep", form: "process", command: "C:/Program Files/nodejs/node.exe",
        args: [`${root}/scripts/uri-guard.mjs`, "zcode"], timeoutMs: 5000 },
      { event: "Stop", matcher: undefined, form: "process", command: "C:/Program Files/nodejs/node.exe",
        args: [`${root}/scripts/hook.mjs`, "stop", "zcode"], timeoutMs: 30000 },
    ]);
    const mcp = regs.find((reg) => reg.role === "mcp");
    assert.equal(mcp.command, "C:/Program Files/nodejs/node.exe");
    assert.deepEqual(mcp.args, [`${root}/servers/mcp-proxy.mjs`]);
    assert.equal(mcp.env.OPENVIKING_INTEGRATION_ID, "openviking-memory");
    assert.equal(mcp.env.OPENVIKING_HOOK_SOURCE, "zcode");
  }
});

/** config.json as a win32 install writes it, rendered from the checkout's templates. */
function win32Config(t, { home = WIN_HOME, existing = {} } = {}) {
  useCheckoutTemplates(t);
  const root = `${home}\\.openviking\\agent-integrations\\zcode`;
  const { files } = renderHost({
    host: "zcode", clientId: "zcode", root, templateRoot: path.join(EXAMPLES, "agent-hook-plugin"),
    nodeBin: WIN_NODE, version: "1.0.1", os: "win32", home, ovHome: `${home}\\.openviking`,
  });
  return mergeZcode(existing, files.hooks, files.mcp).config;
}

test("win32: the written config.json has no shell syntax, and a re-install replaces our groups", (t) => {
  const foreignProcess = { matcher: "Bash", hooks: [{ type: "process", command: "node", args: ["C:/x/guard.mjs"] }] };
  for (const home of WIN_HOMES) {
    const first = win32Config(t, { home, existing: { theme: "dark", hooks: { events: { PreToolUse: [foreignProcess] } } } });
    assert.equal(first.theme, "dark");
    assert.equal(first.hooks.enabled, true);
    const handler = first.hooks.events.SessionStart[0].hooks[0];
    // The process runner has no `timeout` and no `env` (ZCode contracts hooks/index.ts:393-401).
    assert.deepEqual(Object.keys(handler), ["type", "command", "args", "timeoutMs"]);
    const text = JSON.stringify(first.hooks);
    // An apostrophe in the user name is plain argv text here: no shell ever parses it.
    assert.doesNotMatch(text, /OPENVIKING_|#|\\\\/u, "no env prefix, comment or backslash");
    assert.deepEqual(first.hooks.events.PreToolUse[0], foreignProcess, "a foreign process hook is kept first");

    const again = win32Config(t, { home, existing: first });
    assert.deepEqual(again, first, "re-install is idempotent");
  }
});

test("win32: uninstall removes the process form install.sh's tag test cannot see, and keeps foreign entries", (t) => {
  const foreignProcess = { hooks: [{ type: "process", command: "node", args: ["C:/x/guard.mjs"] }] };
  for (const home of WIN_HOMES) {
    const installed = win32Config(t, {
      home,
      existing: { theme: "dark", hooks: { events: { Stop: [foreignProcess] } }, mcp: { servers: { other: { command: "x" } } } },
    });
    const cleaned = JSON.parse(cleanZcodeConfig(JSON.stringify(installed), { isWindows: true }));
    assert.deepEqual(cleaned, {
      theme: "dark", hooks: { events: { Stop: [foreignProcess] }, enabled: true }, mcp: { servers: { other: { command: "x" } } },
    });
    // Without the win32 rule our process groups would stay behind.
    const posixRule = JSON.parse(cleanZcodeConfig(JSON.stringify(installed), { isWindows: false }));
    assert.equal(posixRule.hooks.events.SessionStart.length, 1);
  }
});

test("win32: validation accepts the process form and smokes it the way ZCode spawns it", async (t) => {
  const home = "C:\\Users\\Jane Doe";
  const root = `${home}\\.openviking\\agent-integrations\\zcode`;
  const configPath = `${home}\\.zcode\\cli\\config.json`;
  const files = { [configPath]: JSON.stringify(win32Config(t, { home })) };
  for (const file of ["scripts\\hook.mjs", "scripts\\uri-guard.mjs", "integration.json", "lib\\agent-hook-runtime.mjs"]) files[`${root}\\${file}`] = "";
  for (const skill of HOST_SKILLS) files[`${home}\\.zcode\\skills\\${skill}\\SKILL.md`] = "";
  const { ctx, sel } = win32Setup({ home, files });
  ctx.confirm();
  const smoked = [];
  deps.runRegistration = async (registration, options) => {
    smoked.push({ registration, env: options.env });
    return { code: 0 };
  };
  assert.deepEqual(await zcode.validate(ctx, sel), { level: "ok", agentFatal: false, problems: [] });
  assert.deepEqual(ctx.records.calls.map((call) => call.argv), [
    [WIN_NODE, "--check", `${root}\\scripts\\hook.mjs`],
    [WIN_NODE, "--check", `${root}\\scripts\\uri-guard.mjs`],
  ]);
  assert.equal(smoked.length, 1);
  assert.equal(smoked[0].env.OPENVIKING_MEMORY_ENABLED, "0");
  assert.equal(smoked[0].registration.form, "process");
  assert.equal(smoked[0].registration.command, "C:/Program Files/nodejs/node.exe");
  assert.deepEqual(smoked[0].registration.args, [`${slashes(root)}/scripts/hook.mjs`, "session-start", "zcode"]);

  // Without our MCP server the file no longer shows the integration: incomplete.
  const bare = JSON.parse(files[configPath]);
  delete bare.mcp;
  const missing = win32Setup({ home, files: { ...files, [configPath]: JSON.stringify(bare) } });
  missing.ctx.confirm();
  assert.equal((await zcode.validate(missing.ctx, missing.sel)).level, "fail");
  assert.ok(missing.lines.some((line) => line.includes("zcode: OpenViking hook or MCP config is incomplete")));
});

test("win32: next steps are PowerShell-pasteable for every home", async () => {
  const { installCommand } = await import("../self-copy.mjs");
  for (const home of WIN_HOMES) {
    const { platform, ctx, sel } = win32Setup({ home });
    ctx.state.installCommand = installCommand(platform, "https://openviking.ai");
    const step = zcode.nextSteps(ctx, sel);
    assert.equal(step.title, "ZCode");
    assert.equal(step.next, "restart ZCode");
    assert.equal(step.verify, 'node "$env:USERPROFILE\\.openviking\\agent-integrations\\zcode\\scripts\\ov-memory-doctor.mjs"');
    assert.equal(step.uninstall,
      `& ([scriptblock]::Create((irm https://docs.openviking.ai/dl/memory-plugin-shared/install.ps1))) --uninstall --yes --harness zcode`);
  }
  const zh = win32Setup({ home: "C:\\Users\\张三" });
  const zhCtx = createContext({ platform: zh.platform, lang: "zh", io: quietIo(), state: {} });
  assert.equal(zcode.nextSteps(zhCtx, zh.sel).next, "重启 ZCode");
});

test("install folds hooks and MCP into config.json, keeps user settings, uninstall restores them", POSIX_ON_DISK, async (t) => {
  const lines = [];
  const { home, ctx, sel } = realSetup(t, lines);
  const configPath = path.join(home, ".zcode", "cli", "config.json");
  fs.mkdirSync(path.dirname(configPath), { recursive: true });
  fs.writeFileSync(configPath, JSON.stringify({ theme: "dark", hooks: { events: { SessionStart: [FOREIGN_GROUP] } } }));
  ctx.confirm();
  assert.deepEqual(await zcode.install(ctx, sel), { status: "done" });
  const config = JSON.parse(fs.readFileSync(configPath, "utf8"));
  assert.equal(config.theme, "dark");
  assert.equal(config.hooks.enabled, true);
  assert.deepEqual(config.hooks.events.SessionStart[0], FOREIGN_GROUP);
  assert.match(JSON.stringify(config.hooks.events.SessionStart[1]), /scripts\/hook\.mjs.*session-start zcode/u);
  assert.match(config.mcp.servers.openviking.args[0], /zcode\/servers\/mcp-proxy\.mjs$/u);
  assert.ok(lines.some((line) => line.includes(`ZCode hooks installed: ${configPath} (hooks.events)`)));
  assert.equal((await zcode.validate(ctx, sel)).level, "ok");

  assert.deepEqual(await zcode.install(ctx, sel), { status: "done" });
  assert.equal(JSON.parse(fs.readFileSync(configPath, "utf8")).hooks.events.SessionStart.length, 2, "re-install replaces our group");

  assert.deepEqual(await zcode.uninstall(ctx, sel), { status: "done" });
  assert.deepEqual(JSON.parse(fs.readFileSync(configPath, "utf8")), {
    theme: "dark", hooks: { events: { SessionStart: [FOREIGN_GROUP] }, enabled: true },
  });
  assert.equal(fs.existsSync(path.join(home, ".zcode", "hooks.json")), false);
  assert.equal(fs.existsSync(path.join(home, ".zcode", "mcp.json")), false);
  assert.equal(fs.existsSync(path.join(home, ".zcode", "skills", "openviking-memory")), false);
});

test("uninstall leaves a malformed config.json alone and still finishes", async (t) => {
  const { home, ctx, sel } = realSetup(t);
  const configPath = path.join(home, ".zcode", "cli", "config.json");
  fs.mkdirSync(path.dirname(configPath), { recursive: true });
  fs.writeFileSync(configPath, "{ broken");
  ctx.confirm();
  assert.deepEqual(await zcode.uninstall(ctx, sel), { status: "done" });
  assert.equal(fs.readFileSync(configPath, "utf8"), "{ broken");
});

test("uninstall stops on a config.json write failure, before the runtime is removed", async (t) => {
  const { home, ctx, sel } = realSetup(t);
  const configPath = path.join(home, ".zcode", "cli", "config.json");
  fs.mkdirSync(path.dirname(configPath), { recursive: true });
  fs.writeFileSync(configPath, JSON.stringify({ hooks: { events: { SessionStart: [TAGGED_GROUP] } } }));
  fs.mkdirSync(ctx.paths.integration("zcode"), { recursive: true });
  ctx.confirm();
  ctx.writeText = () => { throw Object.assign(new Error("EPERM: config.json is busy"), { code: "EPERM" }); };
  assert.deepEqual(await zcode.uninstall(ctx, sel), { status: "failed", fatal: true });
  assert.ok(fs.existsSync(ctx.paths.integration("zcode")));
});

test("a malformed config.json stops the install with the bash installer's warning", async (t) => {
  const lines = [];
  const { home, ctx, sel } = realSetup(t, lines);
  const configPath = path.join(home, ".zcode", "cli", "config.json");
  fs.mkdirSync(path.dirname(configPath), { recursive: true });
  fs.writeFileSync(configPath, "{ broken");
  ctx.confirm();
  assert.deepEqual(await zcode.install(ctx, sel), { status: "failed", fatal: true });
  assert.equal(fs.readFileSync(configPath, "utf8"), "{ broken");
  assert.ok(lines.some((line) => line.includes("Cannot safely update")));
  assert.ok(lines.some((line) => line.startsWith("!!  Failed to merge ZCode config")));
});
