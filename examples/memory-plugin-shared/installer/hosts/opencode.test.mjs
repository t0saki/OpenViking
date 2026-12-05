import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { chmodSync, existsSync, lstatSync, mkdirSync, mkdtempSync, readFileSync, readdirSync, readlinkSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";

import { harness } from "../catalog.mjs";
import { WriteBeforeConfirmError, createContext } from "../context.mjs";
import { resolveHarnessPaths } from "../detect.mjs";
import { createPlatform, memoryProbe } from "../platform.mjs";
import {
  BusyDirectoryError,
  createOpencodeHost,
  linkPluginDir,
  nodeCommandHint,
  opencodeConfigEdit,
  opencodeConfigFile,
  pluginLinkType,
  quitAndRerun,
  removeDir,
  removeHint,
  replaceDir,
  uninstallCommand,
} from "./opencode.mjs";

// Skipped on Windows: the fake CLIs here are #! scripts on a ":"-separated PATH,
// which Windows cannot start. Linux runs these; the win32 tests in this file
// drive the same step down its Windows branch.
const POSIX_FAKE_CLIS = { skip: process.platform === "win32" && "fake CLIs are #! scripts Windows cannot start" };

const HERE = path.dirname(fileURLToPath(import.meta.url));
const JSONC_EDIT = path.resolve(HERE, "..", "..", "lib", "install", "jsonc-edit.mjs");
const SPEC = harness("opencode");
const quiet = { stdout: { write() {} }, stderr: { write() {} } };

function fakeCli(binDir, name, body = "") {
  mkdirSync(binDir, { recursive: true });
  const file = path.join(binDir, name);
  writeFileSync(file, `#!${process.execPath}\n${body}\n`);
  chmodSync(file, 0o755);
  return file;
}

function fakeBundle(root) {
  const plugin = path.join(root, "opencode-plugin");
  for (const [file, text] of Object.entries({
    "index.mjs": "export default {};\n",
    "servers/mcp-proxy.mjs": "export {};\n",
    "scripts/ov-memory-doctor.mjs": "\n",
    "wrappers/openviking.js": 'export { OpenVikingPlugin, default } from "./openviking/index.mjs"\n',
    "node_modules/dep/index.js": "\n",
    ".git/HEAD": "\n",
  })) {
    mkdirSync(path.dirname(path.join(plugin, file)), { recursive: true });
    writeFileSync(path.join(plugin, file), text);
  }
  return plugin;
}

function setup(t, { withCli = true, sourceMode = "archive", platformOs } = {}) {
  const parent = mkdtempSync(path.join(tmpdir(), "ov-opencode-"));
  t.after(() => rmSync(parent, { recursive: true, force: true }));
  const home = path.join(parent, "Jane O'Doe 张三");
  const bundle = path.join(parent, "bundle");
  mkdirSync(home);
  const pluginSource = fakeBundle(bundle);
  if (withCli) fakeCli(path.join(home, "bin"), "opencode");
  const out = [];
  const io = { stdout: { write: (s) => out.push(s) }, stderr: { write: (s) => out.push(s) }, color: false };
  const platform = createPlatform({
    os: platformOs,
    env: { HOME: home, USERPROFILE: home, PATH: `${path.join(home, "bin")}:${path.dirname(process.execPath)}:/usr/bin:/bin` },
  });
  // Like the real bundle, ensure() refuses in plan mode.
  const ensure = async () => {
    if (!ctx.confirmed) throw new WriteBeforeConfirmError("download", bundle);
    return bundle;
  };
  const ctx = createContext({
    platform, io, state: { sourceMode }, now: () => new Date(2026, 11, 4, 9, 8, 7),
    bundle: { mode: sourceMode, root: bundle, plannedRoot: bundle, ensure },
  });
  const sel = { id: "opencode", publicId: "opencode", spec: SPEC, bin: null, label: "OpenCode", paths: resolveHarnessPaths(platform, SPEC) };
  const synced = [];
  const host = createOpencodeHost({ syncSharedRuntime: async (c) => { synced.push(c); return true; } });
  return { home, ctx, sel, host, out, pluginSource, synced };
}

test("archive install copies the plugin without dependencies, writes the wrapper and the MCP fallback", POSIX_FAKE_CLIS, async (t) => {
  const { ctx, sel, host, home, synced } = setup(t);
  await assert.rejects(host.install(ctx, sel), WriteBeforeConfirmError);
  assert.equal(existsSync(path.join(home, ".config")), false, "nothing written before confirm");
  ctx.confirm();
  assert.deepEqual(await host.install(ctx, sel), { status: "done" });
  assert.equal(synced.length, 1);
  const configDir = path.join(home, ".config", "opencode");
  assert.deepEqual(readdirSync(configDir).sort(), ["opencode.json", "opencode.json.bak.20261204-090807", "plugins"]);
  assert.deepEqual(readdirSync(path.join(configDir, "plugins")).sort(), ["openviking", "openviking.js"]);
  assert.deepEqual(readdirSync(path.join(configDir, "plugins", "openviking")).sort(), ["index.mjs", "scripts", "servers", "wrappers"]);
  const config = JSON.parse(readFileSync(path.join(configDir, "opencode.json"), "utf8"));
  assert.deepEqual(config.mcp.openviking, {
    type: "local", command: ["node", path.join(configDir, "plugins", "openviking", "servers", "mcp-proxy.mjs")], enabled: true, timeout: 15000,
  });
  assert.equal(readFileSync(path.join(configDir, "opencode.json.bak.20261204-090807"), "utf8"), "{\n}\n");
  assert.deepEqual(await host.validate(ctx, sel), { level: "ok", agentFatal: false, problems: [] });

  // Re-running replaces the tree and leaves no staging directory behind.
  writeFileSync(path.join(configDir, "plugins", "openviking", "stale.txt"), "old");
  assert.deepEqual(await host.install(ctx, sel), { status: "done" });
  assert.equal(existsSync(path.join(configDir, "plugins", "openviking", "stale.txt")), false);
  assert.deepEqual(readdirSync(configDir).filter((name) => name.startsWith(".")), []);
});

test("the config edit is the one jsonc-edit.mjs's own CLI makes (install.sh:3541)", POSIX_FAKE_CLIS, async (t) => {
  const { ctx, sel, host, home } = setup(t);
  ctx.confirm();
  const configDir = path.join(home, ".config", "opencode");
  mkdirSync(configDir, { recursive: true });
  const original = "{\n  // keep me\n  \"plugin\": [\"@openviking/opencode-plugin@1\", \"other\"],\n  \"mcp\": {},\n}\n";
  writeFileSync(path.join(configDir, "opencode.jsonc"), original);
  await host.install(ctx, sel);
  const expected = path.join(home, "expected.jsonc");
  writeFileSync(expected, original);
  const proxy = path.join(configDir, "plugins", "openviking", "servers", "mcp-proxy.mjs");
  assert.equal(spawnSync(process.execPath, [JSONC_EDIT, expected, "", proxy]).status, 0);
  assert.equal(readFileSync(path.join(configDir, "opencode.jsonc"), "utf8"), readFileSync(expected, "utf8"));
});

test("dev mode links the checkout instead of copying it", POSIX_FAKE_CLIS, async (t) => {
  const { ctx, sel, host, pluginSource } = setup(t, { sourceMode: "dev" });
  ctx.confirm();
  assert.deepEqual(await host.install(ctx, sel), { status: "done" });
  assert.ok(lstatSync(sel.paths.plugin).isSymbolicLink());
  assert.equal(readlinkSync(sel.paths.plugin), pluginSource);
});

test("without the opencode CLI the step is skipped and listed as not done", async (t) => {
  const { ctx, sel, host, home } = setup(t, { withCli: false });
  ctx.confirm();
  const plan = [];
  host.plan({ ...ctx, plan: (entry) => plan.push(entry) }, sel);
  assert.deepEqual(plan, []);
  assert.deepEqual(await host.install(ctx, sel), { status: "skipped" });
  assert.equal(ctx.records.notDone.length, 1);
  assert.equal(existsSync(path.join(home, ".config")), false);
  assert.equal(host.nextSteps(ctx, sel), null);
});

test("the config file follows install.sh's choice", (t) => {
  const { ctx, sel } = setup(t);
  const { configJson, configJsonc } = sel.paths;
  mkdirSync(path.dirname(configJson), { recursive: true });
  assert.equal(opencodeConfigFile(ctx, sel.paths), configJson);
  writeFileSync(configJsonc, "{}");
  assert.equal(opencodeConfigFile(ctx, sel.paths), configJsonc);
  writeFileSync(configJson, "{}");
  assert.equal(opencodeConfigFile(ctx, sel.paths), configJson);
  writeFileSync(configJsonc, "{\"plugin\": []}");
  assert.equal(opencodeConfigFile(ctx, sel.paths), configJsonc);
});

// ---- shared helpers ----

const WIN_HOME = "C:\\Users\\Jane O'Doe 张三";
function winContext({ confirmed = true, lang = "en" } = {}) {
  const platform = createPlatform({
    os: "win32",
    env: { USERPROFILE: WIN_HOME, PATH: "C:\\tools", PATHEXT: ".EXE;.CMD" },
    probe: memoryProbe({ files: ["C:\\tools\\opencode.cmd"], caseInsensitive: true, pathFlavour: path.win32 }),
  });
  const ctx = createContext({ platform, lang, io: quiet });
  if (confirmed) ctx.confirm();
  return ctx;
}

function busyFs(failOn) {
  const calls = [];
  const fsImpl = {
    rmSync: (target) => calls.push(["rm", target]),
    mkdirSync: () => {},
    existsSync: () => true,
    renameSync: (from, to) => {
      calls.push(["rename", from, to]);
      if (from === failOn) throw Object.assign(new Error(`EBUSY: resource busy or locked, rename '${from}'`), { code: "EBUSY" });
    },
  };
  return { fsImpl, calls };
}

test("replaceDir: a held win32 directory is a BusyDirectoryError and nothing was changed", () => {
  const ctx = winContext();
  const dest = `${WIN_HOME}\\.config\\opencode\\plugins\\openviking`;
  const { fsImpl, calls } = busyFs(dest);
  assert.throws(() => replaceDir(ctx, "C:\\staged", dest, { aside: "C:\\aside", fsImpl }), (error) => error instanceof BusyDirectoryError && error.dir === dest);
  // Only the (absent) aside was cleared and the rename refused; the plugin was never deleted.
  assert.deepEqual(calls.filter(([op]) => op === "rm"), [["rm", "C:\\aside"]]);
  assert.equal(calls.filter(([op]) => op === "rename").every(([, from]) => from === dest), true);
});

test("dev mode: a held plugin directory is reported busy and nothing in it is deleted", () => {
  const ctx = winContext();
  const dest = `${WIN_HOME}\\.config\\opencode\\plugins\\openviking`;
  const { fsImpl, calls } = busyFs(dest);
  fsImpl.symlinkSync = (...args) => calls.push(["link", ...args]);
  assert.throws(() => linkPluginDir(ctx, "D:\\src\\opencode", dest, { aside: "C:\\aside", fsImpl }),
    (error) => error instanceof BusyDirectoryError && error.dir === dest);
  assert.deepEqual(calls.filter(([op]) => op === "rm" || op === "link"), [["rm", "C:\\aside"]]);
  assert.equal(quitAndRerun(ctx, "OpenCode", dest), "OpenCode is using ~\\.config\\opencode\\plugins\\openviking. Quit OpenCode and run the installer again.");
});

test("replaceDir: when the new tree cannot move in, the old one comes back", () => {
  const ctx = winContext();
  const { fsImpl, calls } = busyFs("C:\\staged");
  assert.throws(() => replaceDir(ctx, "C:\\staged", "C:\\dest", { aside: "C:\\aside", fsImpl }), BusyDirectoryError);
  assert.deepEqual(calls.at(-1), ["rename", "C:\\aside", "C:\\dest"]);
});

test("replaceDir/removeDir refuse before confirm and work on a real tree", (t) => {
  assert.throws(() => replaceDir(winContext({ confirmed: false }), "a", "b", { aside: "c" }), WriteBeforeConfirmError);
  const dir = mkdtempSync(path.join(tmpdir(), "ov-replace-"));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  const ctx = createContext({ platform: createPlatform({ env: { HOME: dir } }), io: quiet });
  ctx.confirm();
  const dest = path.join(dir, "dest");
  const staged = path.join(dir, "staged");
  mkdirSync(staged);
  writeFileSync(path.join(staged, "new"), "1");
  assert.equal(replaceDir(ctx, staged, dest, { aside: path.join(dir, "aside") }), null);
  mkdirSync(staged);
  writeFileSync(path.join(staged, "newer"), "2");
  replaceDir(ctx, staged, dest, { aside: path.join(dir, "aside") });
  assert.deepEqual(readdirSync(dir), ["dest"]);
  assert.deepEqual(readdirSync(dest), ["newer"]);
  assert.equal(removeDir(ctx, dest, { aside: path.join(dir, "gone") }), true);
  assert.equal(removeDir(ctx, dest, { aside: path.join(dir, "gone") }), false);
  assert.deepEqual(readdirSync(dir), []);
});

test("user-facing commands: PowerShell and quoted paths on win32, ~ paths and curl on POSIX", () => {
  const win = winContext();
  assert.equal(removeHint(win, [`${WIN_HOME}\\.pi\\agent\\extensions\\openviking`]),
    `Remove-Item -Recurse -Force "$env:USERPROFILE\\.pi\\agent\\extensions\\openviking"`);
  assert.equal(nodeCommandHint(win, `${WIN_HOME}\\x.mjs`), `node "$env:USERPROFILE\\x.mjs"`);
  assert.equal(nodeCommandHint(win, "D:\\a$b\\x.mjs"), "node 'D:\\a$b\\x.mjs'");
  assert.equal(uninstallCommand(win, "antigravity"),
    "& ([scriptblock]::Create((irm https://docs.openviking.ai/dl/memory-plugin-shared/install.ps1))) --uninstall --yes --harness antigravity");

  const posix = createContext({ platform: createPlatform({ os: "linux", env: { HOME: "/home/u", OPENVIKING_INSTALL_SITE: "https://example.test/" }, probe: memoryProbe() }), io: quiet });
  assert.equal(removeHint(posix, ["/home/u/a", "/home/u/b c"]), "rm -rf ~/a ~/b c");
  assert.equal(nodeCommandHint(posix, "/home/u/x.mjs"), "node ~/x.mjs");
  assert.equal(uninstallCommand(posix, "kimicode"), "curl -fsSL https://example.test/install | bash -s -- --uninstall --yes --harness kimicode");
});

test("win32 next steps for OpenCode", () => {
  const ctx = winContext({ lang: "zh" });
  const sel = { id: "opencode", paths: resolveHarnessPaths(ctx.platform, SPEC) };
  const step = createOpencodeHost({}).nextSteps(ctx, sel);
  assert.equal(step.verify, `node "$env:USERPROFILE\\.config\\opencode\\plugins\\openviking\\scripts\\ov-memory-doctor.mjs"`);
  assert.equal(step.uninstall,
    `Remove-Item -Recurse -Force "$env:USERPROFILE\\.config\\opencode\\plugins\\openviking", "$env:USERPROFILE\\.config\\opencode\\plugins\\openviking.js"，再删除 ~\\.config\\opencode\\opencode.json 中的 mcp.openviking`);
});

// ---- win32 decisions, for a home with a space and one with a CJK name ----

const WIN_HOMES = ["C:\\Users\\Jane Doe", "C:\\Users\\张三"];
function winOpencode(home, { files = [], lang = "en" } = {}) {
  const npm = `${home}\\AppData\\Roaming\\npm`;
  const platform = createPlatform({
    os: "win32",
    env: { USERPROFILE: home, HOME: "/c/Users/msys", PATH: `C:\\Windows\\System32;${npm}`, PATHEXT: ".COM;.EXE;.BAT;.CMD" },
    probe: memoryProbe({ files: files.map((name) => `${npm}\\${name}`), caseInsensitive: true, pathFlavour: path.win32 }),
  });
  const ctx = createContext({ platform, lang, io: quiet });
  const sel = { id: "opencode", label: "OpenCode", paths: resolveHarnessPaths(platform, SPEC) };
  return { ctx, sel, platform };
}

for (const home of WIN_HOMES) {
  test(`win32 (${home}): paths sit under USERPROFILE\\.config\\opencode, as install.sh's $HOME/.config/opencode`, () => {
    const { sel } = winOpencode(home);
    const config = `${home}\\.config\\opencode`;
    assert.deepEqual(sel.paths, {
      configDir: config,
      plugin: `${config}\\plugins\\openviking`,
      wrapper: `${config}\\plugins\\openviking.js`,
      configJson: `${config}\\opencode.json`,
      configJsonc: `${config}\\opencode.jsonc`,
    });
  });

  test(`win32 (${home}): opencode.exe and npm's opencode.cmd count as the CLI, a PowerShell shim alone does not`, () => {
    for (const files of [["opencode.exe"], ["opencode.cmd"], ["opencode", "opencode.cmd", "opencode.ps1"]]) {
      const { ctx, sel } = winOpencode(home, { files });
      const plan = [];
      createOpencodeHost({}).plan({ ...ctx, plan: (entry) => plan.push(entry) }, sel);
      assert.deepEqual(plan, [{ harness: "opencode", label: "OpenCode", paths: [sel.paths.plugin, sel.paths.wrapper, sel.paths.configJson] }], files.join(","));
    }
    for (const files of [[], ["opencode.ps1"], ["opencode"]]) {
      const { ctx, sel } = winOpencode(home, { files });
      assert.equal(ctx.hasCli("opencode"), false, files.join(","));
      const plan = [];
      createOpencodeHost({}).plan({ ...ctx, plan: (entry) => plan.push(entry) }, sel);
      assert.deepEqual(plan, []);
      assert.equal(createOpencodeHost({}).nextSteps(ctx, sel), null);
    }
  });

  test(`win32 (${home}): the MCP fallback runs bare node on the proxy, forward slashes, UTF-8 without escaping`, () => {
    const { platform, sel } = winOpencode(home);
    const edit = opencodeConfigEdit(platform, path.win32.join(sel.paths.plugin, "servers", "mcp-proxy.mjs"));
    const proxy = `${home.replace(/\\/gu, "/")}/.config/opencode/plugins/openviking/servers/mcp-proxy.mjs`;
    const fresh = edit("{\n}\n");
    assert.equal(fresh.charCodeAt(0), 0x7b, "no BOM");
    assert.ok(fresh.includes(proxy), fresh);
    // bare `node`: the plugin runs inside opencode.exe, so execPath would name OpenCode.
    assert.deepEqual(JSON.parse(fresh).mcp.openviking, { type: "local", command: ["node", proxy], enabled: true, timeout: 15000 });
    assert.equal(edit(fresh), fresh, "a re-run changes nothing");
    const off = "{\n  \"mcp\": { \"openviking\": { \"type\": \"local\", \"command\": [\"x\"], \"enabled\": false } }\n}\n";
    assert.equal(edit(off), off, "a switched-off entry stays as the user left it");
  });

  test(`win32 (${home}): next steps and the busy-directory line, en and zh`, () => {
    const en = winOpencode(home, { files: ["opencode.cmd"] });
    const step = createOpencodeHost({}).nextSteps(en.ctx, en.sel);
    assert.equal(step.next, "restart OpenCode");
    assert.equal(step.verify, `node "$env:USERPROFILE\\.config\\opencode\\plugins\\openviking\\scripts\\ov-memory-doctor.mjs"`);
    assert.equal(step.uninstall,
      `Remove-Item -Recurse -Force "$env:USERPROFILE\\.config\\opencode\\plugins\\openviking", "$env:USERPROFILE\\.config\\opencode\\plugins\\openviking.js", then remove mcp.openviking from ~\\.config\\opencode\\opencode.json`);
    assert.equal(quitAndRerun(en.ctx, "OpenCode", en.sel.paths.plugin),
      "OpenCode is using ~\\.config\\opencode\\plugins\\openviking. Quit OpenCode and run the installer again.");
    const zh = winOpencode(home, { files: ["opencode.cmd"], lang: "zh" });
    assert.equal(quitAndRerun(zh.ctx, "OpenCode", zh.sel.paths.plugin),
      "OpenCode 正在使用 ~\\.config\\opencode\\plugins\\openviking。请退出 OpenCode 后重新运行本安装脚本。");
  });
}

test("dev mode links with a junction on win32 and a directory symlink elsewhere", () => {
  assert.equal(pluginLinkType(winOpencode(WIN_HOMES[0]).platform), "junction");
  assert.equal(pluginLinkType(createPlatform({ os: "linux", env: { HOME: "/home/u" }, probe: memoryProbe() })), "dir");
});
