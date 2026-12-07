import assert from "node:assert/strict";
import { chmodSync, existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import test from "node:test";

import { harness } from "../catalog.mjs";
import { createContext } from "../context.mjs";
import { resolveHarnessPaths } from "../detect.mjs";
import { createPlatform } from "../platform.mjs";
import { memoryProbe } from "../../testing/memory-probe.mjs";
import {
  chooseCliPrefix, cliSupported, cliUninstallCommand, createCliHost, dirWritable, npmGlobalDirs, npmPrefixFrom, ovPath, passesPrefix,
} from "./cli.mjs";

// Skipped on Windows: the fake CLIs here are #! scripts on a ":"-separated PATH,
// which Windows cannot start. Linux runs these; the win32 tests in this file
// drive the same step down its Windows branch.
const POSIX_FAKE_CLIS = { skip: process.platform === "win32" && "fake CLIs are #! scripts Windows cannot start" };

const SPEC = harness("cli");
const quiet = { stdout: { write() {} }, stderr: { write() {} } };

function fakeCli(file, body) {
  mkdirSync(path.dirname(file), { recursive: true });
  writeFileSync(file, `#!${process.execPath}\n${body}\n`);
  chmodSync(file, 0o755);
}

const LOG_LINE = 'require("node:fs").appendFileSync(process.env.FAKE_LOG, JSON.stringify({ cli: require("node:path").basename(process.argv[1]), argv: process.argv.slice(2) }) + "\\n");';

/**
 * A fake npm whose `prefix -g` prints $FAKE_NPM_PREFIX and whose
 * `install -g` drops a fake ov into the prefix it was given.
 */
function setup(t, { npmPrefix, withNpm = true, ovOnPath = false } = {}) {
  const parent = mkdtempSync(path.join(tmpdir(), "ov-cli-"));
  t.after(() => rmSync(parent, { recursive: true, force: true }));
  const home = path.join(parent, "Jane O'Doe 张三");
  const bin = path.join(home, "bin");
  mkdirSync(home);
  const log = path.join(parent, "calls.log");
  writeFileSync(log, "");
  const prefix = npmPrefix ?? path.join(parent, "npm-global");
  if (withNpm) {
    fakeCli(path.join(bin, "npm"), `${LOG_LINE}
const fs = require("node:fs"); const path = require("node:path");
const argv = process.argv.slice(2);
if (argv[0] === "prefix") { process.stdout.write(process.env.FAKE_NPM_PREFIX + "\\n"); process.exit(0); }
const at = argv.indexOf("--prefix");
const target = at === -1 ? process.env.FAKE_NPM_PREFIX : argv[at + 1];
const ov = path.join(target, "bin", "ov");
fs.mkdirSync(path.dirname(ov), { recursive: true });
fs.writeFileSync(ov, "#!" + process.execPath + "\\n" + ${JSON.stringify(LOG_LINE)} + "\\nif (process.argv[2] === '--version') console.log('ov 1.2.3');\\n");
fs.chmodSync(ov, 0o755);`);
  }
  // Without npm, PATH holds only our bin: a system npm must not be found.
  const pathParts = withNpm ? [bin, path.dirname(process.execPath), "/usr/bin", "/bin"] : [bin];
  if (ovOnPath) pathParts.unshift(path.join(prefix, "bin"));
  const out = [];
  const io = { stdout: { write: (s) => out.push(s) }, stderr: { write: (s) => out.push(s) }, color: false };
  const platform = createPlatform({ env: { HOME: home, USERPROFILE: home, FAKE_LOG: log, FAKE_NPM_PREFIX: prefix, PATH: pathParts.join(":") } });
  const ctx = createContext({ platform, io, lang: "zh" });
  const sel = { id: "cli", publicId: "cli", spec: SPEC, bin: null, label: "CLI (ov)", paths: resolveHarnessPaths(platform, SPEC) };
  const calls = () => readFileSync(log, "utf8").trim().split("\n").filter(Boolean).map((line) => JSON.parse(line));
  return { home, prefix, ctx, sel, out, calls };
}

test("installs into npm's writable global prefix, sets the display language, checks ov", POSIX_FAKE_CLIS, async (t) => {
  const { ctx, sel, prefix, calls, out } = setup(t);
  mkdirSync(prefix, { recursive: true });
  const host = createCliHost();
  await host.prepare(ctx, sel);
  assert.equal(ctx.state.cliPrefix, prefix);
  host.plan(ctx, sel);
  assert.deepEqual(ctx.records.plan.map((entry) => entry.label), [
    `npm install -g @openviking/cli@latest (${path.join(prefix, "bin", "ov")})`,
    "~/.openviking/ovcli.settings.conf (CLI 显示语言：中文)",
  ]);
  ctx.confirm();
  assert.deepEqual(await host.install(ctx, sel), { status: "done" });
  assert.deepEqual(calls().map(({ cli, argv }) => [cli, ...argv]), [
    ["npm", "prefix", "-g"],
    ["npm", "install", "-g", "@openviking/cli@latest", "--ignore-scripts", "--no-audit", "--no-fund"],
    ["ov", "language", "zh-CN"],
    ["ov", "--version"],
  ]);
  assert.match(out.join(""), /CLI 已安装：.* \(ov 1\.2\.3\)/u);
  assert.match(out.join(""), /不在 PATH 中/u, "the prefix bin is not on PATH here");
  assert.deepEqual(host.nextSteps(ctx, sel), {
    harness: "cli", title: "CLI (ov)", next: "运行 ov health，它使用同一份凭据", updates: "重新运行本安装脚本", verify: null,
    uninstall: "npm uninstall -g @openviking/cli",
  });
});

test("an unwritable npm prefix falls back to ~/.local, passed as --prefix", POSIX_FAKE_CLIS, async (t) => {
  const { ctx, sel, calls, home } = setup(t, { npmPrefix: "/nonexistent-root-owned" });
  const host = createCliHost({ access: () => { throw Object.assign(new Error("EACCES"), { code: "EACCES" }); } });
  await host.prepare(ctx, sel);
  assert.equal(ctx.state.cliPrefix, path.join(home, ".local"));
  ctx.confirm();
  mkdirSync(path.join(home, ".openviking"), { recursive: true });
  writeFileSync(sel.paths.settings, "lang=en\n");
  assert.deepEqual(await host.install(ctx, sel), { status: "done" });
  assert.deepEqual(calls()[1].argv, ["install", "-g", "@openviking/cli@latest", "--ignore-scripts", "--no-audit", "--no-fund", "--prefix", path.join(home, ".local")]);
  assert.equal(calls().some(({ argv }) => argv[0] === "language"), false, "a saved display language is kept");
  assert.ok(existsSync(path.join(home, ".local", "bin", "ov")));
  assert.equal(host.nextSteps(ctx, sel).uninstall, "npm uninstall -g --prefix ~/.local @openviking/cli");
});

test("without npm the CLI is planned as skipped and listed as not done", async (t) => {
  const { ctx, sel } = setup(t, { withNpm: false });
  const host = createCliHost();
  await host.prepare(ctx, sel);
  host.plan(ctx, sel);
  assert.deepEqual(ctx.records.plan.map((entry) => entry.label), ["CLI (ov)：未找到 npm，跳过"]);
  ctx.confirm();
  assert.deepEqual(await host.install(ctx, sel), { status: "skipped" });
  assert.equal(ctx.records.notDone.length, 1);
  assert.equal(host.nextSteps(ctx, sel), null);
});

test("uninstall prints the npm command", async () => {
  const ctx = createContext({ platform: createPlatform({ os: "linux", env: { HOME: "/home/u" }, probe: memoryProbe() }), io: quiet });
  const lines = [];
  ctx.info = (message) => lines.push(message);
  assert.deepEqual(await createCliHost().uninstall(ctx), { status: "done" });
  assert.deepEqual(lines, ["The CLI is removed with: npm uninstall -g @openviking/cli"]);
});

const WIN_HOME = "C:\\Users\\Jane O'Doe 张三";
function winPlatform({ arch = "x64", dirs = [] } = {}) {
  return createPlatform({
    os: "win32", arch,
    env: {
      USERPROFILE: WIN_HOME, APPDATA: `${WIN_HOME}\\AppData\\Roaming`, LOCALAPPDATA: `${WIN_HOME}\\AppData\\Local`,
      ProgramFiles: "C:\\Program Files", SystemRoot: "C:\\Windows", PATH: "C:\\Program Files\\nodejs", PATHEXT: ".EXE;.CMD",
    },
    probe: memoryProbe({ dirs, caseInsensitive: true, pathFlavour: path.win32 }),
  });
}

test("win32 npm layout: packages in <prefix>\\node_modules, ov.cmd in the prefix itself", () => {
  const platform = winPlatform();
  const prefix = `${WIN_HOME}\\AppData\\Roaming\\npm`;
  assert.deepEqual(npmGlobalDirs(platform, prefix), [`${prefix}\\node_modules`, prefix]);
  assert.equal(ovPath(platform, prefix), `${prefix}\\ov.cmd`);
});

test("win32 writability: the profile counts as writable, Program Files does not (fs.access ignores ACLs there)", () => {
  const platform = winPlatform({ dirs: [`${WIN_HOME}\\AppData\\Roaming`, "C:\\Program Files\\nodejs", "D:\\tools\\npm"] });
  const allow = () => {};
  // %APPDATA%\npm does not exist yet: its nearest existing parent decides.
  assert.equal(dirWritable(platform, `${WIN_HOME}\\AppData\\Roaming\\npm\\node_modules`, () => { throw new Error("unused"); }), true);
  assert.equal(dirWritable(platform, "c:\\program files\\nodejs\\node_modules", allow), false);
  assert.equal(dirWritable(platform, "D:\\tools\\npm", allow), true);
  const fallback = `${WIN_HOME}\\.local`;
  assert.equal(chooseCliPrefix(platform, "C:\\Program Files\\nodejs\r\n", fallback, allow), fallback);
  assert.equal(chooseCliPrefix(platform, `${WIN_HOME}\\AppData\\Roaming\\npm\r\n`, fallback, allow), `${WIN_HOME}\\AppData\\Roaming\\npm`);
  assert.equal(chooseCliPrefix(platform, "", fallback, allow), fallback);
});

test("win32 arm64 has no CLI build: planned and recorded as skipped, nothing run", async () => {
  const platform = winPlatform({ arch: "arm64" });
  assert.equal(cliSupported(platform, SPEC), false);
  assert.equal(cliSupported(winPlatform(), SPEC), true);
  assert.equal(cliSupported(createPlatform({ os: "linux", arch: "arm64", env: { HOME: "/h" }, probe: memoryProbe() }), SPEC), true);
  const ctx = createContext({ platform, io: quiet });
  ctx.runCli = () => { throw new Error("no CLI may run"); };
  const sel = { id: "cli", spec: SPEC, paths: resolveHarnessPaths(platform, SPEC) };
  const host = createCliHost();
  await host.prepare(ctx, sel);
  host.plan(ctx, sel);
  assert.deepEqual(ctx.records.plan.map((entry) => entry.label), ["CLI (ov): skipped, no Windows on Arm build yet"]);
  ctx.confirm();
  assert.deepEqual(await host.install(ctx, sel), { status: "skipped" });
  assert.match(ctx.records.notDone[0], /Windows on Arm/u);
});

test("npm prefix output is read as install.sh's $(npm prefix -g || true) reads it", () => {
  assert.equal(npmPrefixFrom("/usr/local\n"), "/usr/local");
  assert.equal(npmPrefixFrom("C:\\Users\\Jane Doe\\AppData\\Roaming\\npm\r\n"), "C:\\Users\\Jane Doe\\AppData\\Roaming\\npm");
  assert.equal(npmPrefixFrom(undefined), "");
});

test("POSIX --prefix follows install.sh: the prefix string equal to ~/.local, nothing else", () => {
  const platform = createPlatform({ os: "linux", env: { HOME: "/home/u" }, probe: memoryProbe() });
  assert.equal(passesPrefix(platform, "/home/u/.local", "/usr\n", "/home/u/.local"), true);
  // npm's own prefix being ~/.local still gets --prefix, as the bash installer did.
  assert.equal(passesPrefix(platform, "/home/u/.local", "/home/u/.local\n", "/home/u/.local"), true);
  assert.equal(passesPrefix(platform, "/home/u/.npm-global", "/home/u/.npm-global\n", "/home/u/.local"), false);
  assert.equal(passesPrefix(platform, "/home/u/.local/", "/home/u/.local/\n", "/home/u/.local"), false, "a string compare, as in bash");
  assert.equal(cliUninstallCommand(platform, "/home/u/.local", true), "npm uninstall -g --prefix ~/.local @openviking/cli");
  assert.equal(cliUninstallCommand(platform, "/home/u/.npm-global", false), "npm uninstall -g @openviking/cli");
});

// ---------------------------------------------------------------------------
// win32, end to end through the host with a recorded runCli. Homes with a
// space and with a CJK user name; the fallback prefix is %APPDATA%\npm, the
// value requested for catalog.mjs (paths.fallbackPrefix.win32).

const WIN_SPEC = { ...SPEC, paths: { ...SPEC.paths, fallbackPrefix: { win32: "{appData}/npm", all: "{home}/.local" } } };

function winRun({ home = "C:\\Users\\Jane Doe", lang = "en", npmPrefix, npmFails = false, ovFails = false, files = [], dirs = [], extraPath = [], realpath, spec = WIN_SPEC } = {}) {
  const appData = `${home}\\AppData\\Roaming`;
  const npmDefault = `${appData}\\npm`;
  const prefix = npmPrefix ?? npmDefault;
  const nodeDir = "C:\\Program Files\\nodejs";
  const state = { files: new Set([`${nodeDir}\\node.exe`, `${nodeDir}\\npm.cmd`, ...files].map((f) => f.toLowerCase())) };
  const base = memoryProbe({ files: [`${nodeDir}\\node.exe`, `${nodeDir}\\npm.cmd`, ...files], dirs: [home, appData, `${home}\\AppData\\Local`, nodeDir, ...dirs], caseInsensitive: true, pathFlavour: path.win32 });
  // Files npm creates during the run join the probe.
  const probe = {
    ...base,
    exists: (p) => base.exists(p) || state.files.has(p.toLowerCase()),
    isFile: (p) => base.isFile(p) || state.files.has(p.toLowerCase()),
    isExecutable: (p) => base.isExecutable(p) || state.files.has(p.toLowerCase()),
    realpath: realpath || base.realpath,
  };
  const platform = createPlatform({
    os: "win32", arch: "x64", execPath: `${nodeDir}\\node.exe`,
    env: {
      USERPROFILE: home, APPDATA: appData, LOCALAPPDATA: `${home}\\AppData\\Local`, ProgramFiles: "C:\\Program Files",
      SystemRoot: "C:\\Windows", PATHEXT: ".COM;.EXE;.BAT;.CMD", PATH: [...extraPath, nodeDir, npmDefault].join(";"),
    },
    probe,
  });
  const out = [];
  const io = { stdout: { write: (s) => out.push(s) }, stderr: { write: (s) => out.push(s) }, color: false };
  const ctx = createContext({ platform, io, lang });
  const calls = [];
  ctx.runCli = async (name, args, opts = {}) => {
    calls.push({ name, args, opts });
    if (!opts.readOnly && !ctx.confirmed) throw new Error("ran before confirm");
    if (name === "npm" && args[0] === "prefix") return { status: 0, stdout: `${prefix}\r\n`, stderr: "" };
    if (name === "npm" && args[0] === "install") {
      if (npmFails) return { status: 1, stdout: "", stderr: "npm error code E404\r\n" };
      const at = args.indexOf("--prefix");
      state.files.add(`${at === -1 ? prefix : args[at + 1]}\\ov.cmd`.toLowerCase());
      return { status: 0, stdout: "added 2 packages in 3s\r\n", stderr: "" };
    }
    if (name.toLowerCase().endsWith("\\ov.cmd")) {
      if (!state.files.has(name.toLowerCase())) return { status: null, stdout: "", stderr: "", error: new Error("ENOENT") };
      if (args[0] === "--version") return ovFails ? { status: 1, stdout: "", stderr: "boom\r\n" } : { status: 0, stdout: "openviking 0.4.0\r\n", stderr: "" };
      return { status: 0, stdout: "", stderr: "" };
    }
    throw new Error(`unexpected CLI ${name} ${args.join(" ")}`);
  };
  const sel = { id: "cli", publicId: "cli", spec, bin: null, label: "CLI (ov)", paths: resolveHarnessPaths(platform, spec) };
  return { platform, ctx, sel, calls, out, home, appData, npmDefault };
}

async function runInstall(run, host = createCliHost()) {
  await host.prepare(run.ctx, run.sel);
  host.plan(run.ctx, run.sel);
  run.ctx.confirm();
  const result = await host.install(run.ctx, run.sel);
  return { host, result };
}

for (const home of ["C:\\Users\\Jane Doe", "C:\\Users\\张三"]) {
  test(`win32 fresh install into %APPDATA%\\npm (${home}): plain npm -g, ov.cmd run by path, nothing passed as --prefix`, async () => {
    const run = winRun({ home });
    const { host, result } = await runInstall(run);
    assert.deepEqual(result, { status: "done" });
    assert.equal(run.ctx.state.cliPrefix, run.npmDefault);
    assert.deepEqual(run.ctx.records.plan.map((entry) => entry.label), [
      "npm install -g @openviking/cli@latest (~\\AppData\\Roaming\\npm\\ov.cmd)",
      "~\\.openviking\\ovcli.settings.conf (CLI display language: English)",
    ]);
    const ov = `${run.npmDefault}\\ov.cmd`;
    assert.deepEqual(run.calls.map(({ name, args }) => [name, ...args]), [
      ["npm", "prefix", "-g"],
      ["npm", "install", "-g", "@openviking/cli@latest", "--ignore-scripts", "--no-audit", "--no-fund"],
      [ov, "language", "en"],
      [ov, "--version"],
    ]);
    assert.equal(run.calls[0].opts.readOnly, true, "the prefix is read before the Review");
    assert.equal(run.calls[1].opts.echo, true, "npm output reaches the terminal, as in install.sh");
    const text = run.out.join("");
    assert.ok(text.includes(`CLI installed: ${ov} (openviking 0.4.0)\n`), text);
    assert.doesNotMatch(text, /not on PATH|ov on PATH is/u, "%APPDATA%\\npm is on PATH and holds the new ov.cmd");
    assert.deepEqual(host.nextSteps(run.ctx, run.sel), {
      harness: "cli", title: "CLI (ov)", next: "run ov health, which uses the same credentials", updates: "re-run this installer",
      verify: null, uninstall: "npm uninstall -g @openviking/cli",
    });
  });
}

test("win32 zh: language zh-CN, a saved language is kept, messages in Chinese", async () => {
  const home = "C:\\Users\\张三";
  const run = winRun({ home, lang: "zh", files: [`${home}\\.openviking\\ovcli.settings.conf`] });
  const { result } = await runInstall(run);
  assert.deepEqual(result, { status: "done" });
  assert.deepEqual(run.ctx.records.plan.map((entry) => entry.label), ["npm install -g @openviking/cli@latest (~\\AppData\\Roaming\\npm\\ov.cmd)"]);
  assert.equal(run.calls.some(({ args }) => args[0] === "language"), false);
  assert.match(run.out.join(""), /CLI 已安装： C:\\Users\\张三\\AppData\\Roaming\\npm\\ov\.cmd \(openviking 0\.4\.0\)/u);
});

test("win32 npm prefix in Program Files falls back to %APPDATA%\\npm, passed as a quoted --prefix", async () => {
  const run = winRun({ npmPrefix: "C:\\Program Files\\nodejs" });
  const host = createCliHost({ access: () => {} });
  const { result } = await runInstall(run, host);
  assert.deepEqual(result, { status: "done" });
  assert.equal(run.ctx.state.cliPrefix, run.npmDefault);
  assert.deepEqual(run.calls[1].args.slice(-2), ["--prefix", run.npmDefault]);
  assert.equal(host.nextSteps(run.ctx, run.sel).uninstall, `npm uninstall -g --prefix "${run.npmDefault}" @openviking/cli`);
});

test("win32 nvm-windows: the Program Files\\nodejs junction into the profile counts as writable", async () => {
  const home = "C:\\Users\\Jane Doe";
  const target = `${home}\\AppData\\Local\\nvm\\v22.12.0`;
  const run = winRun({
    home, npmPrefix: "C:\\Program Files\\nodejs", dirs: [target],
    realpath: (p) => (p.toLowerCase().startsWith("c:\\program files\\nodejs") ? target + p.slice("C:\\Program Files\\nodejs".length) : p),
  });
  const host = createCliHost({ access: () => { throw new Error("the profile rule decides"); } });
  const { result } = await runInstall(run, host);
  assert.deepEqual(result, { status: "done" });
  assert.equal(run.ctx.state.cliPrefix, "C:\\Program Files\\nodejs");
  assert.equal(run.calls[1].args.includes("--prefix"), false);
  assert.equal(run.calls[2].name, "C:\\Program Files\\nodejs\\ov.cmd");
  assert.equal(host.nextSteps(run.ctx, run.sel).uninstall, "npm uninstall -g @openviking/cli");
});

test("win32 another ov earlier on PATH (a pip ov.exe) is named after the install", async () => {
  const home = "C:\\Users\\Jane Doe";
  const pip = `${home}\\AppData\\Local\\Programs\\Python\\Python312\\Scripts`;
  const run = winRun({ home, files: [`${pip}\\ov.exe`], extraPath: [pip] });
  const { result } = await runInstall(run);
  assert.deepEqual(result, { status: "done" });
  assert.ok(run.out.join("").includes(`ov on PATH is ${pip}\\ov.exe, not the one just installed; move ~\\AppData\\Roaming\\npm ahead in PATH or remove the other.`));
});

test("win32 prefix not on PATH is reported with its ~ form", async () => {
  const home = "C:\\Users\\Jane Doe";
  const run = winRun({ home, npmPrefix: "D:\\tools\\npm", dirs: ["D:\\tools"] });
  const { result } = await runInstall(run, createCliHost({ access: () => {} }));
  assert.deepEqual(result, { status: "done" });
  assert.ok(run.out.join("").includes("D:\\tools\\npm is not on PATH; add it to run ov."));
});

test("win32 npm install failing and ov --version failing are not done, never fatal", async () => {
  const failed = winRun({ npmFails: true });
  assert.deepEqual((await runInstall(failed)).result, { status: "skipped" });
  assert.deepEqual(failed.ctx.records.notDone, ["npm could not install the CLI. Try again later with: npm install -g @openviking/cli"]);
  const broken = winRun({ ovFails: true, lang: "zh" });
  const { host, result } = await runInstall(broken);
  assert.deepEqual(result, { status: "skipped" });
  assert.deepEqual(broken.ctx.records.notDone, [`CLI 已安装，但 ${broken.npmDefault}\\ov.cmd --version 运行失败。`]);
  assert.equal(host.nextSteps(broken.ctx, broken.sel), null);
});

test("win32 without npm: planned as skipped, not done, nothing run", async () => {
  const run = winRun();
  run.ctx.hasCli = () => false;
  const { result } = await runInstall(run);
  assert.deepEqual(result, { status: "skipped" });
  assert.deepEqual(run.calls, []);
  assert.deepEqual(run.ctx.records.plan.map((entry) => entry.label), ["CLI (ov): skipped, npm not found"]);
});
