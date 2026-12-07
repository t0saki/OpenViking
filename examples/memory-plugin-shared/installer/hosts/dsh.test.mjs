import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { mkdirSync, writeFileSync } from "node:fs";
import path from "node:path";
import test from "node:test";

import { createPlatform } from "../platform.mjs";
import { memoryProbe } from "../../testing/memory-probe.mjs";
import dsh, {
  desktopMainRunning, dshProfile, isDesktopLauncher, npmDshPath, parseInstallLocations, psLiteral, resolveDesktopCli, sourceFingerprint,
} from "./dsh.mjs";
import { WIN_HOME, linuxCtx, readCliLog, selection, win32Ctx } from "./support.test.mjs";

// Skipped on Windows: the fake CLIs here are #! scripts on a ":"-separated PATH,
// which Windows cannot start. Linux runs these; the win32 tests in this file
// drive the same step down its Windows branch.
const POSIX_FAKE_CLIS = { skip: process.platform === "win32" && "fake CLIs are #! scripts Windows cannot start" };

const PKG = "@openviking/dsh-memory-plugin";
const DESKTOP_CMD = `${WIN_HOME}\\AppData\\Local\\Programs\\DeepSeek Harness\\resources\\runtime\\cli\\bin\\dsh.cmd`;
const NPM_CMD = `${WIN_HOME}\\AppData\\Roaming\\npm\\dsh.cmd`;

function winPlatform(files, env = {}) {
  return createPlatform({
    os: "win32",
    env: { USERPROFILE: WIN_HOME, LOCALAPPDATA: `${WIN_HOME}\\AppData\\Local`, PATH: `${WIN_HOME}\\AppData\\Roaming\\npm;${path.win32.dirname(DESKTOP_CMD)}`, ...env },
    probe: memoryProbe({ files, caseInsensitive: true, pathFlavour: path.win32 }),
  });
}

test("win32: Desktop's dsh.cmd is not the npm CLI; the first dsh on PATH decides", () => {
  const both = winPlatform([NPM_CMD, DESKTOP_CMD]);
  assert.equal(isDesktopLauncher(both, DESKTOP_CMD), true);
  assert.equal(isDesktopLauncher(both, DESKTOP_CMD.toLowerCase().replace(/\\/gu, "/")), true);
  assert.equal(npmDshPath(both), NPM_CMD);
  const desktopFirst = winPlatform([NPM_CMD, DESKTOP_CMD], { PATH: `${path.win32.dirname(DESKTOP_CMD)};${WIN_HOME}\\AppData\\Roaming\\npm` });
  assert.equal(npmDshPath(desktopFirst), null);
  assert.deepEqual(dsh.detect(desktopFirst, selection(desktopFirst, "dsh").spec), { detected: false, via: null });
  assert.deepEqual(dsh.detect(desktopFirst, selection(desktopFirst, "dsh-desktop").spec).detected, true);
});

test("win32: Desktop's command from the env override, then its install location", () => {
  const custom = "D:\\Apps\\DSH\\resources\\runtime\\cli\\bin\\dsh.cmd";
  assert.equal(resolveDesktopCli(winPlatform([DESKTOP_CMD], { PATH: "" })), DESKTOP_CMD);
  assert.equal(resolveDesktopCli(winPlatform([DESKTOP_CMD, custom], { PATH: "", OPENVIKING_DSH_DESKTOP_CLI: custom })), custom);
  assert.equal(resolveDesktopCli(winPlatform([], { PATH: "" })), null);
  assert.equal(resolveDesktopCli(createPlatform({ os: "linux", env: { HOME: "/h" } })), null, "Desktop is not offered on Linux");
});

test("Win32_Process lines: only the main Desktop process counts as running", () => {
  const exe = '"C:\\Users\\J\\AppData\\Local\\Programs\\DeepSeek Harness\\DeepSeek Harness.exe"';
  const row = (pid, parent, command) => `${pid}\t${parent}\t${command}\r\n`;
  assert.equal(desktopMainRunning(row(10, 1, exe)), true);
  assert.equal(desktopMainRunning(row(10, 1, exe) + row(11, 10, `${exe} --type=renderer --lang=en`)), true);
  assert.equal(desktopMainRunning(row(11, 10, `${exe} --type=renderer --lang=en`) + row(12, 10, `${exe} --type=gpu-process`)), false);
  assert.equal(desktopMainRunning(row(20, 1, `${exe} --expose-internals host.js`)), false);
  assert.equal(desktopMainRunning(row(21, 1, `${exe} "C:\\Users\\J\\AppData\\Local\\Programs\\DeepSeek Harness\\resources\\runtime\\cli\\dsh.js" plugin ls`)), false);
  // A dsh terminal session (Desktop's dsh.cmd) and the stdio MCP proxy it started: no Desktop window.
  const cli = '"C:\\Users\\J\\AppData\\Local\\Programs\\DeepSeek Harness\\resources\\runtime\\cli\\bin\\..\\..\\..\\..\\DeepSeek Harness.exe" --expose-internals "C:\\x\\app.asar\\dsh\\cli.js"';
  const proxy = `${exe.slice(1, -1)} C:\\Users\\J\\.dsh\\profiles\\web\\node_modules\\@openviking\\dsh-memory-plugin\\servers\\mcp-proxy.mjs`;
  assert.equal(desktopMainRunning(row(30, 5, cli) + row(31, 30, proxy)), false);
  assert.equal(desktopMainRunning(row(40, 1, "")), false, "another user's process: no command line");
  assert.equal(desktopMainRunning("\r\n"), false);
});

test("the dev tarball fingerprint is install.sh's: sorted ./names, then the bytes", (t) => {
  const { home } = linuxCtx(t);
  const dir = path.join(home, "plugin");
  mkdirSync(path.join(dir, "node_modules", "x"), { recursive: true });
  mkdirSync(path.join(dir, "lib", "node_modules"), { recursive: true });
  writeFileSync(path.join(dir, "b.mjs"), "B");
  writeFileSync(path.join(dir, "A.mjs"), "A");
  writeFileSync(path.join(dir, "old.tgz"), "skip");
  writeFileSync(path.join(dir, "node_modules", "x", "i.js"), "skip");
  writeFileSync(path.join(dir, "lib", "node_modules", "kept.js"), "K");
  const names = ["./A.mjs", "./b.mjs", "./lib/node_modules/kept.js"];
  const expected = createHash("sha256").update(`${names.join("\n")}\nABK`).digest("hex").slice(0, 12);
  assert.equal(sourceFingerprint(dir, { join: path.join }), expected);
});

test("profile: --dsh-profile, else the dsh session's, else web", (t) => {
  assert.equal(dshProfile(linuxCtx(t, { options: { dshProfile: "work" } }).ctx), "work");
  assert.equal(dshProfile(linuxCtx(t, { env: { DSH_SHELL: "1", DSH_PROFILE: "dev" } }).ctx), "dev");
  assert.equal(dshProfile(linuxCtx(t, { env: { DSH_SHELL: "", DSH_PROFILE: "dev" } }).ctx), "web");
});

test("npm dsh: plugin add into the profile, validate, next steps (install.sh:1448-1465)", POSIX_FAKE_CLIS, async (t) => {
  const responses = [
    { prefix: ["plugin", "--profile", "web", "ls"], stdout: `${PKG} 1.0.1\n` },
    { prefix: ["--profile", "web", "--dump-config"], stdout: "openviking-memory-runtime: {}\n" },
    { prefix: ["plugin"] },
  ];
  const { ctx, home } = linuxCtx(t, { clis: { dsh: responses }, state: { sourceMode: "archive" }, env: { DSH_HOME: "" } });
  const sel = selection(ctx.platform, "dsh");
  dsh.plan(ctx, sel);
  assert.deepEqual(ctx.records.plan[0].commands, [`dsh plugin --profile web add ${PKG}@latest`]);
  assert.deepEqual(await dsh.install(ctx, sel), { status: "done" });
  assert.deepEqual(await dsh.validate(ctx, sel), { level: "ok", agentFatal: false, problems: [] });
  assert.deepEqual(readCliLog(home).map((entry) => entry.argv.join(" ")), [
    `plugin --profile web add ${PKG}@latest`, "plugin --profile web ls", "--profile web --dump-config",
  ]);
  const next = dsh.nextSteps(ctx, sel);
  assert.equal(next.verify, `node ~/.dsh/profiles/web/node_modules/${PKG}/scripts/ov-memory-doctor.mjs`);
  assert.equal(next.uninstall, `dsh plugin --profile web rm ${PKG}`);
});

test("no dsh CLI: Not done, nothing run", async (t) => {
  const { ctx, home } = linuxCtx(t);
  assert.deepEqual(await dsh.install(ctx, selection(ctx.platform, "dsh")), { status: "skipped" });
  assert.match(ctx.records.notDone[0], /dsh CLI not found/u);
  assert.deepEqual(readCliLog(home), []);
  assert.equal(dsh.nextSteps(ctx, selection(ctx.platform, "dsh")), null);
});

test("win32 Desktop: found, running → warned without a tty, plugin add through its dsh.cmd, tray wording", async () => {
  const manifest = `${WIN_HOME}\\.dsh\\profiles\\desktop\\package.json`;
  const main = '10\t1\t"C:\\Users\\J\\AppData\\Local\\Programs\\DeepSeek Harness\\DeepSeek Harness.exe"\r\n';
  const { ctx, calls, out } = win32Ctx({
    files: [DESKTOP_CMD, manifest, "C:\\Windows\\System32\\WindowsPowerShell\\v1.0\\powershell.exe"],
    env: { PATH: "C:\\Windows\\System32\\WindowsPowerShell\\v1.0" },
    confirmed: true,
    respond: ({ command }) => (command.endsWith("powershell.exe") ? { stdout: main } : {}),
  });
  const sel = selection(ctx.platform, "dsh-desktop");
  dsh.prepare(ctx, sel);
  dsh.plan(ctx, sel);
  assert.equal(ctx.records.plan[0].commands[0],
    `& '~\\AppData\\Local\\Programs\\DeepSeek Harness\\resources\\runtime\\cli\\bin\\dsh.cmd' plugin --profile desktop add ${PKG}@latest (DeepSeek Harness Desktop, which must be quit)`);
  assert.deepEqual(await dsh.install(ctx, sel), { status: "done" });
  assert.match(out.join(""), /Quit it from its tray icon \(closing the window only hides it\)/u);
  const query = calls.find((call) => call.command.endsWith("powershell.exe"));
  assert.ok(query.args.at(-1).startsWith("Get-CimInstance Win32_Process"));
  assert.ok(!query.args.at(-1).includes("\""), "no double quotes for Node's argument quoting to change");
  const add = ctx.records.calls.find((call) => call.argv.includes("add"));
  assert.deepEqual(add.argv, [DESKTOP_CMD, "plugin", "--profile", "desktop", "add", `${PKG}@latest`]);
  assert.equal(add.launch, "cmd", "a non-npm .cmd runs through cmd.exe /d /s /c");
  assert.equal(ctx.state.dshDesktopInstalled, true);
  const next = dsh.nextSteps(ctx, sel);
  assert.match(next.next, /from its tray icon/u);
  // WIN_HOME holds an apostrophe: doubled inside a PowerShell single-quoted literal.
  assert.equal(next.verify, `& 'C:\\Users\\Jane O''Doe 张三\\AppData\\Local\\Programs\\DeepSeek Harness\\resources\\runtime\\cli\\bin\\dsh.cmd' plugin --profile desktop ls`);
  assert.ok(!calls.some((call) => call.args.join(" ").includes("InstallLocation")), "the default location found it: no registry read");
});

test("Desktop without an initialized profile prints the Plugins page steps", async () => {
  const { ctx, out } = win32Ctx({ files: [DESKTOP_CMD], confirmed: true });
  const sel = selection(ctx.platform, "dsh-desktop");
  assert.deepEqual(await dsh.install(ctx, sel), { status: "skipped" });
  assert.match(ctx.records.notDone[0], /open it once, quit it from its tray icon and re-run this installer/u);
  assert.match(out.join(""), /Plugins → Add plugin → enter @openviking\/dsh-memory-plugin/u);
  assert.match(dsh.nextSteps(ctx, sel).next, /^open DeepSeek Harness Desktop: Plugins/u);
});

// Homes the win32 decisions are checked under: a space, and a CJK user name.
const JANE = "C:\\Users\\Jane Doe";
const CJK = "C:\\Users\\张三";
const homeEnv = (home) => ({ USERPROFILE: home, APPDATA: `${home}\\AppData\\Roaming`, LOCALAPPDATA: `${home}\\AppData\\Local` });

test("PowerShell literals: quotes doubled, nothing expands", () => {
  assert.equal(psLiteral("C:\\Users\\Jane Doe\\x.cmd"), "'C:\\Users\\Jane Doe\\x.cmd'");
  assert.equal(psLiteral("C:\\Users\\O'Brien $x `y"), "'C:\\Users\\O''Brien $x `y'");
  assert.equal(psLiteral("C:\\Users\\O\u2019Brien"), "'C:\\Users\\O\u2019\u2019Brien'");
});

test("POSIX: a dsh linked to Desktop's launcher in an .app is not the npm CLI on Linux either (install.sh:549-554)", () => {
  const launcher = "/opt/x/DeepSeek Harness.app/Contents/Resources/runtime/cli/bin/dsh";
  const linux = createPlatform({ os: "linux", env: { HOME: "/h", PATH: "/opt/x/DeepSeek Harness.app/Contents/Resources/runtime/cli/bin" }, probe: memoryProbe({ files: [launcher] }) });
  assert.equal(isDesktopLauncher(linux, launcher), true);
  assert.equal(npmDshPath(linux), null);
  assert.deepEqual(dsh.detect(linux, selection(linux, "dsh").spec), { detected: false, via: null });
});

test("win32 npm dsh (home with a space): dsh.cmd runs, paste-able lines name dsh.cmd, the doctor path is a full quoted path", async () => {
  const npmCmd = `${JANE}\\AppData\\Roaming\\npm\\dsh.cmd`;
  const { ctx, calls } = win32Ctx({
    files: [npmCmd, `${JANE}\\AppData\\Roaming\\npm\\dsh.ps1`, `${JANE}\\AppData\\Roaming\\npm\\dsh`],
    env: { ...homeEnv(JANE), PATH: `${JANE}\\AppData\\Roaming\\npm;C:\\Windows\\System32` },
    confirmed: true,
    // A .cmd runs as `cmd.exe /d /s /c <one verbatim line>`, so match on the joined, cmd-escaped arguments.
    respond: ({ args }) => (/\badd\b/u.test(args.join(" ")) ? { status: 1, stderr: "pnpm was not found\n" } : {}),
  });
  const sel = selection(ctx.platform, "dsh");
  assert.equal(npmDshPath(ctx.platform), npmCmd, "PATHEXT order, never the .ps1 or npm's sh script");
  dsh.plan(ctx, sel);
  assert.deepEqual(ctx.records.plan[0].commands, [`dsh plugin --profile web add ${PKG}@latest`]);
  assert.deepEqual(await dsh.install(ctx, sel), { status: "done" });
  assert.deepEqual(ctx.records.calls[0].argv, [npmCmd, "plugin", "--profile", "web", "add", `${PKG}@latest`]);
  assert.match(calls[0].args.join(" "), /dsh\.cmd/u);
  assert.equal(ctx.records.notDone[0], `dsh plugin add failed; run it manually: dsh.cmd plugin --profile web add ${PKG}@latest`);
  const next = dsh.nextSteps(ctx, sel);
  assert.equal(next.verify, `node '${JANE}\\.dsh\\profiles\\web\\node_modules\\@openviking\\dsh-memory-plugin\\scripts\\ov-memory-doctor.mjs'`);
  assert.equal(next.uninstall, `dsh.cmd plugin --profile web rm ${PKG}`);
});

test("win32 DSH_HOME (any case) moves the doctor path; validation runs ls and --dump-config through dsh.cmd", async () => {
  const npmCmd = `${CJK}\\AppData\\Roaming\\npm\\dsh.cmd`;
  const { ctx } = win32Ctx({
    files: [npmCmd],
    env: { ...homeEnv(CJK), PATH: `${CJK}\\AppData\\Roaming\\npm`, dsh_home: "D:\\数据\\dsh home" },
    confirmed: true,
    respond: ({ args: list }) => {
      const args = list.join(" ");
      if (/\bls\b/u.test(args)) return { stdout: `${PKG}@latest\n` };
      if (args.includes("--dump-config")) return { stdout: "openviking-memory-runtime: {}\n" };
      return {};
    },
  });
  const sel = selection(ctx.platform, "dsh");
  assert.deepEqual(await dsh.validate(ctx, sel), { level: "ok", agentFatal: false, problems: [] });
  assert.deepEqual(ctx.records.calls.map((call) => call.argv), [
    [npmCmd, "plugin", "--profile", "web", "ls"], [npmCmd, "--profile", "web", "--dump-config"],
  ]);
  assert.equal(dsh.nextSteps(ctx, sel).verify,
    "node 'D:\\数据\\dsh home\\profiles\\web\\node_modules\\@openviking\\dsh-memory-plugin\\scripts\\ov-memory-doctor.mjs'");
});

test("win32 Desktop installed elsewhere (CJK user): found from HKCU InstallLocation after the default location misses", async () => {
  const installDir = "D:\\应用\\DeepSeek Harness";
  const cli = `${installDir}\\resources\\runtime\\cli\\bin\\dsh.cmd`;
  const powershell = "C:\\Windows\\System32\\WindowsPowerShell\\v1.0\\powershell.exe";
  const manifest = `${CJK}\\.dsh\\profiles\\desktop\\package.json`;
  const { ctx, calls } = win32Ctx({
    files: [cli, powershell, manifest],
    env: { ...homeEnv(CJK), PATH: "C:\\Windows\\System32\\WindowsPowerShell\\v1.0" },
    respond: ({ args }) => (args.at(-1).includes("InstallLocation")
      ? { stdout: `\uFEFFC:\\Program Files\\Other\r\n${installDir}\r\n\r\n` }
      : {}),
  });
  const sel = selection(ctx.platform, "dsh-desktop");
  await dsh.prepare(ctx, sel);
  const query = calls.find((call) => call.args.at(-1).includes("InstallLocation")).args.at(-1);
  assert.ok(query.includes("HKCU:\\Software\\Microsoft\\Windows\\CurrentVersion\\Uninstall\\*"));
  assert.ok(query.startsWith("[Console]::OutputEncoding = [Text.Encoding]::UTF8;"), "CJK paths arrive as UTF-8");
  assert.ok(!query.includes("\""), "no double quotes for Node's argument quoting to change");
  assert.equal(ctx.state.dshDesktopCli, cli);
  dsh.plan(ctx, sel);
  assert.equal(ctx.records.plan[0].commands[0],
    `& '${cli}' plugin --profile desktop add ${PKG}@latest (DeepSeek Harness Desktop, which must be quit)`);
});

test("win32 InstallLocation output: BOM, CRLF, quotes and blank lines are dropped", () => {
  assert.deepEqual(parseInstallLocations('\uFEFF"D:\\A B"\r\nC:\\x\r\n\r\n'), ["D:\\A B", "C:\\x"]);
  assert.deepEqual(parseInstallLocations(""), []);
});

test("win32 Desktop not found: the not-done line names DeepSeek Harness and the override; the Plugins page steps follow", async () => {
  const { ctx, out } = win32Ctx({ env: { ...homeEnv(JANE), PATH: "" }, confirmed: true });
  const sel = selection(ctx.platform, "dsh-desktop");
  await dsh.prepare(ctx, sel);
  dsh.plan(ctx, sel);
  assert.match(ctx.records.plan[0].commands[0], /^DeepSeek Harness Desktop: nothing; the steps for its Plugins page are printed$/u);
  assert.deepEqual(await dsh.install(ctx, sel), { status: "skipped" });
  assert.equal(ctx.records.notDone[0], "The dsh command inside DeepSeek Harness was not found (set OPENVIKING_DSH_DESKTOP_CLI to it).");
  assert.match(out.join(""), /Plugins → Add plugin → enter @openviking\/dsh-memory-plugin/u);
});

test("win32 Desktop plugin add fails: its output is shown and the manual line is a PowerShell command (zh)", async () => {
  const cli = `${CJK}\\AppData\\Local\\Programs\\DeepSeek Harness\\resources\\runtime\\cli\\bin\\dsh.cmd`;
  const { ctx, out } = win32Ctx({
    files: [cli, `${CJK}\\.dsh\\profiles\\desktop\\package.json`],
    env: { ...homeEnv(CJK), PATH: "" },
    confirmed: true,
    lang: "zh",
    respond: () => ({ status: 1, stderr: "ERR_PNPM_FETCH_404\n" }),
  });
  const sel = selection(ctx.platform, "dsh-desktop");
  await dsh.prepare(ctx, sel);
  assert.deepEqual(await dsh.install(ctx, sel), { status: "failed" });
  assert.match(out.join(""), /ERR_PNPM_FETCH_404/u);
  assert.equal(ctx.records.notDone.at(-1), `退出 Desktop 后手动执行： & '${cli}' plugin --profile desktop add ${PKG}@latest`);
  assert.equal(ctx.state.dshDesktopInstalled, undefined);
});

test("win32 Desktop still running after the user was asked to quit it: not changed, tray wording", async () => {
  const cli = `${JANE}\\AppData\\Local\\Programs\\DeepSeek Harness\\resources\\runtime\\cli\\bin\\dsh.cmd`;
  const powershell = "C:\\Windows\\System32\\WindowsPowerShell\\v1.0\\powershell.exe";
  const asked = [];
  const { ctx, calls } = win32Ctx({
    files: [cli, powershell, `${JANE}\\.dsh\\profiles\\desktop\\package.json`],
    env: { ...homeEnv(JANE), PATH: "C:\\Windows\\System32\\WindowsPowerShell\\v1.0" },
    confirmed: true,
    respond: ({ command }) => (command === powershell ? { stdout: `10\t1\t"${JANE}\\AppData\\Local\\Programs\\DeepSeek Harness\\DeepSeek Harness.exe"\r\n` } : {}),
    extra: { ask: async (question) => { asked.push(question); return ""; }, sleep: async () => {} },
  });
  Object.defineProperty(ctx, "interactive", { value: true });
  const sel = { ...selection(ctx.platform, "dsh-desktop") };
  sel.spec = { ...sel.spec, quitWaitSeconds: 2 };
  assert.deepEqual(await dsh.install(ctx, sel), { status: "skipped" });
  assert.deepEqual(asked, ["Quit it from its tray icon, then press Enter: "]);
  assert.equal(ctx.records.notDone[0], "DeepSeek Harness Desktop is still running; it was not changed.");
  assert.ok(!calls.some((call) => call.command !== powershell), "dsh.cmd never ran");
});
