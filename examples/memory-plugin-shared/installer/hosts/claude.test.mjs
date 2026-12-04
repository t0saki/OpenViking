import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { existsSync, mkdirSync, readFileSync, readdirSync, writeFileSync } from "node:fs";
import path from "node:path";
import test from "node:test";

import { createPlatform } from "../platform.mjs";
import claude, {
  binBasename, isOwnStatusline, marketplaceSourceFromKnown, marketplaceSourceFromList, posixStatuslineCommand,
  sameSource, statuslineLauncherSource, versionAtLeast, win32Statusline, withoutLegacyHooks,
} from "./claude.mjs";
import { WIN_HOME, linuxCtx, readCliLog, selection, win32Ctx } from "./support.test.mjs";

// Skipped on Windows: the fake CLIs here are #! scripts on a ":"-separated PATH,
// which Windows cannot start. Linux runs these; the win32 tests in this file
// drive the same step down its Windows branch.
const POSIX_FAKE_CLIS = { skip: process.platform === "win32" && "fake CLIs are #! scripts Windows cannot start" };

const ID = "openviking-memory@openviking";
const win = createPlatform({ os: "win32", env: { USERPROFILE: WIN_HOME } });
const linux = createPlatform({ os: "linux", env: { HOME: "/home/u" } });

test("versionAtLeast follows install.sh's gate (first x.y.z; none is too old)", () => {
  assert.equal(versionAtLeast("2.1.224 (Claude Code)", "2.1.224"), true);
  assert.equal(versionAtLeast("2.2.0", "2.1.224"), true);
  assert.equal(versionAtLeast("2.1.99", "2.1.224"), false);
  assert.equal(versionAtLeast("", "2.1.224"), false);
});

test("the native command is recognised by name on each OS", () => {
  assert.equal(binBasename(linux, "/usr/local/bin/claude"), "claude");
  assert.equal(binBasename(win, "C:\\Users\\x\\.local\\bin\\Claude.EXE"), "claude");
  assert.equal(binBasename(win, "claude.cmd"), "claude");
  assert.equal(binBasename(linux, "claude-internal"), "claude-internal");
});

test("marketplace sources parse from list --json and known_marketplaces.json", () => {
  assert.equal(marketplaceSourceFromList('[{"name":"openviking","url":"https://x/m.json"}]', "openviking"), "https://x/m.json");
  assert.equal(marketplaceSourceFromList('{"marketplaces":[{"name":"openviking","path":"/b"}]}', "openviking"), "/b");
  assert.equal(marketplaceSourceFromList("not json", "openviking"), "");
  assert.equal(marketplaceSourceFromKnown('{"openviking":{"source":{"source":"url","url":"https://x"}}}', "openviking"), "https://x");
});

test("win32 compares a local marketplace as Windows paths; URLs stay exact", () => {
  const dir = `${WIN_HOME}\\.openviking\\memory-plugin-marketplace`;
  assert.equal(sameSource(win, `\\\\?\\${dir.toUpperCase()}`, dir), true);
  assert.equal(sameSource(win, dir.replace(/\\/gu, "/"), dir), true);
  const share = "\\\\srv\\home\\.openviking\\memory-plugin-marketplace";
  assert.equal(sameSource(win, `\\\\?\\UNC\\${share.slice(2)}`, share), true);
  assert.equal(sameSource(win, "https://A/m.json", "https://a/m.json"), false);
  assert.equal(sameSource(linux, "/a/B", "/a/b"), false);
});

test("status line: POSIX keeps install.sh's node -e; win32 starts the launcher under the OpenViking home", () => {
  const posix = posixStatuslineCommand(ID);
  assert.ok(posix.startsWith("node -e 'const fs=require(\"fs\")"));
  assert.ok(posix.endsWith("' 'openviking-memory@openviking'"));
  const line = win32Statusline(`${WIN_HOME}\\.openviking`, ID);
  assert.equal(line.command, "node \"C:/Users/Jane O'Doe 张三/.openviking/agent-integrations/claude-code/statusline-launch.mjs\"");
  assert.equal(line.launcher.path, `${WIN_HOME}\\.openviking\\agent-integrations\\claude-code\\statusline-launch.mjs`);
  assert.equal(line.launcher.content, statuslineLauncherSource(ID));
  // Expanded inside double quotes by PowerShell or Git Bash, or read as a quote by PowerShell.
  for (const bad of ["C:\\ov$home", "C:\\ov`x", "C:\\ov\u201Cx", "C:\\ov\u201Dx", "C:\\ov\u201Ex"]) {
    assert.equal(win32Statusline(bad, ID), null, bad);
  }
});

test("status line ownership: POSIX is install.sh is_own_statusline exactly; win32 adds the launcher form", () => {
  const legacy = 'node "/home/u/.openviking/claude-code-memory-plugin/scripts/statusline.mjs"';
  const launcher = "node \"C:/Users/Jane Doe/.openviking/agent-integrations/claude-code/statusline-launch.mjs\"";
  for (const windows of [false, true]) {
    assert.equal(isOwnStatusline(legacy, { windows }), true);
    assert.equal(isOwnStatusline('node "/x/.openviking/a/b/claude-code-memory-plugin/scripts/statusline.mjs"', { windows }), true);
    assert.equal(isOwnStatusline(`${legacy} | node "x"`, { windows }), false);
    assert.equal(isOwnStatusline(`${legacy}; echo hi`, { windows }), false);
    assert.equal(isOwnStatusline('node "/home/u/claude-code-memory-plugin/scripts/statusline.mjs"', { windows }), false);
    assert.equal(isOwnStatusline("ccstatusline", { windows }), false);
    assert.equal(isOwnStatusline("", { windows }), false);
    assert.equal(isOwnStatusline(undefined, { windows }), false);
    // Today's POSIX command is caught by the exact comparison before this check, as in install.sh
    // (on win32 chooseStatusline compares it too; see the no-tty test below).
    assert.equal(isOwnStatusline(posixStatuslineCommand(ID), { windows }), false);
  }
  assert.equal(isOwnStatusline(launcher, { windows: false }), false, "install.sh does not know the launcher");
  assert.equal(isOwnStatusline(launcher, { windows: true }), true);
  assert.equal(isOwnStatusline('node "D:\\ctx\\agent-integrations\\claude-code\\statusline-launch.mjs"', { windows: true }), true);
  assert.equal(isOwnStatusline("node \"C:/张三/.openviking/agent-integrations/claude-code/statusline-launch.mjs\"", { windows: true }), true);
  assert.equal(isOwnStatusline(`${launcher} | Out-Null`, { windows: true }), false);
  assert.equal(isOwnStatusline('node "C:/x/agent-integrations/claude-code/my-statusline.mjs"', { windows: true }), false);
});

test("the launcher file parses and prints nothing when no plugin is installed", (t) => {
  const { home } = linuxCtx(t);
  const file = path.join(home, "statusline-launch.mjs");
  writeFileSync(file, statuslineLauncherSource(ID));
  execFileSync(process.execPath, ["--check", file]);
  const out = execFileSync(process.execPath, [file], { env: { ...process.env, CLAUDE_CONFIG_DIR: path.join(home, "none") }, input: "{}" });
  assert.equal(String(out), "");
});

test("legacy hooks are dropped from settings, other hooks kept", () => {
  const settings = { hooks: { Stop: [{ hooks: [{ command: "node /x/claude-code-memory-plugin/scripts/stop.mjs" }] }, { hooks: [{ command: "mine" }] }], Start: [{ hooks: [{ command: "/claude-code-memory-plugin/scripts/s" }] }] } };
  assert.deepEqual(withoutLegacyHooks(settings), { hooks: { Stop: [{ hooks: [{ command: "mine" }] }] } });
});

const CLAUDE_URL = "https://docs.openviking.ai/dl/plugins/claude/marketplace.json";

test("native claude, archive mode: URL marketplace, plugin install, auto-update, status line (install.sh:2513-2547)", POSIX_FAKE_CLIS, async (t) => {
  const responses = [
    { prefix: ["plugin", "--help"] },
    { prefix: ["--version"], stdout: "2.1.300 (Claude Code)\n" },
    { prefix: ["plugin", "marketplace", "list", "--json"], stdout: "[]\n" },
    { prefix: ["plugin", "list"], stdout: "" },
  ];
  const { ctx, home } = linuxCtx(t, {
    clis: { claude: responses },
    state: { sourceMode: "archive", claudeMarketplaceUrl: CLAUDE_URL },
    options: { statusline: "yes" },
    env: { CLAUDE_CONFIG_DIR: "" },
    confirmed: false,
  });
  const sel = selection(ctx.platform, "claude", { bin: "claude" });
  await claude.prepare(ctx, sel);
  await claude.plan(ctx, sel);
  assert.deepEqual(ctx.records.plan[0].commands, [
    `claude plugin marketplace add/update ${CLAUDE_URL} (fallback: ${ctx.platform.shortPath(ctx.bundle.plannedRoot)})`,
    `claude plugin install/update ${ID}`,
    "~/.claude/settings.json (marketplace auto-update, statusline)",
  ]);
  assert.deepEqual(readdirSync(home), ["bin", "cli.log"], "nothing written before confirm");
  ctx.confirm();
  assert.deepEqual(await claude.install(ctx, sel), { status: "done" });
  const settings = JSON.parse(readFileSync(path.join(home, ".claude", "settings.json"), "utf8"));
  assert.deepEqual(settings.extraKnownMarketplaces.openviking, { source: { source: "url", url: CLAUDE_URL }, autoUpdate: true });
  assert.deepEqual(settings.statusLine, { type: "command", command: posixStatuslineCommand(ID), padding: 0 });
  assert.ok(existsSync(path.join(home, ".claude", "settings.json.bak.20261204-090807")));
  const installCalls = readCliLog(home).map((entry) => entry.argv.join(" "));
  // After the plan's probes: install's --help, legacy probes, version gate, source, add, install, enable.
  assert.deepEqual(installCalls.slice(installCalls.lastIndexOf("plugin --help")), [
    "plugin --help",
    "plugin marketplace list",
    "plugin list",
    "--version",
    "plugin marketplace list --json",
    `plugin marketplace add ${CLAUDE_URL}`,
    "plugin list",
    `plugin install ${ID}`,
    `plugin enable ${ID}`,
  ]);
  assert.deepEqual(ctx.state.claudeUrlBins, ["claude"]);
  const next = await claude.nextSteps(ctx, sel);
  assert.equal(next.uninstall, `claude plugin uninstall ${ID} && claude plugin marketplace remove openviking`);
  assert.match(next.updates, /^automatic/u);
});

test("dev mode registers the bundle directory; a failing add is fatal", POSIX_FAKE_CLIS, async (t) => {
  const responses = [
    { prefix: ["plugin", "--help"] },
    { prefix: ["plugin", "marketplace", "list", "--json"], stdout: "[]" },
    { prefix: ["plugin", "marketplace", "add"], exit: 1, stderr: "boom" },
  ];
  const { ctx, home } = linuxCtx(t, { clis: { claude: responses } });
  const sel = selection(ctx.platform, "claude", { bin: "claude" });
  assert.deepEqual(await claude.install(ctx, sel), { status: "failed", fatal: true });
  assert.ok(readCliLog(home).some((entry) => entry.argv.join(" ") === `plugin marketplace add ${ctx.bundle.root}`));
});

test("a missing command or one without `plugin` is skipped with a Not done line", POSIX_FAKE_CLIS, async (t) => {
  const { ctx } = linuxCtx(t, { clis: { "claude-old": [{ prefix: ["plugin"], exit: 1 }] } });
  assert.deepEqual(await claude.install(ctx, selection(ctx.platform, "claude", { bin: "claude-missing" })), { status: "skipped" });
  assert.deepEqual(await claude.install(ctx, selection(ctx.platform, "claude", { bin: "claude-old" })), { status: "skipped" });
  assert.equal(ctx.records.notDone.length, 2);
  assert.match(ctx.records.notDone[1], /has no 'plugin' command/u);
});

test("win32: claude.exe from the native installer location, launcher in the plan, ; between commands", async () => {
  const exe = `${WIN_HOME}\\.local\\bin\\claude.exe`;
  const { ctx, calls } = win32Ctx({
    files: [exe],
    state: { claudeMarketplaceUrl: CLAUDE_URL },
    options: { statusline: "yes" },
    respond: ({ args }) => (args[0] === "--version" ? { stdout: "2.1.336 (Claude Code)" } : args.includes("--json") ? { stdout: "[]" } : {}),
  });
  const sel = selection(ctx.platform, "claude", { bin: "claude" });
  await claude.prepare(ctx, sel);
  assert.deepEqual(ctx.state.claudeStatusline, { decided: true, write: true, refreshLauncher: false });
  await claude.plan(ctx, sel);
  assert.ok(calls.every((call) => call.command === exe), "started directly, no shell");
  assert.ok(calls.every((call) => call.options.shell === false));
  const lines = ctx.records.plan[0].commands;
  assert.equal(lines.at(-1), "~\\.openviking\\agent-integrations\\claude-code\\statusline-launch.mjs (statusline launcher)");
  assert.equal(lines.at(-2), "~\\.claude\\settings.json (marketplace auto-update, statusline)");
  assert.deepEqual(claude.registrations(ctx, sel), [{
    host: "claude", client: "claude-code", role: "statusline", event: "", form: "claude-shell",
    command: "node \"C:/Users/Jane O'Doe 张三/.openviking/agent-integrations/claude-code/statusline-launch.mjs\"",
  }]);
  // claude.exe is off PATH, so the uninstall line calls it by path.
  const next = await claude.nextSteps(ctx, sel);
  const quoted = "& 'C:\\Users\\Jane O''Doe 张三\\.local\\bin\\claude.exe'";
  assert.equal(next.uninstall, `${quoted} plugin uninstall ${ID}; ${quoted} plugin marketplace remove openviking`);
});

test("win32: a Claude-format CLI given as a path with a space is called with & and single quotes", async () => {
  const exe = "C:\\Program Files\\Acme\\x.exe";
  const { ctx } = win32Ctx({ files: [exe] });
  const next = await claude.nextSteps(ctx, selection(ctx.platform, "claude", { bin: exe }));
  const quoted = "& 'C:\\Program Files\\Acme\\x.exe'";
  assert.equal(next.uninstall, `${quoted} plugin uninstall ${ID}; ${quoted} plugin marketplace remove openviking`);
});

test("win32: an OpenViking home with $ in it skips the status line instead of writing a broken one", async () => {
  const exe = `${WIN_HOME}\\.local\\bin\\claude.exe`;
  const { ctx, out } = win32Ctx({ files: [exe], env: { OPENVIKING_HOME: "C:\\ov$home" }, options: { statusline: "yes" } });
  const sel = selection(ctx.platform, "claude", { bin: "claude" });
  await claude.prepare(ctx, sel);
  assert.equal(ctx.state.claudeStatusline.write, false);
  assert.match(out.join(""), /status line is skipped/u);
});

test("no tty: an existing foreign status line is left alone; ours from an older installer is repointed", POSIX_FAKE_CLIS, async (t) => {
  const responses = [{ prefix: ["plugin", "--help"] }];
  const { ctx, home } = linuxCtx(t, { clis: { claude: responses }, confirmed: false });
  mkdirSync(path.join(home, ".claude"), { recursive: true });
  writeFileSync(path.join(home, ".claude", "settings.json"), JSON.stringify({ statusLine: { command: "ccstatusline" } }));
  const sel = selection(ctx.platform, "claude", { bin: "claude" });
  await claude.prepare(ctx, sel);
  assert.equal(ctx.state.claudeStatusline.write, false);

  const second = linuxCtx(t, { clis: { claude: responses }, confirmed: false });
  mkdirSync(path.join(second.home, ".claude"), { recursive: true });
  const legacy = `node "${second.home}/.openviking/claude-code-memory-plugin/scripts/statusline.mjs"`;
  writeFileSync(path.join(second.home, ".claude", "settings.json"), JSON.stringify({ statusLine: { command: legacy } }));
  await claude.prepare(second.ctx, selection(second.ctx.platform, "claude", { bin: "claude" }));
  assert.equal(second.ctx.state.claudeStatusline.write, true);
});

// ---------------------------------------------------------------------------
// win32 decisions, with injected win32 platforms.

const JANE = "C:\\Users\\Jane Doe";
const CJK = "C:\\Users\\张三";

/** In-memory files for a win32 context: Windows paths compare case-insensitively. */
function memoryFiles(seed = {}) {
  const files = new Map(Object.entries(seed).map(([file, text]) => [file.toLowerCase(), { file, text }]));
  const read = (file) => files.get(file.toLowerCase())?.text ?? null;
  const write = (file, text) => {
    if (read(file) === text) return false;
    files.set(file.toLowerCase(), { file, text });
    return true;
  };
  return {
    files,
    read,
    extra: {
      readText: read,
      writeText: write,
      writeJson: (file, value) => write(file, `${JSON.stringify(value, null, 2)}\n`),
      exists: (file) => files.has(file.toLowerCase()),
      mkdir: () => {},
      backup: (file) => {
        if (read(file) === null) return null;
        write(`${file}.bak.20261204-090807`, read(file));
        return `${file}.bak.20261204-090807`;
      },
    },
  };
}

function claudeWin({ home = JANE, seed = {}, env = {}, options = {}, version = "2.1.336 (Claude Code)", where = "native", confirmed = false } = {}) {
  // The native installer's claude.exe (https://code.claude.com/docs/en/setup), or npm's claude.cmd under %APPDATA%\npm.
  const exe = where === "native" ? `${home}\\.local\\bin\\claude.exe` : `${home}\\AppData\\Roaming\\npm\\claude.cmd`;
  const mem = memoryFiles(seed);
  const { ctx, calls, out, platform } = win32Ctx({
    files: [exe],
    env: { USERPROFILE: home, APPDATA: `${home}\\AppData\\Roaming`, LOCALAPPDATA: `${home}\\AppData\\Local`, PATH: `C:\\Program Files\\nodejs;${home}\\AppData\\Roaming\\npm;C:\\Windows\\System32`, ...env },
    state: { claudeMarketplaceUrl: CLAUDE_URL },
    options,
    confirmed,
    respond: ({ args }) => {
      const argv = args.slice(args.indexOf("plugin") >= 0 ? args.indexOf("plugin") : args.indexOf("--version"));
      if (argv[0] === "--version") return { stdout: `${version}\n` };
      if (argv.includes("--json")) return { stdout: "[]\n" };
      return {};
    },
    extra: mem.extra,
  });
  return { ctx, calls, out, platform, exe, mem, sel: selection(platform, "claude", { bin: "claude" }) };
}

for (const home of [JANE, CJK]) {
  test(`win32 (${home}): native claude.exe, URL marketplace, settings and launcher under the profile`, async () => {
    const { ctx, calls, exe, mem, sel } = claudeWin({ home, options: { statusline: "yes" } });
    await claude.prepare(ctx, sel);
    await claude.plan(ctx, sel);
    assert.ok(calls.length && calls.every((call) => call.command === exe && call.options.shell === false), "claude.exe started directly");
    assert.deepEqual(ctx.records.plan[0].commands, [
      `claude plugin marketplace add/update ${CLAUDE_URL} (fallback: ~\\.openviking\\memory-plugin-marketplace)`,
      `claude plugin install/update ${ID}`,
      "~\\.claude\\settings.json (marketplace auto-update, statusline)",
      "~\\.openviking\\agent-integrations\\claude-code\\statusline-launch.mjs (statusline launcher)",
    ]);
    assert.equal(mem.files.size, 0, "nothing written before confirm");
    ctx.confirm();
    assert.deepEqual(await claude.install(ctx, sel), { status: "done" });
    const settingsFile = `${home}\\.claude\\settings.json`;
    const settings = JSON.parse(mem.read(settingsFile));
    const command = `node "${home.replaceAll("\\", "/")}/.openviking/agent-integrations/claude-code/statusline-launch.mjs"`;
    assert.deepEqual(settings, {
      extraKnownMarketplaces: { openviking: { source: { source: "url", url: CLAUDE_URL }, autoUpdate: true } },
      statusLine: { type: "command", command, padding: 0 },
    });
    assert.equal(mem.read(`${home}\\.openviking\\agent-integrations\\claude-code\\statusline-launch.mjs`), statuslineLauncherSource(ID));
    assert.ok(mem.read(`${settingsFile}.bak.20261204-090807`) !== null, "backed up before the status line");
    const argvs = calls.map((call) => call.args.join(" "));
    assert.ok(argvs.includes(`plugin marketplace add ${CLAUDE_URL}`));
    assert.ok(argvs.includes(`plugin enable ${ID}`));
    const next = await claude.nextSteps(ctx, sel);
    // .local\bin is not on PATH here, so the line calls claude.exe by path; PowerShell 5.1 has no &&.
    const quoted = `& '${exe.replaceAll("'", "''")}'`;
    assert.equal(next.uninstall, `${quoted} plugin uninstall ${ID}; ${quoted} plugin marketplace remove openviking`);
    assert.match(next.updates, /^automatic/u);
  });
}

test("win32: CLAUDE_CONFIG_DIR moves settings.json; the launcher stays under OPENVIKING_HOME", async () => {
  const { ctx, mem, sel } = claudeWin({ env: { CLAUDE_CONFIG_DIR: "D:\\cc", OPENVIKING_HOME: "D:\\ctx" }, options: { statusline: "yes" }, confirmed: true });
  await claude.prepare(ctx, sel);
  assert.deepEqual(await claude.install(ctx, sel), { status: "done" });
  const settings = JSON.parse(mem.read("D:\\cc\\settings.json"));
  assert.equal(settings.statusLine.command, 'node "D:/ctx/agent-integrations/claude-code/statusline-launch.mjs"');
  assert.ok(mem.read("D:\\ctx\\agent-integrations\\claude-code\\statusline-launch.mjs"));
  assert.equal(mem.read(`${JANE}\\.claude\\settings.json`), null);
});

test("win32: below the archive floor (2.1.224) the bundle directory is registered and auto-update is left alone", async () => {
  const { ctx, calls, mem, sel } = claudeWin({ version: "2.1.200 (Claude Code)", confirmed: true });
  assert.deepEqual(await claude.install(ctx, sel), { status: "done" });
  const argvs = calls.map((call) => call.args.join(" "));
  assert.ok(argvs.includes(`plugin marketplace add ${JANE}\\.openviking\\memory-plugin-marketplace`));
  assert.ok(!argvs.some((argv) => argv.includes(CLAUDE_URL)));
  assert.equal(mem.read(`${JANE}\\.claude\\settings.json`), null);
  assert.match((await claude.nextSteps(ctx, sel)).updates, /re-run this installer/u);
});

test("win32: npm's claude.cmd is found on PATH and never run through a .ps1 or a shell string", async () => {
  const { ctx, calls, sel } = claudeWin({ where: "npm" });
  assert.equal(ctx.hasCli("claude"), true);
  await claude.plan(ctx, sel);
  assert.ok(calls.length);
  for (const call of calls) {
    assert.equal(call.options.shell, false);
    assert.ok(!/\.ps1$/iu.test(call.command));
  }
  // On PATH: the uninstall line keeps the plain name.
  assert.equal((await claude.nextSteps(ctx, sel)).uninstall, `claude plugin uninstall ${ID}; claude plugin marketplace remove openviking`);
});

test("win32: no tty, the status line already ours: the command is kept and the launcher refreshed", async () => {
  const command = `node "C:/Users/Jane Doe/.openviking/agent-integrations/claude-code/statusline-launch.mjs"`;
  const settingsFile = `${JANE}\\.claude\\settings.json`;
  const settingsText = `${JSON.stringify({ statusLine: { type: "command", command, padding: 0 } }, null, 2)}\n`;
  const launcher = `${JANE}\\.openviking\\agent-integrations\\claude-code\\statusline-launch.mjs`;
  const { ctx, mem, sel } = claudeWin({ seed: { [settingsFile]: settingsText, [launcher]: "// old\n" } });
  await claude.prepare(ctx, sel);
  assert.deepEqual(ctx.state.claudeStatusline, { decided: true, write: false, refreshLauncher: true });
  ctx.confirm();
  await claude.install(ctx, sel);
  assert.equal(mem.read(launcher), statuslineLauncherSource(ID));
  assert.equal(JSON.parse(mem.read(settingsFile)).statusLine.command, command);
  assert.equal(mem.read(`${settingsFile}.bak.20261204-090807`), null, "nothing to back up when settings.json is unchanged");
});

test("win32: no tty, our launcher at an earlier OpenViking home is repointed; a foreign one is left alone", async () => {
  const settingsFile = `${CJK}\\.claude\\settings.json`;
  const moved = 'node "D:/old/agent-integrations/claude-code/statusline-launch.mjs"';
  const first = claudeWin({ home: CJK, seed: { [settingsFile]: JSON.stringify({ statusLine: { command: moved } }) } });
  await claude.prepare(first.ctx, first.sel);
  assert.equal(first.ctx.state.claudeStatusline.write, true);

  const second = claudeWin({ home: CJK, seed: { [settingsFile]: JSON.stringify({ statusLine: { command: "npx ccstatusline" } }) } });
  await claude.prepare(second.ctx, second.sel);
  assert.equal(second.ctx.state.claudeStatusline.write, false);
  assert.equal(second.out.join(""), "");
});

test("win32: no tty, the POSIX node -e status line is ours and moves to the launcher", async () => {
  const settingsFile = `${CJK}\\.claude\\settings.json`;
  const { ctx, sel } = claudeWin({ home: CJK, seed: { [settingsFile]: JSON.stringify({ statusLine: { command: posixStatuslineCommand(ID) } }) } });
  await claude.prepare(ctx, sel);
  assert.equal(ctx.state.claudeStatusline.write, true);
});

test("win32: an OpenViking home the status line cannot quote is reported only when the status line was asked for", async () => {
  const quiet = claudeWin({ env: { OPENVIKING_HOME: "C:\\ov$home" } });
  Object.defineProperty(quiet.ctx, "interactive", { value: true });
  quiet.ctx.menu = async () => { throw new Error("not offered"); };
  await claude.prepare(quiet.ctx, quiet.sel);
  assert.equal(quiet.ctx.state.claudeStatusline.write, false);
  assert.equal(quiet.out.join(""), "", "not offered and nothing said");
  assert.deepEqual(claude.registrations(quiet.ctx, quiet.sel), []);

  const asked = claudeWin({ env: { OPENVIKING_HOME: "C:\\ov\u201Chome" }, options: { statusline: "yes" } });
  await claude.prepare(asked.ctx, asked.sel);
  assert.equal(asked.ctx.state.claudeStatusline.write, false);
  assert.match(asked.out.join(""), /status line is skipped: .*Set OPENVIKING_HOME/u);
});

test("win32: a Claude-format wrapper (claude-internal.cmd) gets no status line and no auto-update", async () => {
  const exe = `${JANE}\\AppData\\Roaming\\npm\\claude-internal.cmd`;
  const mem = memoryFiles();
  const { ctx, platform } = win32Ctx({
    files: [exe],
    env: { USERPROFILE: JANE, APPDATA: `${JANE}\\AppData\\Roaming`, PATH: `${JANE}\\AppData\\Roaming\\npm` },
    state: { claudeMarketplaceUrl: CLAUDE_URL },
    options: { statusline: "yes" },
    confirmed: true,
    respond: ({ args }) => (args.includes("--json") ? { stdout: "[]\n" } : {}),
    extra: mem.extra,
  });
  const sel = selection(platform, "claude", { bin: "claude-internal" });
  await claude.prepare(ctx, sel);
  assert.equal(ctx.state.claudeStatusline?.write ?? false, false);
  assert.deepEqual(await claude.install(ctx, sel), { status: "done" });
  assert.equal(mem.files.size, 0);
  assert.deepEqual(claude.registrations(ctx, sel), []);
});
