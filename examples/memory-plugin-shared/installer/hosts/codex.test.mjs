import assert from "node:assert/strict";
import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import path from "node:path";
import test from "node:test";

import codex, {
  codexBinLabel, codexMarketplaceSource, ensureCodexConfigText, stripTomlTable, withoutHelperHooks,
} from "./codex.mjs";
import { commandForUser } from "./claude.mjs";
import { WIN_HOME, linuxCtx, readCliLog, selection, win32Ctx } from "./support.test.mjs";

// Skipped on Windows: the fake CLIs here are #! scripts on a ":"-separated PATH,
// which Windows cannot start. Linux runs these; the win32 tests in this file
// drive the same step down its Windows branch.
const POSIX_FAKE_CLIS = { skip: process.platform === "win32" && "fake CLIs are #! scripts Windows cannot start" };

const ID = "openviking-memory@openviking";
const GIT_URL = "https://docs.openviking.ai/dl/plugins/memory-plugins.git";

test("config.toml: plugin enabled and plugin hooks on, other content kept (install.sh:2682-2713)", () => {
  assert.equal(ensureCodexConfigText("", ID), `[plugins."${ID}"]\nenabled = true\n\n[features]\nplugin_hooks = true\n`);
  const existing = `model = "x"\n\n[features]\nfoo = true\n\n[plugins."${ID}"]\nenabled = false\n`;
  assert.equal(ensureCodexConfigText(existing, ID), `model = "x"\n\n[features]\nfoo = true\n\nplugin_hooks = true\n[plugins."${ID}"]\nenabled = true\n`);
  assert.equal(ensureCodexConfigText(ensureCodexConfigText(existing, ID), ID), ensureCodexConfigText(existing, ID));
});

test("config.toml: a table header with a trailing comment is reused, not duplicated", () => {
  const existing = `[features] # mine\nfoo = true\n\n[plugins."${ID}"] # mine\nenabled = false\n`;
  assert.equal(ensureCodexConfigText(existing, ID), `[features] # mine\nfoo = true\n\nplugin_hooks = true\n[plugins."${ID}"] # mine\nenabled = true\n`);
});

test("TOML strip drops the table and its sub-tables, collapses blank runs (install.sh:2848-2860)", () => {
  const text = `a = 1\n\n\n[mcp_servers."openviking-memory"]\ncommand = "node"\n\n[mcp_servers."openviking-memory".env]\nX = "1"\n\n[other]\nb = 2\n`;
  assert.equal(stripTomlTable(text, 'mcp_servers."openviking-memory"'), "a = 1\n\n[other]\nb = 2\n");
  assert.equal(stripTomlTable("", "x"), "\n");
});

test("marketplace source: marketplaceSource.source wins (install.sh:2613-2625)", () => {
  assert.equal(codexMarketplaceSource('[{"name":"openviking","marketplaceSource":{"source":"https://g"},"path":"/p"}]', "openviking"), "https://g");
  assert.equal(codexMarketplaceSource('{"marketplaces":[{"name":"openviking","path":"/p"}]}', "openviking"), "/p");
});

test("labels follow install.sh", (t) => {
  const { ctx } = linuxCtx(t);
  assert.equal(codexBinLabel(ctx, "codex"), "Codex");
  assert.equal(codexBinLabel(ctx, "traecli"), "TraeCode CLI 2.0");
  assert.equal(codexBinLabel(ctx, "codex-internal"), "codex-internal (Codex-format)");
});

test("native codex: git marketplace, \"different source\" retry, plugin add + enable, config.toml", POSIX_FAKE_CLIS, async (t) => {
  const responses = [
    { prefix: ["plugin", "marketplace", "list", "--json"], stdout: "[]" },
    { prefix: ["plugin", "marketplace", "add"], exit: 1, stderr: "marketplace 'openviking' is already added from a different source", once: true },
    { prefix: ["plugin"] },
  ];
  const { ctx, home } = linuxCtx(t, { clis: { codex: responses }, state: { sourceMode: "archive", codexGitUrl: GIT_URL }, env: { CODEX_HOME: "", CODEX_CONFIG_FILE: "" } });
  const sel = selection(ctx.platform, "codex", { bin: "codex" });
  assert.deepEqual(await codex.install(ctx, sel), { status: "done" });
  assert.deepEqual(readCliLog(home).map((entry) => entry.argv.join(" ")), [
    "plugin marketplace list --json",
    `plugin marketplace add ${GIT_URL}`,
    `plugin remove ${ID}`,
    `plugin uninstall ${ID}`,
    "plugin marketplace remove openviking",
    `plugin marketplace add ${GIT_URL}`,
    `plugin add ${ID}`,
    `plugin enable ${ID}`,
  ]);
  assert.equal(readFileSync(path.join(home, ".codex", "config.toml"), "utf8"), ensureCodexConfigText("", ID));
  assert.deepEqual(ctx.state.codexGitBins, ["codex"]);
  assert.match(codex.nextSteps(ctx, sel).updates, /^automatic; Codex upgrades/u);
});

test("TraeCode CLI: a working plugin removes the deprecated TRAE CLI hooks and MCP table", POSIX_FAKE_CLIS, async (t) => {
  const responses = [{ prefix: ["plugin", "marketplace", "list"], stdout: "" }, { prefix: ["plugin"] }];
  const { ctx, home } = linuxCtx(t, { clis: { "trae-cli": responses }, env: { TRAE_HOME: "", TRAECLI_HOME: "" } });
  const hooks = path.join(home, ".trae", "cli", "hooks.json");
  mkdirSync(path.dirname(hooks), { recursive: true });
  const foreign = { hooks: [{ command: "mine" }] };
  writeFileSync(hooks, JSON.stringify({ hooks: { Stop: [foreign, { hooks: [{ command: "OPENVIKING_INTEGRATION_ID=x node hook.mjs" }] }] } }));
  writeFileSync(path.join(home, ".trae", "traecli.toml"), `[mcp_servers."openviking-memory"]\ncommand = "node"\n\n[x]\ny = 1\n`);
  mkdirSync(path.join(home, ".openviking", "agent-integrations", "trae-cli"), { recursive: true });
  mkdirSync(path.join(home, ".openviking", "agent-integrations", "memory-plugin-shared"), { recursive: true });
  const sel = selection(ctx.platform, "codex", { bin: "trae-cli", publicId: "trae-cli", label: "TraeCode CLI 2.0" });
  await codex.plan(ctx, sel);
  assert.equal(ctx.records.plan[1].label, "Removes the deprecated TRAE CLI Hooks integration");
  assert.deepEqual(await codex.install(ctx, sel), { status: "done" });
  assert.deepEqual(JSON.parse(readFileSync(hooks, "utf8")), { hooks: { Stop: [foreign] } });
  assert.equal(readFileSync(path.join(home, ".trae", "traecli.toml"), "utf8"), "[x]\ny = 1\n");
  assert.ok(!existsSync(path.join(home, ".openviking", "agent-integrations", "trae-cli")));
  assert.ok(!existsSync(path.join(home, ".openviking", "agent-integrations", "memory-plugin-shared")), "no integration left, shared runtime goes");
  assert.ok(!existsSync(path.join(home, ".codex", "config.toml")), "only native codex gets config.toml");
  assert.equal(codex.nextSteps(ctx, sel).uninstall, `trae-cli plugin uninstall ${ID} && trae-cli plugin marketplace remove openviking`);
});

test("uninstall with the trae-cli id removes the legacy hooks; plain codex is not the installer's", async (t) => {
  const { ctx, home } = linuxCtx(t, { env: { TRAE_HOME: "", TRAECLI_HOME: "" } });
  mkdirSync(path.join(home, ".openviking", "agent-integrations", "trae-cli"), { recursive: true });
  assert.deepEqual(await codex.uninstall(ctx, selection(ctx.platform, "codex", { publicId: "codex" })), { status: "skipped" });
  assert.deepEqual(await codex.uninstall(ctx, selection(ctx.platform, "codex", { publicId: "trae-cli" })), { status: "done" });
  assert.ok(!existsSync(path.join(home, ".openviking", "agent-integrations", "trae-cli")));
});

test("win32 without git: the Codex app's codex.exe, bundle directory, \\\\?\\ source counts as the same", async () => {
  const appExe = `${WIN_HOME}\\AppData\\Local\\OpenAI\\Codex\\bin\\26.1203.1\\codex.exe`;
  const older = `${WIN_HOME}\\AppData\\Local\\OpenAI\\Codex\\bin\\26.1101.0\\codex.exe`;
  const bundle = `${WIN_HOME}\\.openviking\\memory-plugin-marketplace`;
  const listed = JSON.stringify([{ name: "openviking", marketplaceSource: { source: `\\\\?\\${bundle.toUpperCase()}` } }]);
  const { ctx, calls } = win32Ctx({
    files: [appExe, older],
    state: { codexGitUrl: GIT_URL },
    confirmed: true,
    respond: ({ args }) => (args.includes("--json") ? { stdout: listed } : { status: args[1] === "enable" ? 1 : 0 }),
  });
  const sel = selection(ctx.platform, "codex", { bin: "codex" });
  assert.equal(ctx.resolveCli("codex").command, appExe, "newest app build first");
  await codex.plan(ctx, sel);
  assert.equal(ctx.records.plan[0].commands[0], "codex plugin marketplace add/upgrade ~\\.openviking\\memory-plugin-marketplace");
  // install writes config.toml; give it a file system that keeps writes in memory.
  const writes = new Map();
  Object.assign(ctx, {
    editText(file, edit) { writes.set(file, edit(null)); return true; },
    readText: (file) => writes.get(file) ?? null,
  });
  assert.deepEqual(await codex.install(ctx, sel), { status: "done" });
  const argv = ctx.records.calls.map((call) => call.argv.slice(1).join(" "));
  assert.ok(argv.includes("plugin marketplace upgrade openviking"));
  assert.ok(!argv.some((line) => line.startsWith("plugin marketplace add")), "no re-registration of the same directory");
  assert.ok(calls.every((call) => call.command === appExe));
  assert.equal(writes.get(`${WIN_HOME}\\.codex\\config.toml`), ensureCodexConfigText("", ID));
  const next = codex.nextSteps(ctx, sel);
  assert.equal(next.next, "trust OpenViking's hooks in Codex Settings → Hooks, then restart Codex");
  assert.equal(next.updates, "re-run this installer");
  const app = `& '${appExe.replace(/'/gu, "''")}'`;
  assert.equal(next.uninstall, `${app} plugin remove ${ID}; ${app} plugin marketplace remove openviking`);
});

test("win32 with git: the git marketplace is tried first", async () => {
  const exe = `${WIN_HOME}\\AppData\\Roaming\\npm\\codex.exe`;
  const { ctx } = win32Ctx({ files: [exe, "C:\\Windows\\System32\\git.exe"], state: { codexGitUrl: GIT_URL } });
  await codex.plan(ctx, selection(ctx.platform, "codex", { bin: "codex" }));
  assert.match(ctx.records.plan[0].commands[0], /add\/upgrade https:\/\/docs\.openviking\.ai\/dl\/plugins\/memory-plugins\.git \(fallback:/u);
});

// ---------------------------------------------------------------------------
// win32 decisions, on Linux through an injected win32 platform.

const JANE = "C:\\Users\\Jane Doe";
const janeEnv = (extra = {}) => ({
  USERPROFILE: JANE, APPDATA: `${JANE}\\AppData\\Roaming`, LOCALAPPDATA: `${JANE}\\AppData\\Local`,
  PATH: `C:\\Program Files\\nodejs;${JANE}\\AppData\\Roaming\\npm;C:\\Windows\\System32`, ...extra,
});
const appExeOf = (home, build = "26.1203.1") => `${home}\\AppData\\Local\\OpenAI\\Codex\\bin\\${build}\\codex.exe`;

/** Keep a win32 step's file writes in memory: `files` maps a win32 path to its text. */
function memoryFiles(ctx, files = new Map()) {
  const removed = [];
  Object.assign(ctx, {
    readText: (file) => files.get(file) ?? null,
    readJson: (file) => (files.has(file) ? JSON.parse(files.get(file)) : {}),
    editText(file, edit) { files.set(file, edit(files.get(file) ?? null)); return true; },
    editJson(file, edit, opts = {}) {
      const before = files.get(file);
      if (opts.backup && before !== undefined) files.set(`${file}.bak`, before);
      const value = JSON.parse(before ?? "{}");
      files.set(file, `${JSON.stringify(edit(value) ?? value, null, 2)}\n`);
      return true;
    },
    remove: (target) => removed.push(target),
  });
  return { files, removed };
}

test("win32 paths: %USERPROFILE%\\.codex, CODEX_HOME (any case, CJK) and CODEX_CONFIG_FILE as install.sh:146-147", () => {
  const plain = win32Ctx({ env: janeEnv() });
  const sel = selection(plain.platform, "codex", { bin: "codex" });
  assert.equal(sel.paths.home, `${JANE}\\.codex`);
  assert.equal(sel.paths.config, `${JANE}\\.codex\\config.toml`);

  const cjk = "D:\\配置\\codex home";
  const custom = win32Ctx({ env: janeEnv({ Codex_Home: cjk }) });
  const customSel = selection(custom.platform, "codex", { bin: "codex" });
  assert.equal(customSel.paths.home, cjk);
  assert.equal(customSel.paths.config, `${cjk}\\config.toml`);

  const file = win32Ctx({ env: janeEnv({ CODEX_HOME: cjk, CODEX_CONFIG_FILE: "E:\\cfg\\codex.toml" }) });
  assert.equal(selection(file.platform, "codex", { bin: "codex" }).paths.config, "E:\\cfg\\codex.toml");
});

test("win32 discovery: npm codex.cmd on PATH wins over the app; never codex.ps1; no CLI is a Not done item", async () => {
  const npmDir = `${JANE}\\AppData\\Roaming\\npm`;
  const { ctx } = win32Ctx({ env: janeEnv(), files: [`${npmDir}\\codex.cmd`, `${npmDir}\\codex.ps1`, `${npmDir}\\codex`, appExeOf(JANE)] });
  const launch = ctx.resolveCli("codex");
  assert.equal(launch.kind, "cmd");
  assert.equal(launch.file, `${npmDir}\\codex.cmd`);
  const sel = selection(ctx.platform, "codex", { bin: "codex" });
  assert.equal(commandForUser(ctx, "codex"), "codex", "on PATH: the plain name");
  assert.equal(codex.nextSteps(ctx, sel).uninstall, `codex plugin remove ${ID}; codex plugin marketplace remove openviking`);

  const none = win32Ctx({ env: janeEnv(), confirmed: true });
  assert.deepEqual(await codex.install(none.ctx, sel), { status: "skipped" });
  assert.deepEqual(none.ctx.records.notDone, ["Codex-format CLI not found; skipping: codex"]);
  assert.equal(codex.nextSteps(none.ctx, sel), null);
  assert.equal(none.calls.length, 0);
});

test("win32 app-only codex: the uninstall line calls the app's codex.exe by path, quotes doubled (O'Doe, CJK)", () => {
  const exe = appExeOf(WIN_HOME);
  const { ctx } = win32Ctx({ files: [exe] });
  const sel = selection(ctx.platform, "codex", { bin: "codex" });
  const quoted = `& '${exe.replace(/'/gu, "''")}'`;
  assert.equal(quoted, "& 'C:\\Users\\Jane O''Doe 张三\\AppData\\Local\\OpenAI\\Codex\\bin\\26.1203.1\\codex.exe'");
  assert.equal(codex.nextSteps(ctx, sel).uninstall, `${quoted} plugin remove ${ID}; ${quoted} plugin marketplace remove openviking`);
  // POSIX keeps install.sh's literal.
  assert.equal(commandForUser({ platform: { isWindows: false } }, "codex"), "codex");
});

test("win32: a CLI the user gave as a path with a space is called with & and single quotes", () => {
  const exe = "C:\\Program Files\\Acme\\mycodex.exe";
  const { ctx } = win32Ctx({ files: [exe] });
  const sel = selection(ctx.platform, "codex", { bin: exe });
  const quoted = "& 'C:\\Program Files\\Acme\\mycodex.exe'";
  assert.equal(codex.nextSteps(ctx, sel).uninstall, `${quoted} plugin remove ${ID}; ${quoted} plugin marketplace remove openviking`);
});

test("win32 sources: \\\\?\\, case and slashes count as the same directory; another directory re-registers", async () => {
  const exe = appExeOf(JANE);
  const bundle = `${JANE}\\.openviking\\memory-plugin-marketplace`;
  for (const [listedSource, same] of [
    [`\\\\?\\c:/users/jane doe/.openviking/memory-plugin-marketplace/`, true],
    [bundle, true],
    [`${JANE}\\.openviking\\other-marketplace`, false],
  ]) {
    const listed = JSON.stringify({ marketplaces: [{ name: "openviking", path: listedSource }] });
    const { ctx } = win32Ctx({ env: janeEnv(), files: [exe], confirmed: true, respond: ({ args }) => (args.includes("--json") ? { stdout: listed } : {}) });
    memoryFiles(ctx);
    const sel = selection(ctx.platform, "codex", { bin: "codex" });
    assert.deepEqual(await codex.install(ctx, sel), { status: "done" });
    const argv = ctx.records.calls.map((call) => call.argv.slice(1).join(" "));
    assert.equal(argv.includes("plugin marketplace upgrade openviking"), same, listedSource);
    assert.equal(argv.includes(`plugin marketplace add ${bundle}`), !same, listedSource);
    if (!same) assert.ok(argv.indexOf("plugin marketplace remove openviking") < argv.indexOf(`plugin marketplace add ${bundle}`));
  }
});

test("win32 with git whose git marketplace fails: warn, then the bundle directory (CJK home reaches argv intact)", async () => {
  const home = "C:\\Users\\张三";
  const exe = appExeOf(home);
  const { ctx, out } = win32Ctx({
    env: janeEnv({ USERPROFILE: home, LOCALAPPDATA: `${home}\\AppData\\Local`, PATH: "C:\\Program Files\\nodejs;C:\\Program Files\\Git\\cmd" }),
    files: [exe, "C:\\Program Files\\Git\\cmd\\git.exe"],
    state: { codexGitUrl: GIT_URL },
    confirmed: true,
    respond: ({ args }) => (args.join(" ") === `plugin marketplace add ${GIT_URL}` ? { status: 1, stderr: "git failed" } : { stdout: args.includes("--json") ? "[]" : "" }),
  });
  memoryFiles(ctx);
  const sel = selection(ctx.platform, "codex", { bin: "codex" });
  assert.deepEqual(await codex.install(ctx, sel), { status: "done" });
  const argv = ctx.records.calls.map((call) => call.argv.slice(1).join(" "));
  assert.ok(argv.includes(`plugin marketplace add ${GIT_URL}`));
  assert.ok(argv.includes(`plugin marketplace add ${home}\\.openviking\\memory-plugin-marketplace`));
  assert.ok(out.join("").includes("Git marketplace unavailable; falling back to the archive directory."));
  assert.ok(!out.join("").includes("git failed"), "the git attempt stays quiet, as install.sh's 2>/dev/null");
  assert.equal(codex.nextSteps(ctx, sel).updates, "re-run this installer");
});

test("win32 without git: zh text for the bundle install and the hooks trust step", async () => {
  const exe = appExeOf(JANE);
  const { ctx, out } = win32Ctx({
    env: janeEnv(), files: [exe], state: { codexGitUrl: GIT_URL }, confirmed: true,
    respond: ({ args }) => ({ stdout: args.includes("--json") ? "[]" : "" }),
    extra: { t: (en, zh) => zh },
  });
  memoryFiles(ctx);
  const sel = selection(ctx.platform, "codex", { bin: "codex" });
  await codex.install(ctx, sel);
  assert.ok(out.join("").includes("未安装 Git，Codex 将从已下载的插件包安装；重新运行本安装脚本即可更新。"));
  assert.equal(codex.nextSteps(ctx, sel).next, "在 Codex 的设置 → Hooks 里信任 OpenViking 的 hooks，然后重启 Codex");
});

test("Helper hooks: only codex-memory-plugin/scripts entries go; foreign hooks and shapes stay", () => {
  const foreign = { matcher: "Bash", hooks: [{ type: "command", command: "my-guard" }] };
  const value = {
    note: "kept",
    hooks: {
      SessionStart: [{ hooks: [{ type: "command", command: 'node "C:/Users/Jane Doe/.openviking/openviking-repo/examples/codex-memory-plugin/scripts/auto-recall.mjs"', timeout: 130 }] }],
      Stop: [foreign, { hooks: [{ command: "node C:\\x\\codex-memory-plugin\\scripts\\auto-capture.mjs" }, { command: "keep-me" }] }],
      Other: "not a list",
    },
  };
  const { value: next, removed } = withoutHelperHooks(value);
  assert.equal(removed, 2);
  assert.deepEqual(next, { note: "kept", hooks: { Stop: [foreign, { hooks: [{ command: "keep-me" }] }], Other: "not a list" } });
  assert.equal(value.hooks.SessionStart.length, 1, "input not mutated");
  const ours = { hooks: { Stop: [{ hooks: [{ command: 'node "${PLUGIN_ROOT}/scripts/hook.mjs" Stop codex' }] }] } };
  assert.equal(withoutHelperHooks(ours).value, ours);
  assert.equal(withoutHelperHooks(ours).removed, 0);
  assert.deepEqual(withoutHelperHooks({}), { value: {}, removed: 0 });
});

test("win32 over a Helper install: legacy marketplace removed, Helper hooks planned then dropped with a backup", async () => {
  const exe = appExeOf(JANE);
  const codexHome = `${JANE}\\.codex`;
  const helperHooks = { hooks: { UserPromptSubmit: [{ hooks: [{ type: "command", command: 'node "C:/Users/Jane Doe/.openviking/openviking-repo/examples/codex-memory-plugin/scripts/auto-recall.mjs"' }] }] } };
  const files = new Map([
    [`${codexHome}\\config.toml`, '[marketplaces.openviking-plugins-local]\r\nsource_type = "local"\r\n\r\n[plugins."openviking-memory@openviking-plugins-local"]\r\nenabled = true\r\n'],
    [`${codexHome}\\hooks.json`, JSON.stringify(helperHooks)],
  ]);
  const { ctx } = win32Ctx({ env: janeEnv(), files: [exe], state: { codexGitUrl: GIT_URL }, respond: ({ args }) => ({ stdout: args.includes("--json") ? "[]" : "" }) });
  const { removed } = memoryFiles(ctx, files);
  const sel = selection(ctx.platform, "codex", { bin: "codex" });
  await codex.plan(ctx, sel);
  assert.ok(ctx.records.plan[0].commands.some((line) => line.startsWith("Removes the old marketplace openviking-plugins-local")));
  assert.deepEqual(ctx.records.plan[1], {
    harness: "codex", label: "Removes the hooks an earlier OpenViking Helper install added", paths: [`${codexHome}\\hooks.json`], commands: [],
  });
  ctx.confirm();
  assert.deepEqual(await codex.install(ctx, sel), { status: "done" });
  const argv = ctx.records.calls.map((call) => call.argv.slice(1).join(" "));
  assert.deepEqual(argv.slice(0, 3), [
    "plugin remove openviking-memory@openviking-plugins-local",
    "plugin uninstall openviking-memory@openviking-plugins-local",
    "plugin marketplace remove openviking-plugins-local",
  ]);
  assert.deepEqual(removed, [`${codexHome}\\openviking-plugins-local-marketplace`, `${codexHome}\\plugins\\cache\\openviking-plugins-local`]);
  assert.deepEqual(JSON.parse(files.get(`${codexHome}\\hooks.json`)), { hooks: {} });
  assert.deepEqual(JSON.parse(files.get(`${codexHome}\\hooks.json.bak`)), helperHooks);
  // CRLF config.toml: the foreign tables stay, our two keys land once.
  const toml = files.get(`${codexHome}\\config.toml`);
  assert.match(toml, /\[marketplaces\.openviking-plugins-local\]\r\nsource_type = "local"\r\n/u);
  assert.match(toml, /\[plugins\."openviking-memory@openviking"\]\nenabled = true\n\n\[features\]\nplugin_hooks = true\n$/u);
  assert.equal(ensureCodexConfigText(toml, ID), toml, "a re-run changes nothing");
});

test("POSIX never touches ~/.codex/hooks.json (install.sh has no such step)", POSIX_FAKE_CLIS, async (t) => {
  const responses = [{ prefix: ["plugin", "marketplace", "list", "--json"], stdout: "[]" }, { prefix: ["plugin"] }];
  const { ctx, home } = linuxCtx(t, { clis: { codex: responses }, env: { CODEX_HOME: "", CODEX_CONFIG_FILE: "" } });
  const hooks = path.join(home, ".codex", "hooks.json");
  mkdirSync(path.dirname(hooks), { recursive: true });
  const text = JSON.stringify({ hooks: { Stop: [{ hooks: [{ command: "node /x/codex-memory-plugin/scripts/auto-capture.mjs" }] }] } });
  writeFileSync(hooks, text);
  const sel = selection(ctx.platform, "codex", { bin: "codex" });
  await codex.plan(ctx, sel);
  assert.equal(ctx.records.plan.length, 1);
  await codex.install(ctx, sel);
  assert.equal(readFileSync(hooks, "utf8"), text);
});

test("a failed \"different source\" retry shows Codex's error (install.sh:2678-2679)", POSIX_FAKE_CLIS, async (t) => {
  const responses = [
    { prefix: ["plugin", "marketplace", "list", "--json"], stdout: "[]" },
    { prefix: ["plugin", "marketplace", "add"], exit: 1, stderr: "marketplace 'openviking' is already added from a different source" },
    { prefix: ["plugin"] },
  ];
  const { ctx, out } = linuxCtx(t, { clis: { codex: responses }, env: { CODEX_HOME: "", CODEX_CONFIG_FILE: "" } });
  assert.deepEqual(await codex.install(ctx, selection(ctx.platform, "codex", { bin: "codex" })), { status: "failed", fatal: true });
  const text = out.join("");
  // The first add's "different source" leads to the retry silently; the retry's error is shown.
  assert.equal(text.split("already added from a different source").length - 1, 1);
  assert.match(text, /codex plugin marketplace add failed/u);
});
