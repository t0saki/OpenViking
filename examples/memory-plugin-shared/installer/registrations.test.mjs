/**
 * Registration goldens: what the installer writes for every host on linux and
 * win32, for a home with a space, an apostrophe and CJK.
 *
 * The linux goldens were generated from main's renderer before the
 * win32 branch existed, so a diff there is a POSIX regression. Regenerate with
 * UPDATE_GOLDENS=1 only for an intended change, and read the diff.
 */

import assert from "node:assert/strict";
import { execFileSync, spawnSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";

import {
  mergeZcodeConfig,
  ownsHook,
  readJson,
  removeHostJsonConfigs,
  renderRegistrations as renderRegistrationsFromConfig,
  writeHostJsonConfigs,
} from "../lib/install/host-json-config.mjs";
import {
  mergeZcode,
  powershellArg,
  powershellCommand,
  renderClaudeStatusline,
  renderHost,
  renderMarketplaceHooks,
  UnsafePathError,
} from "../lib/install/registrations.mjs";
import { GOLDEN_HOSTS, GOLDEN_INPUTS, GOLDEN_OSES, buildGolden, goldenFile } from "./fixtures/registrations/golden.mjs";
import { hostInvocation } from "./host-shell.mjs";

const HERE = path.dirname(fileURLToPath(import.meta.url));
const EXAMPLES = path.resolve(HERE, "..", "..");
const PLUGIN = path.join(EXAMPLES, "agent-hook-plugin");
const INSTALL_SH = path.join(EXAMPLES, "memory-plugin-shared", "install.sh");
const LIB = path.join(EXAMPLES, "memory-plugin-shared", "lib", "install");
const UPDATE = process.env.UPDATE_GOLDENS === "1";

for (const host of GOLDEN_HOSTS) {
  for (const target of GOLDEN_OSES) {
    test(`golden: ${host} on ${target}`, () => {
      const file = goldenFile(host, target);
      const text = JSON.stringify(buildGolden(host, target), null, 2) + "\n";
      if (UPDATE) fs.writeFileSync(file, text);
      assert.ok(fs.existsSync(file), `missing golden ${path.basename(file)}; run with UPDATE_GOLDENS=1`);
      assert.equal(text, fs.readFileSync(file, "utf8"), `${path.basename(file)} differs from the renderer`);
    });
  }
}

// ---------------------------------------------------------------------------
// The win32 literals, case by case.

const WIN_HOME = GOLDEN_INPUTS.win32.home;

test("PowerShell literal: the runtime is named through $env:USERPROFILE, node pinned outside the profile", () => {
  const command = powershellCommand({
    nodeBin: "C:\\Program Files\\nodejs\\node.exe",
    scriptPath: `${WIN_HOME}\\.openviking\\agent-integrations\\cursor\\scripts\\hook.mjs`,
    args: ["sessionStart", "cursor"],
    home: WIN_HOME,
  });
  assert.equal(command,
    "& 'C:/Program Files/nodejs/node.exe' \"$env:USERPROFILE/.openviking/agent-integrations/cursor/scripts/hook.mjs\" sessionStart cursor");
  assert.ok(!/[^\x20-\x7e]/u.test(command), "the user name never reaches the literal");
});

test("PowerShell literal: a node under the profile is pinned through $env:USERPROFILE; a home elsewhere is quoted with doubled quotes", () => {
  assert.equal(powershellCommand({
    nodeBin: `${WIN_HOME}\\AppData\\Local\\OpenViking\\node\\node.exe`,
    scriptPath: `${WIN_HOME}\\.openviking\\agent-integrations\\trae\\scripts\\hook.mjs`,
    args: ["session-start", "trae"],
    home: WIN_HOME,
  }), '& "$env:USERPROFILE/AppData/Local/OpenViking/node/node.exe" "$env:USERPROFILE/.openviking/agent-integrations/trae/scripts/hook.mjs" session-start trae');
  assert.equal(powershellCommand({
    nodeBin: "D:\\Tools\\node.exe",
    scriptPath: "D:\\O'Hara’s ov\\agent-integrations\\trae\\scripts\\hook.mjs",
    args: ["stop", "trae"],
    home: WIN_HOME,
  }), "& 'D:/Tools/node.exe' 'D:/O''Hara’’s ov/agent-integrations/trae/scripts/hook.mjs' stop trae");
  assert.equal(powershellArg("a‘b’c'd"), "'a‘‘b’’c''d'");
});

test("PowerShell literal: a profile-relative path that would expand in double quotes falls back to single quotes", () => {
  const command = powershellCommand({
    nodeBin: "C:\\nodejs\\node.exe",
    scriptPath: `${WIN_HOME}\\$ov\\agent-integrations\\cursor\\scripts\\hook.mjs`,
    args: ["stop", "cursor"],
    home: WIN_HOME,
  });
  assert.equal(command, `& 'C:/nodejs/node.exe' 'C:/Users/Jane O''Doe 张三/$ov/agent-integrations/cursor/scripts/hook.mjs' stop cursor`);
});

test("Cursor's 5-second budgets become 15 on win32 only", () => {
  const timeouts = (target) => renderHost({ templateRoot: PLUGIN, host: "cursor", ...GOLDEN_INPUTS[target], os: target, version: "v" })
    .files.hooks.hooks;
  assert.equal(timeouts("linux").beforeReadFile[0].timeout, 5);
  assert.equal(timeouts("win32").beforeReadFile[0].timeout, 15);
  assert.equal(timeouts("win32").preToolUse[0].timeout, 15);
  assert.equal(timeouts("win32").sessionStart[0].timeout, 30);
});

test("CodeBuddy and the Claude status line refuse a path a double-quoted command would expand", () => {
  for (const bad of ["C:\\Users\\a$b", "C:\\Users\\a`b", "C:\\Users\\a“b"]) {
    assert.throws(() => renderMarketplaceHooks({
      host: "codebuddy", os: "win32", pluginDir: `${bad}\\.openviking\\x`,
      template: JSON.parse(fs.readFileSync(path.join(PLUGIN, "hosts", "codebuddy", "hooks.json"), "utf8")),
    }), (error) => error instanceof UnsafePathError && error.code === "OV_UNSAFE_PATH");
    assert.throws(() => renderClaudeStatusline({ os: "win32", ovHome: `${bad}\\.openviking` }), UnsafePathError);
  }
  // POSIX keeps the static template, whatever the home.
  assert.doesNotThrow(() => renderHost({ templateRoot: PLUGIN, host: "codebuddy", os: "linux", home: "/home/a$b", nodeBin: "/n", version: "v" }));
});

test("Qoder below the exec floor keeps the shell form; the guard still names PowerShell", () => {
  const { files, registrations } = renderHost({ templateRoot: PLUGIN, host: "qoder", ...GOLDEN_INPUTS.win32, os: "win32", version: "v", qoderExec: false });
  const guard = files.pluginHooks.hooks.PreToolUse[0];
  assert.equal(guard.matcher, "Read|Write|Edit|Glob|Grep|Bash|PowerShell");
  assert.match(guard.hooks[0].command, /^node "\$\{QODER_PLUGIN_ROOT\}/u);
  assert.ok(registrations.filter((reg) => reg.role === "hook").every((reg) => reg.form === "sh"));
});

// ---------------------------------------------------------------------------
// Ownership: every form we have ever written is ours, foreign entries are not.

test("ownsHook recognises the POSIX, legacy and win32 forms and nothing foreign", () => {
  for (const target of GOLDEN_OSES) {
    for (const host of ["cursor", "trae", "trae-cn", "copilot", "zcode"]) {
      const { files } = renderHost({ templateRoot: PLUGIN, host, ...GOLDEN_INPUTS[target], os: target, version: "v" });
      for (const entries of Object.values(files.hooks.hooks)) {
        for (const entry of entries) assert.ok(ownsHook(entry), `${host}/${target}: ${JSON.stringify(entry)}`);
      }
    }
  }
  // An OPENVIKING_HOME with no "openviking" in it, outside the profile.
  const outside = renderHost({ templateRoot: PLUGIN, host: "cursor", ...GOLDEN_INPUTS.win32, os: "win32", version: "v", root: "D:\\ctx\\agent-integrations\\cursor" });
  assert.ok(Object.values(outside.files.hooks.hooks).flat().every(ownsHook));
  // Backslash paths, as a hand edit or an older Windows attempt might write them.
  assert.ok(ownsHook({ command: "& 'C:\\node.exe' 'D:\\ctx\\agent-integrations\\cursor\\scripts\\hook.mjs' stop cursor" }));
  // Legacy forms.
  assert.ok(ownsHook({ command: "OPENVIKING_INTEGRATION_ID='openviking-memory' node x" }));
  assert.ok(ownsHook({ command: "node /home/u/.openviking/trae-auto-recall.mjs" }));
  // Foreign.
  assert.ok(!ownsHook({ command: "node /home/u/tools/hook.mjs" }));
  assert.ok(!ownsHook({ command: "& 'C:/x/node.exe' 'C:/Users/u/lint/scripts/hook.mjs' stop" }));
  assert.ok(!ownsHook({ type: "process", command: "C:/bin/fmt.exe", args: ["--check"] }));
});

test("the win32 status-line launcher runs the installed plugin's statusline", () => {
  const { launcher } = renderClaudeStatusline({ os: "win32", ovHome: `${WIN_HOME}\\.openviking` });
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "ov-statusline-"));
  try {
    const plugin = path.join(dir, "plugin");
    fs.mkdirSync(path.join(plugin, "scripts"), { recursive: true });
    fs.writeFileSync(path.join(plugin, "scripts", "statusline.mjs"), 'process.stdout.write("OV 状态");\n');
    fs.mkdirSync(path.join(dir, "claude", "plugins"), { recursive: true });
    fs.writeFileSync(path.join(dir, "claude", "plugins", "installed_plugins.json"), JSON.stringify({
      plugins: { "openviking-memory@openviking": [{ scope: "user", installPath: plugin }] },
    }));
    const file = path.join(dir, "statusline-launch.mjs");
    fs.writeFileSync(file, launcher.content);
    const out = execFileSync(process.execPath, [file], { env: { ...process.env, CLAUDE_CONFIG_DIR: path.join(dir, "claude") }, encoding: "utf8" });
    assert.equal(out, "OV 状态");
    // No plugin registered: prints nothing and exits cleanly.
    const empty = spawnSync(process.execPath, [file], { env: { ...process.env, CLAUDE_CONFIG_DIR: path.join(dir, "none") }, encoding: "utf8" });
    assert.equal(empty.status, 0);
    assert.equal(empty.stdout, "");
  } finally {
    fs.rmSync(dir, { recursive: true, force: true });
  }
});

// ---------------------------------------------------------------------------
// The writers with real files (this OS's paths; win32 content where asked).

function tempHome(t) {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "ov-hjc-"));
  t.after(() => fs.rmSync(dir, { recursive: true, force: true }));
  return dir;
}

test("writeHostJsonConfigs with os win32 writes the PowerShell form, and re-installs and uninstalls cleanly", (t) => {
  const dir = tempHome(t);
  const hooksPath = path.join(dir, "hooks.json");
  const mcpPath = path.join(dir, "mcp.json");
  // Every real root is <ovHome>/agent-integrations/<client>; ownership keys on that path.
  const root = path.join(dir, "ctx", "agent-integrations", "cursor");
  fs.mkdirSync(root, { recursive: true });
  fs.writeFileSync(hooksPath, JSON.stringify({ version: 1, hooks: { sessionStart: [{ command: "echo mine", timeout: 1 }] } }));
  const args = { kind: "cursor", hooksPath, mcpPath, root, clientId: "cursor", nodeBin: "C:\\nodejs\\node.exe",
    sourceMode: "archive", os: "win32", home: "C:\\Users\\u", templateRoot: PLUGIN };
  writeHostJsonConfigs(args);
  writeHostJsonConfigs(args);
  const hooks = readJson(hooksPath).hooks;
  assert.equal(hooks.sessionStart.length, 2);
  assert.equal(hooks.sessionStart[0].command, "echo mine");
  assert.match(hooks.sessionStart[1].command, /^& 'C:\/nodejs\/node\.exe' '.*\/scripts\/hook\.mjs' sessionStart cursor$/u);
  assert.equal(readJson(mcpPath).mcpServers.openviking.command, "C:/nodejs/node.exe");
  assert.equal(readJson(path.join(root, "integration.json")).hooksConfig, hooksPath);
  removeHostJsonConfigs({ hooksPath, mcpPath, os: "win32" });
  assert.deepEqual(readJson(hooksPath).hooks, { sessionStart: [{ command: "echo mine", timeout: 1 }] });
  assert.equal(readJson(mcpPath).mcpServers.openviking, undefined);
});

test("a config write that cannot be renamed into place leaves no temp file behind", (t) => {
  const dir = tempHome(t);
  const hooksPath = path.join(dir, "hooks.json");
  fs.writeFileSync(hooksPath, JSON.stringify({ hooks: { stop: [{ command: "echo mine" }] } }));
  t.mock.method(fs, "renameSync", () => { throw Object.assign(new Error("EBUSY: resource busy or locked"), { code: "EBUSY" }); });
  assert.throws(() => removeHostJsonConfigs({ hooksPath, mcpPath: "" }), /EBUSY/u);
  t.mock.restoreAll();
  assert.deepEqual(fs.readdirSync(dir), ["hooks.json"]);
});

test("a POSIX entry left by an earlier install is replaced by the win32 one, and the reverse", (t) => {
  const dir = tempHome(t);
  const common = { kind: "trae", hooksPath: path.join(dir, "h.json"), mcpPath: path.join(dir, "m.json"),
    root: path.join(dir, "ctx", "agent-integrations", "trae"), clientId: "trae", nodeBin: "/usr/bin/node",
    sourceMode: "archive", templateRoot: PLUGIN };
  fs.mkdirSync(common.root, { recursive: true });
  writeHostJsonConfigs(common);
  writeHostJsonConfigs({ ...common, os: "win32", home: "C:\\Users\\u", nodeBin: "C:\\n\\node.exe" });
  let events = readJson(common.hooksPath).hooks;
  for (const entries of Object.values(events)) {
    assert.equal(entries.length, 1);
    assert.match(JSON.stringify(entries), /"command":"& /u);
    assert.doesNotMatch(JSON.stringify(entries), /OPENVIKING_INTEGRATION_ID/u);
  }
  writeHostJsonConfigs(common);
  events = readJson(common.hooksPath).hooks;
  for (const entries of Object.values(events)) assert.equal(entries.length, 1);
});

test("ZCode: process-form groups fold into config.json and replace our earlier command-form groups", (t) => {
  const dir = tempHome(t);
  const configPath = path.join(dir, "config.json");
  const hooksPath = path.join(dir, "hooks.json");
  const mcpPath = path.join(dir, "mcp.json");
  const root = path.join(dir, "zcode");
  fs.mkdirSync(root);
  fs.writeFileSync(configPath, JSON.stringify({ theme: "dark", hooks: { events: { Stop: [{ hooks: [{ type: "command", command: "say done" }] }] } } }));
  const args = { kind: "zcode", hooksPath, mcpPath, root, clientId: "zcode", sourceMode: "archive", templateRoot: PLUGIN };
  writeHostJsonConfigs({ ...args, nodeBin: "/usr/bin/node" });
  mergeZcodeConfig({ configPath, hooksPath, mcpPath });
  writeHostJsonConfigs({ ...args, nodeBin: "C:\\n\\node.exe", os: "win32", home: "C:\\Users\\u" });
  mergeZcodeConfig({ configPath, hooksPath, mcpPath, os: "win32" });
  const config = readJson(configPath);
  assert.equal(config.theme, "dark");
  assert.equal(config.hooks.events.Stop.length, 2);
  assert.equal(config.hooks.events.Stop[0].hooks[0].command, "say done");
  assert.deepEqual(config.hooks.events.Stop[1].hooks[0].type, "process");
  assert.equal(config.hooks.events.Stop[1].hooks[0].timeoutMs, 30000);
  assert.equal(config.hooks.events.SessionStart.length, 1);
  assert.equal(config.mcp.servers.openviking.command, "C:/n/node.exe");
  // The pure merge keeps a foreign server of the same name.
  const { skipped } = mergeZcode({ mcp: { servers: { openviking: { command: "x" } } } }, null, { mcpServers: { openviking: {} } });
  assert.deepEqual(skipped, ["openviking"]);
});

test("readJson accepts a BOM and still refuses malformed JSON", (t) => {
  const dir = tempHome(t);
  fs.writeFileSync(path.join(dir, "a.json"), "\uFEFF{\"a\":1}");
  assert.deepEqual(readJson(path.join(dir, "a.json")), { a: 1 });
  fs.writeFileSync(path.join(dir, "b.json"), "{oops");
  assert.throws(() => readJson(path.join(dir, "b.json")), /Cannot safely update/u);
});

test("the CLI with no [os] writes what install.sh always wrote; [os] win32 writes the PowerShell form", (t) => {
  const dir = tempHome(t);
  const root = path.join(dir, "root");
  fs.cpSync(path.join(PLUGIN, "hosts", "cursor"), path.join(root, "hosts", "cursor"), { recursive: true });
  const cli = path.join(LIB, "host-json-config.mjs");
  const run = (name, extra = [], env = {}) => {
    execFileSync(process.execPath, [cli, "write", "cursor", path.join(dir, `${name}.hooks.json`), path.join(dir, `${name}.mcp.json`),
      root, "cursor", "/usr/bin/node", "archive", ...extra], { env: { ...process.env, ...env } });
    return readJson(path.join(dir, `${name}.hooks.json`));
  };
  const plain = run("plain");
  const direct = renderHost({ templateRoot: PLUGIN, host: "cursor", os: "linux", home: dir, nodeBin: "/usr/bin/node",
    version: readJson(path.join(PLUGIN, "hosts", "cursor", "openviking.integration.json")).version, root });
  assert.deepEqual(plain, direct.files.hooks);
  const win = run("win", ["win32"], { USERPROFILE: dir });
  assert.match(win.hooks.stop[0].command, /^& '\/usr\/bin\/node' /u);
});

// ---------------------------------------------------------------------------
// host-shell argv, pure.

test("hostInvocation builds each host's process", () => {
  const platform = { isWindows: true, getEnv: (name) => (name === "ComSpec" ? "C:\\Windows\\system32\\cmd.exe" : undefined), env: {} };
  const cmd = hostInvocation({ form: "cmd", command: "node ./scripts/hook.mjs stop kimicode", cwd: "C:\\p" }, { platform });
  assert.deepEqual([cmd.file, cmd.args, cmd.options.cwd, cmd.options.windowsVerbatimArguments],
    ["C:\\Windows\\system32\\cmd.exe", ["/d", "/s", "/c", "\"node ./scripts/hook.mjs stop kimicode\""], "C:\\p", true]);
  const claude = hostInvocation({ form: "claude-shell", command: 'node "${CLAUDE_PLUGIN_ROOT}/scripts/hook.mjs" Stop claude-code' },
    { platform, vars: { CLAUDE_PLUGIN_ROOT: "C:\\Users\\张三\\p" }, shell: "pwsh" });
  // Claude Code 2.1.337 without Git Bash: the root stays in the env, an exit 2 passes through.
  assert.deepEqual([claude.file, claude.args], ["pwsh.exe", ["-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-Command",
    'node "${env:CLAUDE_PLUGIN_ROOT}/scripts/hook.mjs" Stop claude-code\n; if (-not $?) { if ($LASTEXITCODE -eq 2) { exit 2 } }']]);
  assert.equal(claude.options.env.CLAUDE_PLUGIN_ROOT, "C:\\Users\\张三\\p");
  // pwsh on PATH first for Claude, Codex and CodeBuddy; Codex also tries its fixed path.
  const pwshOn = { ...platform, which: (name) => (name === "pwsh" ? "C:\\pwsh\\pwsh.exe" : null) };
  assert.equal(hostInvocation({ host: "claude", form: "claude-shell", command: "x" }, { platform: pwshOn }).file, "pwsh.exe");
  assert.equal(hostInvocation({ host: "trae", form: "powershell", command: "x" }, { platform: pwshOn }).file, "powershell.exe");
  const fixed = { ...platform, which: () => null, probe: { isFile: (file) => file === "C:\\Program Files\\PowerShell\\7\\pwsh.exe" } };
  const codex = hostInvocation({ host: "codex", form: "powershell", command: 'node "${PLUGIN_ROOT}/x.mjs" stop codex' },
    { platform: fixed, vars: { PLUGIN_ROOT: "C:\\c" } });
  assert.deepEqual([codex.file, codex.args], ["C:\\Program Files\\PowerShell\\7\\pwsh.exe", ["-NoProfile", "-Command",
    'node "C:\\c/x.mjs" stop codex\nif ($?) { exit 0 }\nif ($LASTEXITCODE) { exit $LASTEXITCODE }\nexit 1']]);
  assert.equal(hostInvocation({ host: "codebuddy", form: "powershell", command: "x" }, { platform: fixed }).file, "powershell.exe");
  const exec = hostInvocation({ form: "exec", command: "node", args: ["${QODER_PLUGIN_ROOT}/a.mjs", "stop"], cwd: "${QODER_PLUGIN_ROOT}" },
    { platform, vars: { QODER_PLUGIN_ROOT: "C:\\q" } });
  assert.deepEqual([exec.file, exec.args, exec.options.cwd], ["node", ["C:\\q/a.mjs", "stop"], "C:\\q"]);
  const cursor = hostInvocation({ host: "cursor", form: "powershell", command: "& node 'x.mjs' stop cursor" },
    { platform, payloadFile: "C:\\T\\p'1.json" });
  // Cursor 3.32.25's wrapper: UTF-8 both ways, then its exit-code suffix.
  assert.deepEqual(cursor.args.slice(0, -1), ["-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-Command"]);
  assert.match(cursor.args.at(-1), /^\$OutputEncoding = \[System\.Text\.UTF8Encoding\]::new\(\$false\); try \{ .*\[Console\]::InputEncoding = \$OutputEncoding \} catch \{ \}; /u);
  assert.ok(cursor.args.at(-1).includes("; Get-Content -LiteralPath 'C:\\T\\p''1.json' -Raw -Encoding UTF8 | & { $input | & node 'x.mjs' stop cursor }; if ($null -ne $LASTEXITCODE -and $LASTEXITCODE -ne 0) { exit $LASTEXITCODE } elseif "),
    cursor.args.at(-1));
  const posix = hostInvocation({ form: "claude-shell", command: "echo hi" }, { platform: { isWindows: false, env: {} } });
  assert.deepEqual([posix.file, posix.args], ["/bin/sh", ["-c", "echo hi"]]);
  // CodeBuddy with Git Bash runs the same command through bash.exe -c; other hosts keep PowerShell.
  const bash = "C:\\Program Files\\Git\\bin\\bash.exe";
  const codebuddy = hostInvocation({ host: "codebuddy", form: "powershell", command: 'node "C:/p/x.mjs" stop' }, { platform, gitBash: bash });
  assert.deepEqual([codebuddy.file, codebuddy.args, codebuddy.options.env.NODE_OPTIONS], [bash, ["-c", 'node "C:/p/x.mjs" stop'], ""]);
  const qoder = hostInvocation({ host: "qoder", form: "powershell", command: "x" }, { platform, gitBash: bash });
  assert.equal(qoder.file, "powershell.exe");
  const codebuddyPs = hostInvocation({ host: "codebuddy", form: "powershell", command: "x" }, { platform });
  assert.deepEqual([codebuddyPs.file, codebuddyPs.args, codebuddyPs.options.env.NODE_OPTIONS],
    ["powershell.exe", ["-NoProfile", "-NonInteractive", "-WindowStyle", "Hidden", "-Command", "x"], ""]);
  // Claude Code with Git Bash runs its shell form (hooks, status line) there too.
  const statusline = 'node "C:/Users/张三/.openviking/agent-integrations/claude-code/statusline-launch.mjs"';
  const claudeBash = hostInvocation({ host: "claude", form: "claude-shell", command: statusline }, { platform, gitBash: bash });
  assert.deepEqual([claudeBash.file, claudeBash.args], [bash, ["-c", statusline]]);
  // ... leaving the root for bash to expand, given with forward slashes.
  const hookBash = hostInvocation({ host: "claude", form: "claude-shell", command: 'node "${CLAUDE_PLUGIN_ROOT}/h.mjs"' },
    { platform, gitBash: bash, vars: { CLAUDE_PLUGIN_ROOT: "C:\\Users\\张三\\p" } });
  assert.deepEqual([hookBash.args, hookBash.options.env.CLAUDE_PLUGIN_ROOT], [["-c", 'node "${CLAUDE_PLUGIN_ROOT}/h.mjs"'], "C:/Users/张三/p"]);
});

// ---------------------------------------------------------------------------
// install.sh still renders inline for Antigravity and the status line; these
// pin the renderer to it until install.sh calls the renderer itself.

const hasBash = process.platform !== "win32" && spawnSync("bash", ["-c", "true"]).status === 0;

function heredoc(source, after) {
  const start = source.indexOf(after);
  const open = source.indexOf("<<'NODE'", start);
  const body = source.indexOf("\n", open) + 1;
  return source.slice(body, source.indexOf("\nNODE\n", body) + 1);
}

test("the POSIX status line equals install.sh's statusline_command", { skip: !hasBash && "needs bash" }, () => {
  const source = fs.readFileSync(INSTALL_SH, "utf8");
  const start = source.indexOf("statusline_command() {");
  const fn = source.slice(start, source.indexOf("\n}\n", start) + 3);
  const command = execFileSync("bash", ["-c", `PLUGIN_ID='openviking-memory@openviking'\n${fn}\nstatusline_command`], { encoding: "utf8" });
  assert.equal(renderClaudeStatusline({ os: "linux", ovHome: "/x" }).command, command);
});

test("the POSIX Antigravity plugin equals install.sh's inline renderer", { skip: !hasBash && "needs bash" }, (t) => {
  const dir = tempHome(t);
  const root = path.join(dir, "home", "Jane O'Doe 张三", ".openviking", "agent-integrations", "antigravity");
  fs.mkdirSync(path.join(root, "hosts", "antigravity"), { recursive: true });
  for (const name of ["hooks.json", "plugin.json"]) {
    fs.copyFileSync(path.join(PLUGIN, "hosts", "antigravity", name), path.join(root, "hosts", "antigravity", name));
  }
  fs.writeFileSync(path.join(root, "plugin.json"), JSON.stringify({ version: "9.9.9" }));
  fs.mkdirSync(path.join(root, "skills"));
  const pluginDir = path.join(dir, "home", "Jane O'Doe 张三", ".gemini", "config", "plugins", "openviking-memory");
  const script = path.join(dir, "ag.mjs");
  fs.writeFileSync(script, heredoc(fs.readFileSync(INSTALL_SH, "utf8"), "install_antigravity() {"));
  execFileSync(process.execPath, [script, root, pluginDir, "/usr/bin/node", "archive", LIB, path.join(dir, "none.json")]);
  const rendered = renderHost({ templateRoot: PLUGIN, host: "antigravity", os: "linux", home: path.join(dir, "home", "Jane O'Doe 张三"),
    nodeBin: "/usr/bin/node", version: "9.9.9", root });
  assert.deepEqual(readJson(path.join(pluginDir, "hooks.json")), rendered.files.hooks);
  assert.deepEqual(readJson(path.join(pluginDir, "mcp_config.json")), rendered.files.mcp);
});

test("renderRegistrations takes the contract's kind + clientId (trae-cn renders from the trae templates)", () => {
  const regs = renderRegistrationsFromConfig({ templateRoot: PLUGIN, kind: "trae", clientId: "trae-cn", root: "C:\\Users\\u\\.openviking\\agent-integrations\\trae-cn",
    nodeBin: "C:\\n\\node.exe", version: "v", os: "win32", home: "C:\\Users\\u", ovHome: "C:\\Users\\u\\.openviking" });
  assert.ok(regs.length > 0);
  assert.ok(regs.every((reg) => reg.host === "trae-cn" && reg.client === "trae-cn"));
  assert.match(regs.find((reg) => reg.role === "hook").command, /"\$env:USERPROFILE\/\.openviking\/agent-integrations\/trae-cn\/scripts\/hook\.mjs" session-start trae-cn$/u);
});
