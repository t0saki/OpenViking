import assert from "node:assert/strict";
import { EventEmitter } from "node:events";
import fs from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";

import { HOST_SKILLS, harness } from "../catalog.mjs";
import { WriteBeforeConfirmError, createContext } from "../context.mjs";
import { detectHarness, resolveHarnessPaths } from "../detect.mjs";
import { createPlatform, memoryProbe } from "../platform.mjs";
import cursor, { commandPath, cursorLegacyClaudePlugins, deps, uninstallCommand } from "./cursor.mjs";

const EXAMPLES = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..", "..", "..");
const WIN_HOME = "C:\\Users\\Jane O'Doe 张三";
const WIN_NODE = "C:\\Program Files\\nodejs\\node.exe";

function capture() {
  const lines = [];
  const stream = { write: (text) => lines.push(text) };
  return { lines, io: { stdout: stream, stderr: stream, color: false } };
}

/** install.sh's copy_agent_integration (install.sh:2766-2795), enough for a test bundle. */
function fakeAssemble(ctx, { host, destName }) {
  const source = path.join(EXAMPLES, "agent-hook-plugin");
  const dest = ctx.paths.integration(destName);
  const drop = new Set([".claude-plugin", ".codex-plugin", ".mcp.json", "hooks", "commands", "mods", "node_modules", ".git"]
    .map((name) => path.join(source, name)));
  drop.add(path.join(source, "scripts", "statusline.mjs"));
  drop.add(path.join(source, "hosts", host, "fixtures"));
  const previous = ctx.readText(path.join(dest, "integration.json"));
  ctx.remove(dest);
  ctx.copyDir(source, dest, {
    filter: (file) => {
      if (drop.has(file)) return false;
      // Other hosts' directories go; files directly under hosts/ stay.
      const rel = path.relative(path.join(source, "hosts"), file);
      if (rel.startsWith("..") || !rel || rel.split(path.sep)[0] === host) return true;
      return rel.includes(path.sep) ? true : !fs.statSync(file).isDirectory();
    },
  });
  if (previous !== null) ctx.writeText(path.join(dest, "integration.json"), previous);
  return dest;
}

/** A context over a real temp home on the running OS. */
function realSetup(t, id, { env = {}, lang = "en" } = {}) {
  const home = fs.mkdtempSync(path.join(tmpdir(), `ov-${id}-`));
  t.after(() => fs.rmSync(home, { recursive: true, force: true }));
  const platform = createPlatform({
    env: {
      ...process.env, HOME: home, USERPROFILE: home, OPENVIKING_HOME: "", COPILOT_HOME: "", CLAUDE_CONFIG_DIR: "",
      OPENVIKING_MARKETPLACE_NAME: "", OPENVIKING_INSTALL_SITE: "", OPENVIKING_CLI_CONFIG_FILE: "", ...env,
    },
  });
  const { lines, io } = capture();
  const bundle = { mode: "dev", root: EXAMPLES, plannedRoot: EXAMPLES, ensure: async () => EXAMPLES };
  const ctx = createContext({ platform, lang, io, bundle, state: { sourceMode: "dev" } });
  const spec = harness(id);
  const sel = { id, publicId: id, spec, bin: null, label: spec.label, paths: resolveHarnessPaths(platform, spec) };
  const saved = { ...deps };
  deps.assemble = async (c, options) => fakeAssemble(c, options);
  t.after(() => Object.assign(deps, saved));
  return { home, platform, ctx, sel, lines };
}

/** A win32 context over an in-memory probe and file map: pure logic only. */
function win32Setup(id, { files = {}, env = {}, dirs = [], home = WIN_HOME, node = WIN_NODE, bins = [] } = {}) {
  const winEnv = {
    USERPROFILE: home, APPDATA: `${home}\\AppData\\Roaming`, LOCALAPPDATA: `${home}\\AppData\\Local`,
    PATH: path.win32.dirname(node), PATHEXT: ".COM;.EXE;.BAT;.CMD", ...env,
  };
  const probe = memoryProbe({ files: [node, ...bins, ...Object.keys(files)], dirs, caseInsensitive: true, pathFlavour: path.win32 });
  const platform = createPlatform({ os: "win32", env: winEnv, execPath: node, probe });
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
  const { lines, io } = capture();
  const ctx = createContext({ platform, io, fsImpl, spawnImpl, state: {} });
  const spec = harness(id);
  const sel = { id, publicId: id, spec, bin: null, label: spec.label, paths: resolveHarnessPaths(platform, spec) };
  return { platform, ctx, sel, lines, probe };
}

test("plan lists install.sh's paths for Cursor, then each skill", (t) => {
  const { home, ctx, sel } = realSetup(t, "cursor");
  cursor.plan(ctx, sel);
  const [entry] = ctx.records.plan;
  assert.equal(entry.label, "Cursor");
  assert.deepEqual(entry.paths, [
    path.join(home, ".cursor", "hooks.json"),
    path.join(home, ".cursor", "mcp.json"),
    path.join(home, ".cursor", "rules", "openviking-memory.mdc"),
    path.join(home, ".openviking", "agent-integrations", "cursor"),
    ...HOST_SKILLS.map((skill) => path.join(home, ".cursor", "skills", skill)),
  ]);
});

test("nothing is written before confirm", async (t) => {
  const { home, ctx, sel } = realSetup(t, "cursor");
  await assert.rejects(cursor.install(ctx, sel), WriteBeforeConfirmError);
  await assert.rejects(cursor.uninstall(ctx, sel), WriteBeforeConfirmError);
  assert.deepEqual(fs.readdirSync(home), []);
});

test("install, validate, re-install and uninstall Cursor on this OS", async (t) => {
  const { home, ctx, sel, lines } = realSetup(t, "cursor");
  const hooksPath = path.join(home, ".cursor", "hooks.json");
  const mcpPath = path.join(home, ".cursor", "mcp.json");
  fs.mkdirSync(path.dirname(hooksPath), { recursive: true });
  // A foreign hook and server stay through install and uninstall.
  fs.writeFileSync(hooksPath, JSON.stringify({ version: 1, hooks: { stop: [{ command: "echo mine" }] } }));
  fs.writeFileSync(mcpPath, JSON.stringify({ mcpServers: { other: { command: "x" } } }));
  ctx.confirm();

  assert.deepEqual(await cursor.install(ctx, sel), { status: "done" });
  const hooks = JSON.parse(fs.readFileSync(hooksPath, "utf8"));
  assert.equal(hooks.hooks.stop[0].command, "echo mine");
  // POSIX: install.sh's env-prefixed sh literal. Windows: the PowerShell literal
  // with the identity read from the plugin manifest instead.
  assert.match(JSON.stringify(hooks), ctx.platform.isWindows
    ? /agent-integrations\/cursor\/scripts\/hook\.mjs\\" sessionStart cursor"/u
    : /OPENVIKING_INTEGRATION_ID=.*scripts\/hook\.mjs.* sessionStart cursor # openviking-memory/u);
  const mcp = JSON.parse(fs.readFileSync(mcpPath, "utf8"));
  assert.ok(mcp.mcpServers.other);
  assert.match(mcp.mcpServers.openviking.args[0], /agent-integrations[\\/]cursor[\\/]servers[\\/]mcp-proxy\.mjs$/u);
  assert.ok(fs.existsSync(path.join(home, ".cursor", "rules", "openviking-memory.mdc")));
  for (const skill of HOST_SKILLS) {
    assert.ok(fs.existsSync(path.join(home, ".cursor", "skills", skill, "SKILL.md")), skill);
    assert.ok(fs.existsSync(path.join(home, ".openviking", "cursor-skill-ownership", `${skill}.json`)), skill);
  }
  assert.ok(lines.some((line) => line.includes(`Cursor hooks installed: ${hooksPath}`)));
  assert.ok(lines.some((line) => /Cursor Rule and Skill installed under ~[\\/]\.cursor\./u.test(line)), lines.join("\n"));

  const result = await cursor.validate(ctx, sel);
  assert.deepEqual(result, { level: "ok", agentFatal: false, problems: [] });

  const before = fs.readFileSync(hooksPath, "utf8");
  assert.deepEqual(await cursor.install(ctx, sel), { status: "done" });
  assert.equal(fs.readFileSync(hooksPath, "utf8"), before, "re-install is idempotent");

  assert.deepEqual(await cursor.uninstall(ctx, sel), { status: "done" });
  assert.deepEqual(JSON.parse(fs.readFileSync(hooksPath, "utf8")).hooks, { stop: [{ command: "echo mine" }] });
  assert.deepEqual(Object.keys(JSON.parse(fs.readFileSync(mcpPath, "utf8")).mcpServers), ["other"]);
  assert.equal(fs.existsSync(path.join(home, ".cursor", "rules", "openviking-memory.mdc")), false);
  assert.equal(fs.existsSync(path.join(home, ".cursor", "skills", "openviking-memory")), false);
  assert.equal(fs.existsSync(path.join(home, ".openviking", "agent-integrations", "cursor")), false);
  assert.equal(fs.existsSync(`${hooksPath}.bak`), false, "uninstall leaves no backup of the removed entries");
});

test("validation fails, and says so, when the hooks file lost our entries", async (t) => {
  const { home, ctx, sel, lines } = realSetup(t, "cursor");
  ctx.confirm();
  await cursor.install(ctx, sel);
  fs.writeFileSync(path.join(home, ".cursor", "hooks.json"), "{}\n");
  const result = await cursor.validate(ctx, sel);
  assert.equal(result.level, "fail");
  assert.equal(result.agentFatal, true);
  assert.deepEqual(result.problems, ["cursor: OpenViking hook or MCP config is incomplete"]);
  assert.ok(lines.some((line) => line.startsWith("!!  cursor: OpenViking hook or MCP config is incomplete")));
});

test("a malformed hooks file stops the run and is left untouched", async (t) => {
  const { home, ctx, sel, lines } = realSetup(t, "cursor");
  const hooksPath = path.join(home, ".cursor", "hooks.json");
  fs.mkdirSync(path.dirname(hooksPath), { recursive: true });
  fs.writeFileSync(hooksPath, "{ not json");
  ctx.confirm();
  assert.deepEqual(await cursor.install(ctx, sel), { status: "failed", fatal: true });
  assert.equal(fs.readFileSync(hooksPath, "utf8"), "{ not json");
  assert.ok(lines.some((line) => line.includes("Cannot safely update")));
});

test("skills that predate ownership tracking are adopted, user skills are kept", async (t) => {
  const { home, ctx, sel } = realSetup(t, "cursor");
  const integration = path.join(home, ".openviking", "agent-integrations", "cursor");
  fs.mkdirSync(integration, { recursive: true });
  const skill = path.join(home, ".cursor", "skills", "openviking-memory");
  fs.mkdirSync(skill, { recursive: true });
  fs.writeFileSync(path.join(skill, "SKILL.md"), "old copy");
  ctx.confirm();
  await cursor.install(ctx, sel);
  assert.notEqual(fs.readFileSync(path.join(skill, "SKILL.md"), "utf8"), "old copy");

  // Now tracked: a user edit survives the next install.
  fs.writeFileSync(path.join(skill, "SKILL.md"), "my edit");
  await cursor.install(ctx, sel);
  assert.equal(fs.readFileSync(path.join(skill, "SKILL.md"), "utf8"), "my edit");
});

test("older Claude OpenViking plugin ids are reported, CLAUDE_CONFIG_DIR honoured", (t) => {
  const { home, ctx } = realSetup(t, "cursor", { env: { CLAUDE_CONFIG_DIR: "" } });
  assert.equal(cursorLegacyClaudePlugins(ctx), "");
  const registry = path.join(home, ".claude", "plugins", "installed_plugins.json");
  fs.mkdirSync(path.dirname(registry), { recursive: true });
  fs.writeFileSync(registry, JSON.stringify({ plugins: {
    "openviking-memory@openviking": {}, "openviking-memory@openviking-plugins-local": {}, "other@x": {},
  } }));
  assert.equal(cursorLegacyClaudePlugins(ctx), "openviking-memory@openviking-plugins-local");
  fs.writeFileSync(registry, "{ broken");
  assert.equal(cursorLegacyClaudePlugins(ctx), "");

  const custom = path.join(home, "claude-config");
  const other = realSetup(t, "cursor", { env: { CLAUDE_CONFIG_DIR: custom } });
  fs.mkdirSync(path.join(custom, "plugins"), { recursive: true });
  fs.writeFileSync(path.join(custom, "plugins", "installed_plugins.json"), JSON.stringify({ plugins: { "OpenViking@old": {} } }));
  assert.equal(cursorLegacyClaudePlugins(other.ctx), "OpenViking@old");
});

// install.sh's POSIX text; the win32 next steps are pinned by the win32 tests below.
test("next steps: install.sh's block, en and zh, OPENVIKING_INSTALL_SITE honoured", { skip: process.platform === "win32" && "install.sh's next steps are POSIX-only" }, (t) => {
  const { ctx, sel } = realSetup(t, "cursor", { env: { OPENVIKING_INSTALL_SITE: "https://example.test/" } });
  assert.deepEqual(cursor.nextSteps(ctx, sel), {
    harness: "cursor",
    title: "Cursor",
    next: "restart Cursor",
    updates: "re-run this installer",
    verify: "node ~/.openviking/agent-integrations/cursor/scripts/ov-memory-doctor.mjs",
    uninstall: "curl -fsSL https://example.test/install | bash -s -- --uninstall --yes --harness cursor",
  });
  const zh = realSetup(t, "cursor", { lang: "zh" });
  const step = cursor.nextSteps(zh.ctx, zh.sel);
  assert.equal(step.next, "重启 Cursor");
  assert.equal(step.updates, "重新运行本安装脚本");
  assert.equal(step.uninstall, "curl -fsSL https://openviking.ai/install | bash -s -- --uninstall --yes --harness cursor");
  zh.ctx.state.installCommand = "custom";
  assert.equal(uninstallCommand(zh.ctx, "cursor"), "custom --uninstall --yes --harness cursor");
});

test("win32: Cursor paths, plan, detection and PowerShell-safe hints", () => {
  const { platform, ctx, sel } = win32Setup("cursor", { dirs: [`${WIN_HOME}\\AppData\\Local\\Programs\\cursor`] });
  assert.equal(sel.paths.hooks, `${WIN_HOME}\\.cursor\\hooks.json`);
  assert.equal(sel.paths.mcp, `${WIN_HOME}\\.cursor\\mcp.json`);
  cursor.plan(ctx, sel);
  assert.equal(ctx.records.plan[0].paths[2], `${WIN_HOME}\\.cursor\\rules\\openviking-memory.mdc`);
  assert.equal(ctx.records.plan[0].paths[3], `${WIN_HOME}\\.openviking\\agent-integrations\\cursor`);
  assert.deepEqual(detectHarness(platform, harness("cursor")), { detected: true, via: `${WIN_HOME}\\AppData\\Local\\Programs\\cursor` });

  const step = cursor.nextSteps(ctx, sel);
  // PowerShell does not expand `~` for node, and the profile name holds a space and an apostrophe.
  assert.equal(step.verify, 'node "$env:USERPROFILE\\.openviking\\agent-integrations\\cursor\\scripts\\ov-memory-doctor.mjs"');
  assert.equal(step.uninstall,
    '& ([scriptblock]::Create((irm https://docs.openviking.ai/dl/memory-plugin-shared/install.ps1))) --uninstall --yes --harness cursor');
  assert.equal(commandPath(platform, "D:\\ov\\x.mjs"), "'D:\\ov\\x.mjs'");
});

// Homes the Windows hints and literals must survive: a space, CJK, and both with an apostrophe.
const WIN_HOMES = ["C:\\Users\\Jane Doe", "C:\\Users\\张三", WIN_HOME];

test("win32: pasteable paths stay literal in PowerShell for every home", () => {
  for (const home of WIN_HOMES) {
    const { platform } = win32Setup("cursor", { home });
    assert.equal(commandPath(platform, home), '"$env:USERPROFILE"');
    // Case-insensitive, as Windows compares paths.
    assert.equal(commandPath(platform, `${home.toUpperCase()}\\.openviking\\x.mjs`), '"$env:USERPROFILE\\.openviking\\x.mjs"');
    // A `$` or backtick would expand inside double quotes: single-quoted instead.
    assert.equal(commandPath(platform, `${home}\\$ov\\x.mjs`), `'${home.replaceAll("'", "''")}\\$ov\\x.mjs'`);
  }
  const { platform } = win32Setup("cursor");
  assert.equal(commandPath(platform, "D:\\Jane O'Doe\\x.mjs"), "'D:\\Jane O''Doe\\x.mjs'");
  assert.equal(commandPath(platform, "D:\\O\u2019Doe\\x.mjs"), "'D:\\O\u2019\u2019Doe\\x.mjs'");
});

test("win32: next steps from a real run name the launcher and the doctor, for every home", async () => {
  const { installCommand } = await import("../self-copy.mjs");
  for (const home of WIN_HOMES) {
    const { platform, ctx, sel } = win32Setup("cursor", { home });
    ctx.state.installCommand = installCommand(platform, "https://openviking.ai");
    const step = cursor.nextSteps(ctx, sel);
    assert.equal(step.verify, 'node "$env:USERPROFILE\\.openviking\\agent-integrations\\cursor\\scripts\\ov-memory-doctor.mjs"');
    assert.equal(step.uninstall,
      `& ([scriptblock]::Create((irm https://docs.openviking.ai/dl/memory-plugin-shared/install.ps1))) --uninstall --yes --harness cursor`);
    assert.equal(step.next, "restart Cursor");
  }
});

test("win32: detection by the Cursor app dir, cursor.cmd or cursor-agent on PATH, or ~/.cursor", () => {
  const home = "C:\\Users\\张三";
  const spec = harness("cursor");
  const none = win32Setup("cursor", { home });
  assert.equal(detectHarness(none.platform, spec).detected, false);

  const appBin = `${home}\\AppData\\Local\\Programs\\cursor\\resources\\app\\bin`;
  const viaCmd = win32Setup("cursor", { home, bins: [`${appBin}\\cursor.cmd`], env: { PATH: appBin } });
  assert.equal(detectHarness(viaCmd.platform, spec).detected, true);

  const agentDir = `${home}\\AppData\\Local\\cursor-agent`;
  const viaAgent = win32Setup("cursor", { home, bins: [`${agentDir}\\cursor-agent.exe`], env: { PATH: agentDir } });
  assert.equal(detectHarness(viaAgent.platform, spec).detected, true);

  // PowerShell-only shims are never run, so they are not a signal on their own.
  const ps1Only = win32Setup("cursor", { home, bins: [`${agentDir}\\cursor-agent.ps1`], env: { PATH: agentDir } });
  assert.equal(detectHarness(ps1Only.platform, spec).detected, false);

  const viaDir = win32Setup("cursor", { home, dirs: [`${home}\\.cursor`] });
  assert.deepEqual(detectHarness(viaDir.platform, spec), { detected: true, via: `${home}\\.cursor` });
});

/** The registrations Cursor gets on win32, rendered from the checkout's templates. */
function win32Registrations(t, options) {
  const saved = { ...deps };
  t.after(() => Object.assign(deps, saved));
  deps.templateRoot = () => path.join(EXAMPLES, "agent-hook-plugin");
  const { ctx, sel, platform } = win32Setup("cursor", options);
  return { regs: cursor.registrations(ctx, sel), platform, ctx };
}

test("win32: hooks are the PowerShell literal, the runtime named through $env:USERPROFILE", (t) => {
  for (const home of WIN_HOMES) {
    const { regs } = win32Registrations(t, { home });
    const hooks = regs.filter((reg) => reg.role === "hook");
    assert.ok(hooks.length > 0);
    for (const reg of hooks) {
      assert.equal(reg.form, "powershell", reg.event);
      // No env prefix and no trailing comment: Cursor wraps the text in `& { $input | ... }`.
      assert.doesNotMatch(reg.command, /OPENVIKING_|#/u);
      assert.ok(!reg.command.includes(home), `the user name stays out of the literal: ${reg.command}`);
      const script = reg.event === "beforeReadFile" ? "uri-guard.mjs" : "hook.mjs";
      const args = reg.event === "beforeReadFile" ? "cursor" : `${reg.event} cursor`;
      assert.equal(reg.command,
        `& 'C:/Program Files/nodejs/node.exe' "$env:USERPROFILE/.openviking/agent-integrations/cursor/scripts/${script}" ${args}`);
    }
    // Cursor's 5-second budgets are too tight for PowerShell plus a cold Node start.
    assert.equal(hooks.find((reg) => reg.event === "beforeReadFile").timeoutMs, 15000);
    assert.equal(hooks.find((reg) => reg.event === "preToolUse").timeoutMs, 15000);
    assert.equal(hooks.find((reg) => reg.event === "sessionStart").timeoutMs, 30000);

    const mcp = regs.find((reg) => reg.role === "mcp");
    assert.equal(mcp.command, "C:/Program Files/nodejs/node.exe");
    assert.deepEqual(mcp.args, [`${home.replaceAll("\\", "/")}/.openviking/agent-integrations/cursor/servers/mcp-proxy.mjs`]);
    assert.equal(mcp.env.OPENVIKING_HOOK_SOURCE, "cursor");
  }
});

test("win32: a Node inside the profile is pinned through $env:USERPROFILE; an OpenViking home elsewhere is a quoted literal", (t) => {
  const home = "C:\\Users\\张三";
  const privateNode = `${home}\\AppData\\Local\\OpenViking\\node\\node.exe`;
  const own = win32Registrations(t, { home, node: privateNode });
  const start = own.regs.find((reg) => reg.event === "sessionStart");
  assert.equal(start.command, `& "$env:USERPROFILE/AppData/Local/OpenViking/node/node.exe" "$env:USERPROFILE/.openviking/agent-integrations/cursor/scripts/hook.mjs" sessionStart cursor`);

  const elsewhere = win32Registrations(t, { home, env: { OPENVIKING_HOME: "D:\\O'Brien\\ov" } });
  assert.equal(elsewhere.regs.find((reg) => reg.event === "sessionStart").command,
    "& 'C:/Program Files/nodejs/node.exe' 'D:/O''Brien/ov/agent-integrations/cursor/scripts/hook.mjs' sessionStart cursor");
  assert.equal(elsewhere.ctx.paths.integration("cursor"), "D:\\O'Brien\\ov\\agent-integrations\\cursor");
});

test("win32: validation accepts the PowerShell literal, which has no env prefix", async (t) => {
  const root = `${WIN_HOME}\\.openviking\\agent-integrations\\cursor`;
  const hooks = `${WIN_HOME}\\.cursor\\hooks.json`;
  const mcp = `${WIN_HOME}\\.cursor\\mcp.json`;
  const literal = "& 'node' \"$env:USERPROFILE/.openviking/agent-integrations/cursor/scripts/hook.mjs\" sessionStart cursor";
  const guard = "& 'node' \"$env:USERPROFILE/.openviking/agent-integrations/cursor/scripts/uri-guard.mjs\" cursor";
  const files = {
    [hooks]: JSON.stringify({ hooks: { sessionStart: [{ command: literal }], beforeReadFile: [{ command: guard }] } }),
    [mcp]: JSON.stringify({ mcpServers: { openviking: { args: [`${root.replaceAll("\\", "/")}/servers/mcp-proxy.mjs`] } } }),
  };
  for (const file of ["scripts\\hook.mjs", "scripts\\uri-guard.mjs", "integration.json", "lib\\agent-hook-runtime.mjs",
    "plugin.json", "lib\\uri-guard.mjs"]) files[`${root}\\${file}`] = "";
  files[`${WIN_HOME}\\.cursor\\rules\\openviking-memory.mdc`] = "";
  for (const skill of HOST_SKILLS) files[`${WIN_HOME}\\.cursor\\skills\\${skill}\\SKILL.md`] = "";
  const { ctx, sel } = win32Setup("cursor", { files });
  ctx.confirm();
  const saved = { ...deps };
  t.after(() => Object.assign(deps, saved));
  const smoked = [];
  deps.runRegistration = async (registration, options) => {
    smoked.push({ registration, env: options.env });
    return { code: 0 };
  };
  // The in-memory integration holds no templates; the checkout's are the same files.
  deps.templateRoot = () => path.join(EXAMPLES, "agent-hook-plugin");
  assert.deepEqual(await cursor.validate(ctx, sel), { level: "ok", agentFatal: false, problems: [] });
  assert.deepEqual(ctx.records.calls.map((call) => call.argv), [
    [WIN_NODE, "--check", `${root}\\scripts\\hook.mjs`],
    [WIN_NODE, "--check", `${root}\\scripts\\uri-guard.mjs`],
  ]);
  assert.equal(smoked.length, 1);
  assert.equal(smoked[0].env.OPENVIKING_MEMORY_ENABLED, "0");
  assert.equal(smoked[0].registration.event, "sessionStart");

  // The same file on POSIX would lack the integration id install.sh greps for.
  const linux = realSetup(t, "cursor");
  const literalOnly = path.join(linux.home, ".cursor", "hooks.json");
  fs.mkdirSync(path.dirname(literalOnly), { recursive: true });
  fs.writeFileSync(literalOnly, files[hooks]);
  assert.equal((await cursor.validate(linux.ctx, linux.sel)).level, "fail");
});
