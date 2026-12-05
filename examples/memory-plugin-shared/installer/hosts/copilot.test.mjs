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
import { createPlatform, memoryProbe } from "../platform.mjs";
import * as hostJsonConfig from "../../lib/install/host-json-config.mjs";
import copilot, { otherOpenVikingHookFiles } from "./copilot.mjs";
import { deps } from "./cursor.mjs";

// Skipped on Windows: this drives the POSIX branch (os "linux") over the real
// file system, whose paths are Windows paths there. Linux runs it; the win32
// tests in this file cover the Windows branch.
const POSIX_ON_DISK = { skip: process.platform === "win32" && "the POSIX branch over a Windows file system" };

const EXAMPLES = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..", "..", "..");
const TEMPLATES = path.join(EXAMPLES, "agent-hook-plugin");
const WIN_HOME = "C:\\Users\\Jane O'Doe 张三";
const WIN_NODE = "C:\\Program Files\\nodejs\\node.exe";
// The two homes the brief names: a space, and a CJK user name.
const WIN_HOMES = ["C:\\Users\\Jane Doe", "C:\\Users\\张三"];
const OUR_ENV = ["OPENVIKING_INTEGRATION_ID", "OPENVIKING_INTEGRATION_VERSION", "OPENVIKING_HOOK_SOURCE"];

function quietIo(lines = []) {
  const stream = { write: (text) => lines.push(text) };
  return { stdout: stream, stderr: stream, color: false };
}

function selection(platform) {
  const spec = harness("copilot");
  return { id: "copilot", publicId: "copilot", spec, bin: null, label: spec.label, paths: resolveHarnessPaths(platform, spec) };
}

function realSetup(t, { env = {}, lines = [] } = {}) {
  const home = fs.mkdtempSync(path.join(tmpdir(), "ov-copilot-"));
  t.after(() => fs.rmSync(home, { recursive: true, force: true }));
  const platform = createPlatform({ os: "linux", env: { ...process.env, HOME: home, OPENVIKING_HOME: "", COPILOT_HOME: "", ...env } });
  const bundle = { mode: "dev", root: EXAMPLES, plannedRoot: EXAMPLES, ensure: async () => EXAMPLES };
  const ctx = createContext({ platform, io: quietIo(lines), bundle, state: { sourceMode: "dev" } });
  const saved = { ...deps };
  t.after(() => Object.assign(deps, saved));
  // install.sh:2766-2795, with only this host's directory.
  deps.assemble = async (c, { host, destName }) => {
    const source = path.join(EXAMPLES, "agent-hook-plugin");
    const dest = c.paths.integration(destName);
    c.remove(dest);
    c.copyDir(source, dest, {
      filter: (file) => {
        const rel = path.relative(source, file).split(path.sep);
        if (["node_modules", ".git", ".claude-plugin", ".codex-plugin", "hooks", "commands", "mods"].includes(rel[0])) return false;
        return !(rel[0] === "hosts" && rel.length === 2 && rel[1] !== host && fs.statSync(file).isDirectory());
      },
    });
    return dest;
  };
  return { home, ctx, sel: selection(platform) };
}

test("COPILOT_HOME decides every path, on POSIX and win32", () => {
  const posix = selection(createPlatform({ os: "linux", env: { HOME: "/home/u", COPILOT_HOME: "/opt/cp" } }));
  assert.equal(posix.paths.hooks, "/opt/cp/hooks/openviking-copilot.json");
  assert.equal(posix.paths.mcp, "/opt/cp/mcp-config.json");
  assert.equal(posix.paths.skills, "/opt/cp/skills");
  const win = selection(createPlatform({ os: "win32", env: { USERPROFILE: WIN_HOME } }));
  assert.equal(win.paths.hooks, `${WIN_HOME}\\.copilot\\hooks\\openviking-copilot.json`);
  assert.equal(win.paths.mcp, `${WIN_HOME}\\.copilot\\mcp-config.json`);
});

test("win32: detected by its home, never by a copilot on PATH", () => {
  const env = { USERPROFILE: WIN_HOME, PATH: "C:\\aws", PATHEXT: ".EXE" };
  const awsOnly = createPlatform({ os: "win32", env, probe: memoryProbe({ files: ["C:\\aws\\copilot.exe"], caseInsensitive: true, pathFlavour: path.win32 }) });
  assert.equal(detectHarness(awsOnly, harness("copilot")).detected, false);
  const withHome = createPlatform({ os: "win32", env, probe: memoryProbe({ dirs: [`${WIN_HOME}\\.copilot`], caseInsensitive: true, pathFlavour: path.win32 }) });
  assert.deepEqual(detectHarness(withHome, harness("copilot")), { detected: true, via: `${WIN_HOME}\\.copilot` });

  const ctx = createContext({ platform: withHome, io: quietIo() });
  const sel = selection(withHome);
  copilot.plan(ctx, sel);
  assert.deepEqual(ctx.records.plan[0].paths, [
    `${WIN_HOME}\\.copilot\\hooks\\openviking-copilot.json`,
    `${WIN_HOME}\\.copilot\\mcp-config.json`,
    `${WIN_HOME}\\.openviking\\agent-integrations\\copilot`,
    ...HOST_SKILLS.map((skill) => `${WIN_HOME}\\.copilot\\skills\\${skill}`),
  ]);
  const step = copilot.nextSteps(ctx, sel);
  assert.equal(step.title, "GitHub Copilot");
  assert.equal(step.next, "start a new Copilot session");
});

test("install under COPILOT_HOME, warn about another OpenViking hook file, uninstall removes our file", POSIX_ON_DISK, async (t) => {
  const lines = [];
  const base = fs.mkdtempSync(path.join(tmpdir(), "ov-copilot-home-"));
  t.after(() => fs.rmSync(base, { recursive: true, force: true }));
  const copilotHome = path.join(base, "cp");
  const { ctx, sel } = realSetup(t, { env: { COPILOT_HOME: copilotHome }, lines });
  fs.mkdirSync(path.join(copilotHome, "hooks"), { recursive: true });
  fs.writeFileSync(path.join(copilotHome, "hooks", "old-OpenViking.json"), '{"note":"OpenViking hooks from a guide"}');
  fs.writeFileSync(path.join(copilotHome, "hooks", "theirs.json"), '{"hooks":{}}');
  ctx.confirm();
  assert.deepEqual(await copilot.install(ctx, sel), { status: "done" });
  const hooks = fs.readFileSync(sel.paths.hooks, "utf8");
  assert.match(hooks, /OPENVIKING_INTEGRATION_ID=.*sessionStart copilot # openviking-memory/u);
  assert.equal(JSON.parse(fs.readFileSync(sel.paths.mcp, "utf8")).mcpServers.openviking.type, "stdio");
  assert.ok(fs.existsSync(path.join(copilotHome, "skills", "openviking-memory", "SKILL.md")));
  const warned = lines.filter((line) => line.includes("Another OpenViking hook file is loaded by Copilot"));
  assert.equal(warned.length, 1);
  assert.ok(warned[0].includes(path.join(copilotHome, "hooks", "old-OpenViking.json")));
  assert.equal((await copilot.validate(ctx, sel)).level, "ok");

  assert.deepEqual(await copilot.uninstall(ctx, sel), { status: "done" });
  assert.equal(fs.existsSync(sel.paths.hooks), false);
  assert.ok(fs.existsSync(path.join(copilotHome, "hooks", "theirs.json")));
  assert.deepEqual(JSON.parse(fs.readFileSync(sel.paths.mcp, "utf8")).mcpServers, {});
});

test("the other-hook-file scan ignores our own file and unreadable entries", (t) => {
  const { home, ctx } = realSetup(t);
  const dir = path.join(home, ".copilot", "hooks");
  fs.mkdirSync(path.join(dir, "folder.json"), { recursive: true });
  fs.writeFileSync(path.join(dir, "openviking-copilot.json"), "openviking");
  fs.writeFileSync(path.join(dir, "notes.txt"), "openviking");
  assert.deepEqual(otherOpenVikingHookFiles(ctx, path.join(dir, "openviking-copilot.json")), []);
});

// ---------------------------------------------------------------------------
// win32: pure logic over an in-memory probe and file map (no Windows needed).

/** A win32 context; `files` maps a win32 path to its text. node.exe is found on PATH. */
function win32Setup({ home = WIN_HOMES[0], files = {}, env = {} } = {}) {
  const winEnv = {
    USERPROFILE: home, APPDATA: `${home}\\AppData\\Roaming`, LOCALAPPDATA: `${home}\\AppData\\Local`,
    PATH: "C:\\Program Files\\nodejs", PATHEXT: ".COM;.EXE;.BAT;.CMD", ...env,
  };
  const probe = memoryProbe({ files: [WIN_NODE, ...Object.keys(files)], caseInsensitive: true, pathFlavour: path.win32 });
  const platform = createPlatform({ os: "win32", env: winEnv, execPath: WIN_NODE, probe });
  const fsImpl = {
    readFileSync(file) {
      if (file in files) return files[file];
      throw Object.assign(new Error("ENOENT"), { code: "ENOENT" });
    },
    existsSync: (file) => probe.exists(file),
  };
  // `node --check` answers 0.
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

/** What the renderer writes for this home on win32 (the files install writes into an empty config). */
function renderWin32(home, version = "1.2.3") {
  return hostJsonConfig.renderHost({ host: "copilot", os: "win32", home, ovHome: `${home}\\.openviking`,
    nodeBin: WIN_NODE, version, templateRoot: TEMPLATES });
}

function eachHandler(hooksFile, visit) {
  for (const [event, entries] of Object.entries(hooksFile.hooks)) {
    for (const handler of entries) visit(event, handler);
  }
}

test("win32: paths follow USERPROFILE, or COPILOT_HOME, for a spaced and a CJK profile", () => {
  for (const home of WIN_HOMES) {
    const { sel } = win32Setup({ home });
    assert.equal(sel.paths.hooks, `${home}\\.copilot\\hooks\\openviking-copilot.json`);
    assert.equal(sel.paths.mcp, `${home}\\.copilot\\mcp-config.json`);
    assert.equal(sel.paths.skills, `${home}\\.copilot\\skills`);
  }
  const { platform, sel } = win32Setup({ env: { COPILOT_HOME: "D:\\Copilot Home" } });
  assert.equal(sel.paths.hooks, "D:\\Copilot Home\\hooks\\openviking-copilot.json");
  assert.equal(sel.paths.mcp, "D:\\Copilot Home\\mcp-config.json");
  assert.equal(sel.paths.skills, "D:\\Copilot Home\\skills");
  // COPILOT_HOME also decides detection: the profile's .copilot does not exist here.
  assert.equal(detectHarness(platform, harness("copilot")).detected, false);
});

test("win32: every hook is the exec form, with node.exe pinned and the ids in env", () => {
  for (const home of WIN_HOMES) {
    const { files } = renderWin32(home);
    const root = `${home.replaceAll("\\", "/")}/.openviking/agent-integrations/copilot`;
    const events = [];
    eachHandler(files.hooks, (event, handler) => {
      events.push(event);
      // Copilot refuses exec mixed with a shell field.
      for (const key of ["command", "bash", "powershell"]) assert.equal(key in handler, false, `${event} has ${key}`);
      assert.equal(handler.type, "command");
      assert.equal(handler.exec, "C:/Program Files/nodejs/node.exe");
      // One argv element per path: the space and the CJK name need no quoting.
      const script = event === "preToolUse" ? "uri-guard.mjs" : "hook.mjs";
      assert.equal(handler.args[0], `${root}/scripts/${script}`);
      assert.equal(handler.args.at(-1), "copilot");
      if (script === "hook.mjs") assert.equal(handler.args[1], event);
      assert.deepEqual(Object.keys(handler.env), OUR_ENV);
      assert.equal(handler.env.OPENVIKING_HOOK_SOURCE, "copilot");
      assert.equal(typeof handler.timeoutSec, "number");
    });
    assert.deepEqual(events, ["sessionStart", "userPromptSubmitted", "preToolUse", "agentStop", "preCompact", "sessionEnd"]);
    const server = files.mcp.mcpServers.openviking;
    assert.equal(server.command, "C:/Program Files/nodejs/node.exe");
    assert.deepEqual(server.args, [`${root}/servers/mcp-proxy.mjs`]);
    assert.equal(server.env.OPENVIKING_INTEGRATION_ID, "openviking-memory");
  }
});

test("win32: the module's registrations pin node.exe by its absolute path", (t) => {
  const home = WIN_HOMES[1];
  const { ctx, sel } = win32Setup({ home });
  const saved = { ...deps };
  t.after(() => Object.assign(deps, saved));
  deps.templateRoot = () => TEMPLATES;
  const hooks = copilot.registrations(ctx, sel).filter((reg) => reg.role === "hook");
  assert.equal(hooks.length, 6);
  for (const reg of hooks) {
    assert.equal(reg.form, "exec");
    assert.equal(reg.command, "C:/Program Files/nodejs/node.exe");
    assert.match(reg.args[0], /^C:\/Users\/张三\/\.openviking\/agent-integrations\/copilot\/scripts\//u);
  }
});

test("win32: validation accepts the exec form and smoke-runs sessionStart without a shell", async (t) => {
  const home = WIN_HOMES[1];
  const root = `${home}\\.openviking\\agent-integrations\\copilot`;
  const { files: rendered } = renderWin32(home);
  const files = {
    [`${home}\\.copilot\\hooks\\openviking-copilot.json`]: JSON.stringify(rendered.hooks, null, 2),
    [`${home}\\.copilot\\mcp-config.json`]: JSON.stringify(rendered.mcp, null, 2),
  };
  for (const file of ["scripts\\hook.mjs", "scripts\\uri-guard.mjs", "integration.json", "lib\\agent-hook-runtime.mjs"]) {
    files[`${root}\\${file}`] = "";
  }
  for (const skill of HOST_SKILLS) files[`${home}\\.copilot\\skills\\${skill}\\SKILL.md`] = "";
  const { ctx, sel } = win32Setup({ home, files });
  ctx.confirm();
  const saved = { ...deps };
  t.after(() => Object.assign(deps, saved));
  deps.templateRoot = () => TEMPLATES;
  const smoked = [];
  deps.runRegistration = async (registration, options) => {
    smoked.push({ registration, options });
    return { code: 0 };
  };
  assert.deepEqual(await copilot.validate(ctx, sel), { level: "ok", agentFatal: false, problems: [] });
  assert.deepEqual(ctx.records.calls.map((call) => call.argv), [
    [WIN_NODE, "--check", `${root}\\scripts\\hook.mjs`],
    [WIN_NODE, "--check", `${root}\\scripts\\uri-guard.mjs`],
  ]);
  assert.equal(smoked.length, 1);
  const { registration, options } = smoked[0];
  assert.equal(registration.form, "exec");
  assert.equal(registration.command, "C:/Program Files/nodejs/node.exe");
  assert.deepEqual(registration.args, [`${home.replaceAll("\\", "/")}/.openviking/agent-integrations/copilot/scripts/hook.mjs`, "sessionStart", "copilot"]);
  assert.equal(registration.env.OPENVIKING_HOOK_SOURCE, "copilot");
  assert.equal(options.env.OPENVIKING_MEMORY_ENABLED, "0");
  assert.equal(options.platform.os, "win32");

  // A hooks file that names other scripts is not ours, whatever the env says.
  files[`${home}\\.copilot\\hooks\\openviking-copilot.json`] = JSON.stringify({ hooks: { sessionStart: [{ exec: "node", args: ["x.mjs"], env: { OPENVIKING_INTEGRATION_ID: "openviking-memory" } }] } });
  const again = win32Setup({ home, files });
  again.ctx.confirm();
  assert.equal((await copilot.validate(again.ctx, again.sel)).level, "fail");
});

test("win32: next steps are PowerShell commands that keep the profile name out of the literal", () => {
  for (const home of WIN_HOMES) {
    const { ctx, sel } = win32Setup({ home });
    const step = copilot.nextSteps(ctx, sel);
    assert.equal(step.next, "start a new Copilot session");
    assert.equal(step.verify, 'node "$env:USERPROFILE\\.openviking\\agent-integrations\\copilot\\scripts\\ov-memory-doctor.mjs"');
    assert.equal(step.uninstall,
      '& ([scriptblock]::Create((irm https://docs.openviking.ai/dl/memory-plugin-shared/install.ps1))) --uninstall --yes --harness copilot');
  }
});

test("win32: the other-hook-file scan matches our file in any letter case", () => {
  const home = WIN_HOMES[1];
  const dir = `${home}\\.copilot\\hooks`;
  const files = {
    [`${dir}\\OpenViking-Copilot.json`]: '{"env":{"OPENVIKING_INTEGRATION_ID":"openviking-memory"}}',
    [`${dir}\\旧的 openviking.json`]: '{"note":"OpenViking"}',
    [`${dir}\\theirs.json`]: '{"hooks":{}}',
  };
  const { ctx } = win32Setup({ home, files });
  assert.deepEqual(otherOpenVikingHookFiles(ctx, `${dir}\\openviking-copilot.json`), [`${dir}\\旧的 openviking.json`]);
});

test("win32 form: re-install is byte-stable, foreign entries stay, uninstall takes only ours", (t) => {
  // The exec-form merge and ownership run in host-json-config.mjs; a POSIX temp
  // dir serves because the win32 renderer only turns paths into forward slashes.
  const base = fs.mkdtempSync(path.join(tmpdir(), "ov-copilot-win32-"));
  t.after(() => fs.rmSync(base, { recursive: true, force: true }));
  const hooksPath = path.join(base, "hooks", "openviking-copilot.json");
  const mcpPath = path.join(base, "mcp-config.json");
  const root = path.join(base, "agent-integrations", "copilot");
  fs.mkdirSync(path.dirname(hooksPath), { recursive: true });
  fs.mkdirSync(root, { recursive: true });
  const mine = { type: "command", bash: "echo mine", powershell: "Write-Output mine" };
  // A BOM, as Windows PowerShell 5.1 editors save it.
  fs.writeFileSync(hooksPath, `\uFEFF${JSON.stringify({ version: 1, hooks: { sessionStart: [mine] } })}`);
  fs.writeFileSync(mcpPath, JSON.stringify({ mcpServers: { other: { command: "other-server" } } }));
  const write = () => hostJsonConfig.writeHostJsonConfigs({ kind: "copilot", clientId: "copilot", hooksPath, mcpPath, root,
    nodeBin: WIN_NODE, sourceMode: "", os: "win32", home: WIN_HOMES[0], templateRoot: TEMPLATES });

  write();
  const first = fs.readFileSync(hooksPath, "utf8");
  assert.equal(first.charCodeAt(0), "{".charCodeAt(0));
  const hooks = JSON.parse(first);
  assert.deepEqual(hooks.hooks.sessionStart[0], mine);
  assert.equal(hooks.hooks.sessionStart.length, 2);
  assert.equal(hooks.hooks.sessionStart[1].exec, "C:/Program Files/nodejs/node.exe");
  write();
  assert.equal(fs.readFileSync(hooksPath, "utf8"), first);
  assert.ok(JSON.parse(fs.readFileSync(mcpPath, "utf8")).mcpServers.other);

  hostJsonConfig.removeHostJsonConfigs({ hooksPath, mcpPath, os: "win32" });
  assert.deepEqual(JSON.parse(fs.readFileSync(hooksPath, "utf8")).hooks, { sessionStart: [mine] });
  assert.deepEqual(Object.keys(JSON.parse(fs.readFileSync(mcpPath, "utf8")).mcpServers), ["other"]);
});
