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
import { deps } from "./cursor.mjs";
import trae, { legacyMcpPath } from "./trae.mjs";

// Skipped on Windows: this drives the POSIX branch (os "linux") over the real
// file system, whose paths are Windows paths there. Linux runs it; the win32
// tests in this file cover the Windows branch.
const POSIX_ON_DISK = { skip: process.platform === "win32" && "the POSIX branch over a Windows file system" };

const EXAMPLES = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..", "..", "..");
const WIN_HOME = "C:\\Users\\Jane O'Doe 张三";

function quietIo(lines = []) {
  const stream = { write: (text) => lines.push(text) };
  return { stdout: stream, stderr: stream, color: false };
}

function selection(platform, id) {
  const spec = harness(id);
  return { id, publicId: id, spec, bin: null, label: spec.label, paths: resolveHarnessPaths(platform, spec) };
}

/** Assemble by copying the checkout's hook plugin with only this host's directory (install.sh:2766-2795). */
function useCheckoutAssemble(t) {
  const saved = { ...deps };
  t.after(() => Object.assign(deps, saved));
  deps.assemble = async (ctx, { host, destName }) => {
    const source = path.join(EXAMPLES, "agent-hook-plugin");
    const dest = ctx.paths.integration(destName);
    ctx.remove(dest);
    ctx.copyDir(source, dest, {
      filter: (file) => {
        const rel = path.relative(source, file).split(path.sep);
        if (["node_modules", ".git", ".claude-plugin", ".codex-plugin", "hooks", "commands", "mods"].includes(rel[0])) return false;
        return !(rel[0] === "hosts" && rel.length === 2 && rel[1] !== host && fs.statSync(file).isDirectory());
      },
    });
    return dest;
  };
}

function realSetup(t, id, lines = []) {
  const home = fs.mkdtempSync(path.join(tmpdir(), `ov-${id}-`));
  t.after(() => fs.rmSync(home, { recursive: true, force: true }));
  const platform = createPlatform({ os: "linux", env: { ...process.env, HOME: home, OPENVIKING_HOME: "", OPENVIKING_INSTALL_SITE: "" } });
  const bundle = { mode: "dev", root: EXAMPLES, plannedRoot: EXAMPLES, ensure: async () => EXAMPLES };
  const ctx = createContext({ platform, io: quietIo(lines), bundle, state: { sourceMode: "dev" } });
  useCheckoutAssemble(t);
  return { home, ctx, sel: selection(platform, id) };
}

test("TRAE and TRAE CN keep install.sh's MCP location per OS", () => {
  const linux = createPlatform({ os: "linux", env: { HOME: "/home/u" } });
  const darwin = createPlatform({ os: "darwin", env: { HOME: "/Users/u" } });
  const win = createPlatform({ os: "win32", env: { USERPROFILE: WIN_HOME, APPDATA: `${WIN_HOME}\\AppData\\Roaming` } });
  assert.equal(selection(linux, "trae").paths.mcp, "/home/u/.trae/mcp.json");
  assert.equal(selection(linux, "trae-cn").paths.mcp, "/home/u/.trae-cn/mcp.json");
  assert.equal(selection(darwin, "trae").paths.mcp, "/Users/u/Library/Application Support/Trae/User/mcp.json");
  assert.equal(selection(darwin, "trae-cn").paths.mcp, "/Users/u/Library/Application Support/Trae CN/User/mcp.json");
  // Hooks stay in the profile, MCP is under %APPDATA%.
  assert.equal(selection(win, "trae").paths.hooks, `${WIN_HOME}\\.trae\\hooks.json`);
  assert.equal(selection(win, "trae").paths.mcp, `${WIN_HOME}\\AppData\\Roaming\\Trae\\User\\mcp.json`);
  assert.equal(selection(win, "trae-cn").paths.mcp, `${WIN_HOME}\\AppData\\Roaming\\Trae CN\\User\\mcp.json`);
  assert.equal(selection(win, "trae-cn").paths.skills, `${WIN_HOME}\\.trae-cn\\skills`);
});

test("win32: plan and detection of the installed apps", () => {
  const env = { USERPROFILE: WIN_HOME, APPDATA: `${WIN_HOME}\\AppData\\Roaming`, LOCALAPPDATA: `${WIN_HOME}\\AppData\\Local`, PATH: "" };
  const probe = memoryProbe({ dirs: [`${WIN_HOME}\\AppData\\Local\\Programs\\Trae CN`], caseInsensitive: true, pathFlavour: path.win32 });
  const platform = createPlatform({ os: "win32", env, probe });
  assert.equal(detectHarness(platform, harness("trae")).detected, false);
  assert.deepEqual(detectHarness(platform, harness("trae-cn")), { detected: true, via: `${WIN_HOME}\\AppData\\Local\\Programs\\Trae CN` });

  const ctx = createContext({ platform, io: quietIo() });
  const sel = selection(platform, "trae-cn");
  trae.plan(ctx, sel);
  assert.deepEqual(ctx.records.plan[0], {
    harness: "trae-cn",
    label: "TRAE CN",
    paths: [
      `${WIN_HOME}\\.trae-cn\\hooks.json`,
      `${WIN_HOME}\\AppData\\Roaming\\Trae CN\\User\\mcp.json`,
      `${WIN_HOME}\\.openviking\\agent-integrations\\trae-cn`,
      ...HOST_SKILLS.map((skill) => `${WIN_HOME}\\.trae-cn\\skills\\${skill}`),
    ],
    commands: [],
  });
  const step = trae.nextSteps(ctx, sel);
  assert.equal(step.title, "TRAE CN");
  assert.equal(step.next, "restart TRAE CN");
  assert.match(step.uninstall, / --uninstall --yes --harness trae-cn$/u);
});

test("install, validate and uninstall TRAE and TRAE CN side by side", POSIX_ON_DISK, async (t) => {
  const lines = [];
  const { home, ctx } = realSetup(t, "trae", lines);
  const sels = ["trae", "trae-cn"].map((id) => selection(ctx.platform, id));
  ctx.confirm();
  for (const sel of sels) assert.deepEqual(await trae.install(ctx, sel), { status: "done" });
  for (const id of ["trae", "trae-cn"]) {
    const hooks = fs.readFileSync(path.join(home, `.${id}`, "hooks.json"), "utf8");
    assert.match(hooks, new RegExp(`OPENVIKING_HOOK_SOURCE='${id}'.*session-start ${id} # openviking-memory`, "u"));
    const mcp = JSON.parse(fs.readFileSync(path.join(home, `.${id}`, "mcp.json"), "utf8"));
    assert.equal(mcp.mcpServers.openviking.env.OPENVIKING_HOOK_SOURCE, id);
    assert.ok(fs.existsSync(path.join(home, `.${id}`, "skills", "ov-memory-doctor", "SKILL.md")));
    assert.ok(fs.existsSync(path.join(home, ".openviking", `${id}-skill-ownership`, "ov-memory-doctor.json")));
    assert.ok(lines.some((line) => line.includes(`${id} hooks: ${path.join(home, `.${id}`, "hooks.json")}`)));
  }
  for (const sel of sels) assert.equal((await trae.validate(ctx, sel)).level, "ok");

  assert.deepEqual(await trae.uninstall(ctx, sels[0]), { status: "done" });
  assert.equal(fs.existsSync(path.join(home, ".openviking", "agent-integrations", "trae")), false);
  assert.ok(fs.existsSync(path.join(home, ".openviking", "agent-integrations", "trae-cn")), "TRAE CN is untouched");
  assert.deepEqual(JSON.parse(fs.readFileSync(path.join(home, ".trae", "mcp.json"), "utf8")).mcpServers, {});
  assert.ok(lines.some((line) => line.includes("Removed TRAE OpenViking hooks, MCP config and skills.")));
});

// ---------------------------------------------------------------------------
// win32, on Linux: pure decisions over an in-memory probe and file map
// ---------------------------------------------------------------------------

const SPACE_HOME = "C:\\Users\\Jane Doe";
const CJK_HOME = "C:\\Users\\张三";
const PROGRAM_NODE = "C:\\Program Files\\nodejs\\node.exe";

/** A win32 context; `files` maps native paths to text, `env` overrides the profile variables. */
function win32Setup(id, { home = SPACE_HOME, node = PROGRAM_NODE, files = {}, dirs = [], env, lang = "en" } = {}) {
  const winEnv = env || {
    USERPROFILE: home, APPDATA: `${home}\\AppData\\Roaming`, LOCALAPPDATA: `${home}\\AppData\\Local`,
    PATH: path.win32.dirname(node), PATHEXT: ".COM;.EXE;.BAT;.CMD",
  };
  const probe = memoryProbe({ files: [node, ...Object.keys(files)], dirs, caseInsensitive: true, pathFlavour: path.win32 });
  const platform = createPlatform({ os: "win32", env: winEnv, execPath: node, probe });
  const fsImpl = {
    readFileSync(file) {
      if (file in files) return files[file];
      throw Object.assign(new Error("ENOENT"), { code: "ENOENT" });
    },
    existsSync: (file) => probe.exists(file),
  };
  // `node --check` succeeds.
  const spawnImpl = () => {
    const child = new EventEmitter();
    child.stdout = new EventEmitter();
    child.stderr = new EventEmitter();
    child.stdin = { on() {}, end() { setImmediate(() => child.emit("close", 0)); } };
    return child;
  };
  const lines = [];
  const ctx = createContext({ platform, lang, io: quietIo(lines), fsImpl, spawnImpl, state: {} });
  return { platform, ctx, sel: selection(platform, id), lines };
}

/** The in-memory integration holds no templates; the checkout's are the same files. */
function useCheckoutTemplates(t) {
  const saved = { ...deps };
  t.after(() => Object.assign(deps, saved));
  deps.templateRoot = () => path.join(EXAMPLES, "agent-hook-plugin");
}

test("win32: hooks and skills in the profile, MCP under %APPDATA%, for a name with a space or CJK", () => {
  for (const home of [SPACE_HOME, CJK_HOME]) {
    for (const [id, appDir] of [["trae", "Trae"], ["trae-cn", "Trae CN"]]) {
      const { sel } = win32Setup(id, { home });
      assert.equal(sel.paths.hooks, `${home}\\.${id}\\hooks.json`);
      assert.equal(sel.paths.mcp, `${home}\\AppData\\Roaming\\${appDir}\\User\\mcp.json`);
      assert.equal(sel.paths.skills, `${home}\\.${id}\\skills`);
    }
  }
  // A roaming profile moves %APPDATA%; without it the default location under the profile.
  const moved = win32Setup("trae", { env: { USERPROFILE: SPACE_HOME, APPDATA: "D:\\Roaming\\Jane Doe" } });
  assert.equal(moved.sel.paths.mcp, "D:\\Roaming\\Jane Doe\\Trae\\User\\mcp.json");
  const unset = win32Setup("trae-cn", { env: { USERPROFILE: CJK_HOME } });
  assert.equal(unset.sel.paths.mcp, `${CJK_HOME}\\AppData\\Roaming\\Trae CN\\User\\mcp.json`);
});

test("win32: detection by install dir, app data or the hooks dir, never TRAE CN for TRAE", () => {
  const local = `${CJK_HOME}\\AppData\\Local`;
  const roaming = `${CJK_HOME}\\AppData\\Roaming`;
  const cases = [
    [[`${local}\\Programs\\TRAE`], true, false],
    [[`${roaming}\\Trae`], true, false],
    [[`${CJK_HOME}\\.trae`], true, false],
    [[`${local}\\Programs\\Trae CN`], false, true],
    [[`${roaming}\\Trae CN`], false, true],
    [[`${CJK_HOME}\\.trae-cn`], false, true],
  ];
  for (const [dirs, trae_, traeCn] of cases) {
    const { platform } = win32Setup("trae", { home: CJK_HOME, dirs });
    assert.equal(detectHarness(platform, harness("trae")).detected, trae_, `trae from ${dirs}`);
    assert.equal(detectHarness(platform, harness("trae-cn")).detected, traeCn, `trae-cn from ${dirs}`);
  }
});

test("win32: the mcp.json install.sh wrote through Git Bash is planned and cleaned only when present", () => {
  const legacy = `${SPACE_HOME}\\.trae\\mcp.json`;
  const absent = win32Setup("trae");
  assert.equal(legacyMcpPath(absent.ctx, absent.sel), legacy);
  trae.plan(absent.ctx, absent.sel);
  assert.ok(!absent.ctx.records.plan[0].paths.includes(legacy));

  const present = win32Setup("trae", { files: { [legacy]: "{}" } });
  trae.plan(present.ctx, present.sel);
  assert.deepEqual(present.ctx.records.plan[0].paths.slice(0, 4), [
    `${SPACE_HOME}\\.trae\\hooks.json`,
    `${SPACE_HOME}\\AppData\\Roaming\\Trae\\User\\mcp.json`,
    `${SPACE_HOME}\\.openviking\\agent-integrations\\trae`,
    legacy,
  ]);

  // macOS and Linux keep install.sh's plan: that path is the real one there, or unused.
  const linux = createPlatform({ os: "linux", env: { HOME: "/home/u" } });
  assert.equal(legacyMcpPath(createContext({ platform: linux }), selection(linux, "trae")), null);
});

test("win32: the hook literal names the runtime and node through $env:USERPROFILE when they are under the profile", (t) => {
  useCheckoutTemplates(t);
  const hooks = (setup) => trae.registrations(setup.ctx, setup.sel).filter((reg) => reg.role === "hook");

  // node in Program Files: pinned, single-quoted; the profile name never appears.
  const pinned = hooks(win32Setup("trae", { home: SPACE_HOME }));
  assert.deepEqual(pinned.map((reg) => [reg.event, reg.form, reg.command]), [
    ["SessionStart", "powershell", "& 'C:/Program Files/nodejs/node.exe' \"$env:USERPROFILE/.openviking/agent-integrations/trae/scripts/hook.mjs\" session-start trae"],
    ["UserPromptSubmit", "powershell", "& 'C:/Program Files/nodejs/node.exe' \"$env:USERPROFILE/.openviking/agent-integrations/trae/scripts/hook.mjs\" user-prompt-submit trae"],
    ["PreToolUse", "powershell", "& 'C:/Program Files/nodejs/node.exe' \"$env:USERPROFILE/.openviking/agent-integrations/trae/scripts/uri-guard.mjs\" trae"],
    ["PostCompact", "powershell", "& 'C:/Program Files/nodejs/node.exe' \"$env:USERPROFILE/.openviking/agent-integrations/trae/scripts/hook.mjs\" post-compact trae"],
    ["Stop", "powershell", "& 'C:/Program Files/nodejs/node.exe' \"$env:USERPROFILE/.openviking/agent-integrations/trae/scripts/hook.mjs\" stop trae"],
  ]);

  // The launcher's private Node under a CJK profile: pinned through $env:USERPROFILE, no CJK in the literal.
  const cjkNode = `${CJK_HOME}\\AppData\\Local\\OpenViking\\node\\node.exe`;
  const cjk = win32Setup("trae-cn", { home: CJK_HOME, node: cjkNode });
  const bare = hooks(cjk);
  assert.equal(bare[0].command, "& \"$env:USERPROFILE/AppData/Local/OpenViking/node/node.exe\" \"$env:USERPROFILE/.openviking/agent-integrations/trae-cn/scripts/hook.mjs\" session-start trae-cn");
  for (const reg of [...pinned, ...bare]) {
    assert.doesNotMatch(reg.command, /Jane Doe|张三|\\/u);
    assert.match(reg.command, /agent-integrations\/trae(-cn)?\/scripts\/(hook|uri-guard)\.mjs/u, "the doctor's marker");
  }

  // MCP stays command + args, forward slashes, the client in the env.
  const mcp = trae.registrations(cjk.ctx, cjk.sel).find((reg) => reg.role === "mcp");
  assert.equal(mcp.form, "exec");
  assert.equal(mcp.command, "C:/Users/张三/AppData/Local/OpenViking/node/node.exe");
  assert.deepEqual(mcp.args, ["C:/Users/张三/.openviking/agent-integrations/trae-cn/servers/mcp-proxy.mjs"]);
  assert.equal(mcp.env.OPENVIKING_HOOK_SOURCE, "trae-cn");
});

test("win32: validation accepts the PowerShell literal and smoke-runs SessionStart the way TRAE runs it", async (t) => {
  useCheckoutTemplates(t);
  const root = `${CJK_HOME}\\.openviking\\agent-integrations\\trae-cn`;
  const hooksFile = `${CJK_HOME}\\.trae-cn\\hooks.json`;
  const mcpFile = `${CJK_HOME}\\AppData\\Roaming\\Trae CN\\User\\mcp.json`;
  const literal = (script, args) => `& 'C:/Program Files/nodejs/node.exe' "$env:USERPROFILE/.openviking/agent-integrations/trae-cn/scripts/${script}" ${args}`;
  const files = {
    [hooksFile]: JSON.stringify({ hooks: {
      SessionStart: [{ hooks: [{ type: "command", command: literal("hook.mjs", "session-start trae-cn") }] }],
      PreToolUse: [{ hooks: [{ type: "command", command: literal("uri-guard.mjs", "trae-cn") }] }],
    } }),
    [mcpFile]: JSON.stringify({ mcpServers: { openviking: { args: ["C:/Users/张三/.openviking/agent-integrations/trae-cn/servers/mcp-proxy.mjs"] } } }),
  };
  for (const file of ["scripts\\hook.mjs", "scripts\\uri-guard.mjs", "integration.json", "lib\\agent-hook-runtime.mjs"]) {
    files[`${root}\\${file}`] = "";
  }
  for (const skill of HOST_SKILLS) files[`${CJK_HOME}\\.trae-cn\\skills\\${skill}\\SKILL.md`] = "";
  const { ctx, sel, lines } = win32Setup("trae-cn", { home: CJK_HOME, files });
  ctx.confirm();
  const smoked = [];
  deps.runRegistration = async (registration, options) => {
    smoked.push({ registration, env: options.env });
    return { code: 0 };
  };
  assert.deepEqual(await trae.validate(ctx, sel), { level: "ok", agentFatal: false, problems: [] });
  assert.deepEqual(ctx.records.calls.map((call) => call.argv), [
    [PROGRAM_NODE, "--check", `${root}\\scripts\\hook.mjs`],
    [PROGRAM_NODE, "--check", `${root}\\scripts\\uri-guard.mjs`],
  ]);
  assert.equal(smoked.length, 1);
  assert.equal(smoked[0].registration.form, "powershell");
  assert.equal(smoked[0].registration.event, "SessionStart");
  assert.match(smoked[0].registration.command, / session-start trae-cn$/u);
  assert.equal(smoked[0].env.OPENVIKING_MEMORY_ENABLED, "0");
  assert.ok(lines.some((line) => line.includes("trae-cn: hooks, MCP and skills are configured")));

  // MCP in the profile's .trae-cn (where Git Bash's install.sh put it) is not where TRAE CN reads it.
  const misplaced = { ...files, [`${CJK_HOME}\\.trae-cn\\mcp.json`]: files[mcpFile] };
  delete misplaced[mcpFile];
  const wrong = win32Setup("trae-cn", { home: CJK_HOME, files: misplaced });
  assert.equal((await trae.validate(wrong.ctx, wrong.sel)).level, "fail");
});

test("win32: next steps are PowerShell-safe, en and zh", () => {
  const { ctx, sel } = win32Setup("trae");
  assert.deepEqual(trae.nextSteps(ctx, sel), {
    harness: "trae",
    title: "TRAE",
    next: "restart TRAE",
    updates: "re-run this installer",
    verify: 'node "$env:USERPROFILE\\.openviking\\agent-integrations\\trae\\scripts\\ov-memory-doctor.mjs"',
    uninstall: '& ([scriptblock]::Create((irm https://docs.openviking.ai/dl/memory-plugin-shared/install.ps1))) --uninstall --yes --harness trae',
  });
  const zh = win32Setup("trae-cn", { home: CJK_HOME, lang: "zh" });
  const step = trae.nextSteps(zh.ctx, zh.sel);
  assert.equal(step.next, "重启 TRAE CN");
  assert.equal(step.updates, "重新运行本安装脚本");
  assert.doesNotMatch(`${step.verify} ${step.uninstall}`, /张三/u);
});
