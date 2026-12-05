import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { existsSync, mkdirSync, mkdtempSync, readFileSync, readdirSync, rmSync, statSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import test from "node:test";
import { fileURLToPath, pathToFileURL } from "node:url";

import { ownsHook } from "../../lib/install/host-json-config.mjs";
import { harness } from "../catalog.mjs";
import { WriteBeforeConfirmError, createContext } from "../context.mjs";
import { detectHarness, resolveHarnessPaths } from "../detect.mjs";
import { copyTree, createPlatform, memoryProbe } from "../platform.mjs";
import {
  antigravityFindsNode, antigravityNext, createAntigravityHost, launcherSource, parseVersion, quotedNodeNotice, renderAntigravityPlugin, userHasOpenVikingServer,
} from "./antigravity.mjs";

const HERE = path.dirname(fileURLToPath(import.meta.url));
const EXAMPLES = path.resolve(HERE, "..", "..", "..");
const INSTALL_SH = path.join(EXAMPLES, "memory-plugin-shared", "install.sh");
const LIB = path.join(EXAMPLES, "memory-plugin-shared", "lib", "install");
const HOST_SRC = path.join(EXAMPLES, "agent-hook-plugin", "hosts", "antigravity");
const TEMPLATE = JSON.parse(readFileSync(path.join(HOST_SRC, "hooks.json"), "utf8"));
const SPEC = harness("antigravity");

// A stand-in for the assembled runtime: the real host files, a hook that
// exits with $FAKE_HOOK_EXIT (0 by default) and records how it was started.
function writeFakeRuntime(root) {
  mkdirSync(path.join(root, "hosts"), { recursive: true });
  // Not fs.cpSync: on Windows, Node 22's leaves nothing under a non-ASCII path.
  copyTree(createPlatform(), HOST_SRC, path.join(root, "hosts", "antigravity"));
  writeFileSync(path.join(root, "plugin.json"), JSON.stringify({ name: "openviking-memory", version: "9.8.7" }));
  const hook = [
    'import fs from "node:fs";',
    "const input = fs.readFileSync(0, \"utf8\");",
    "if (process.env.FAKE_HOOK_LOG) fs.appendFileSync(process.env.FAKE_HOOK_LOG, JSON.stringify({ argv: process.argv.slice(2), input, id: process.env.OPENVIKING_INTEGRATION_ID, enabled: process.env.OPENVIKING_MEMORY_ENABLED }) + \"\\n\");",
    "process.exit(Number(process.env.FAKE_HOOK_EXIT || 0));",
    "",
  ].join("\n");
  for (const file of ["scripts/hook.mjs", "scripts/uri-guard.mjs"]) {
    mkdirSync(path.dirname(path.join(root, file)), { recursive: true });
    writeFileSync(path.join(root, file), hook);
  }
  for (const file of ["servers/mcp-proxy.mjs", "lib/agent-hook-runtime.mjs"]) {
    mkdirSync(path.dirname(path.join(root, file)), { recursive: true });
    writeFileSync(path.join(root, file), "export {};\n");
  }
  mkdirSync(path.join(root, "skills", "openviking-memory"), { recursive: true });
  writeFileSync(path.join(root, "skills", "openviking-memory", "SKILL.md"), "# skill\n");
}

// A home with a space, an apostrophe and CJK, under a plain temp parent.
function tempHome(t) {
  const parent = mkdtempSync(path.join(tmpdir(), "ov-antigravity-"));
  t.after(() => rmSync(parent, { recursive: true, force: true }));
  const home = path.join(parent, "Jane O'Doe 张三");
  mkdirSync(home);
  return home;
}

function setup(t, { env = {}, lang = "en" } = {}) {
  const home = tempHome(t);
  const out = [];
  const io = { stdout: { write: (s) => out.push(s) }, stderr: { write: (s) => out.push(s) }, color: false };
  const platform = createPlatform({ env: { ...process.env, HOME: home, USERPROFILE: home, OPENVIKING_HOME: "", ...env } });
  const ctx = createContext({ platform, lang, io, state: { sourceMode: "archive" } });
  const sel = { id: "antigravity", publicId: "antigravity", spec: SPEC, bin: null, label: "Antigravity", paths: resolveHarnessPaths(platform, SPEC) };
  const assembled = [];
  const host = createAntigravityHost({
    async assembleAgentIntegration(context, { host: name, destName }) {
      assembled.push(name);
      const root = context.paths.integration(destName);
      writeFakeRuntime(root);
      return root;
    },
    now: () => new Date("2026-12-04T01:02:03.000Z"),
  });
  return { home, ctx, sel, host, out, platform };
}

function readTree(dir) {
  const out = {};
  const visit = (rel) => {
    const full = path.join(dir, rel);
    if (statSync(full).isDirectory()) {
      for (const name of readdirSync(full).sort()) visit(path.join(rel, name));
    } else {
      out[rel] = readFileSync(full, "utf8");
    }
  };
  visit("");
  return out;
}

// install.sh's heredoc writes the POSIX plugin; on Windows the engine writes the
// win32 one, which the win32 tests below and the registration goldens pin.
test("POSIX install writes exactly what install.sh's inline Node writes", { skip: process.platform === "win32" && "install.sh output is POSIX-only" }, async (t) => {
  const engine = setup(t);
  engine.ctx.confirm();
  assert.deepEqual(await engine.host.install(engine.ctx, engine.sel), { status: "done" });

  // install.sh side: the same assembled runtime, then its heredoc verbatim.
  const shHome = tempHome(t);
  const shRoot = path.join(shHome, ".openviking", "agent-integrations", "antigravity");
  writeFakeRuntime(shRoot);
  const script = /install_antigravity\(\) \{[\s\S]*?<<'NODE' \|\| return 1\n([\s\S]*?)\nNODE\n/u.exec(readFileSync(INSTALL_SH, "utf8"))[1];
  const shPlugin = path.join(shHome, ".gemini", "config", "plugins", "openviking-memory");
  const run = spawnSync(process.execPath, ["--input-type=module", "-", shRoot, shPlugin, process.execPath, "archive", LIB,
    path.join(shHome, ".gemini", "config", "mcp_config.json")], { input: script, encoding: "utf8" });
  assert.equal(run.status, 0, run.stderr);

  // Both homes end in the same awkward name, so only the plain parent differs.
  const normalise = (tree, home) => Object.fromEntries(Object.entries(tree).map(([k, v]) => [k, v.split(path.dirname(home)).join("<TMP>")]));
  assert.deepEqual(normalise(readTree(engine.sel.paths.plugin), engine.home), normalise(readTree(shPlugin), shHome));
  const integration = (home) => {
    const value = JSON.parse(readFileSync(path.join(home, ".openviking", "agent-integrations", "antigravity", "integration.json"), "utf8"));
    return JSON.parse(JSON.stringify({ ...value, installedAt: "<TIME>", updatedAt: "<TIME>" }).split(path.dirname(home)).join("<TMP>"));
  };
  assert.deepEqual(integration(engine.home), integration(shHome));
  // Nothing staged is left beside plugins/.
  assert.deepEqual(readdirSync(path.join(engine.home, ".gemini", "config")).sort(), ["plugins"]);
});

test("nothing is written before confirm", async (t) => {
  const { ctx, sel, host, home } = setup(t);
  // The fake assemble writes the runtime itself; the plugin dir stays untouched.
  await assert.rejects(host.install(ctx, sel), WriteBeforeConfirmError);
  assert.equal(existsSync(path.join(home, ".gemini")), false);
});

test("a foreign plugin directory is refused and kept; a user MCP server is not doubled", async (t) => {
  const { ctx, sel, host, out } = setup(t);
  ctx.confirm();
  mkdirSync(sel.paths.plugin, { recursive: true });
  writeFileSync(path.join(sel.paths.plugin, "hooks.json"), "{\"mine\": {}}\n");
  assert.deepEqual(await host.install(ctx, sel), { status: "failed", fatal: true });
  assert.match(out.join(""), /is not an OpenViking plugin/u);
  assert.equal(readFileSync(path.join(sel.paths.plugin, "hooks.json"), "utf8"), "{\"mine\": {}}\n");

  rmSync(sel.paths.plugin, { recursive: true });
  writeFileSync(sel.paths.userMcp, "{\n  // mine\n  \"mcpServers\": { \"OpenViking-cloud\": { \"url\": \"x\" } }\n}\n");
  assert.deepEqual(await host.install(ctx, sel), { status: "done" });
  assert.equal(existsSync(path.join(sel.paths.plugin, "mcp_config.json")), false);
  const integration = JSON.parse(readFileSync(path.join(ctx.paths.integration("antigravity"), "integration.json"), "utf8"));
  assert.deepEqual(integration.capabilities, ["hooks", "skills"]);
  assert.equal("mcpConfig" in integration, false);
});

test("validate smoke-runs the rendered SessionStart command; a failing hook is fatal", async (t) => {
  const { ctx, sel, host, home } = setup(t);
  ctx.confirm();
  await host.install(ctx, sel);
  const log = path.join(home, "hook.log");
  // The env is frozen into the platform, so each run gets its own context.
  const ctxLogged = createContext({
    platform: createPlatform({ env: { ...ctx.platform.env, FAKE_HOOK_LOG: log } }),
    io: { stdout: { write() {} }, stderr: { write() {} } },
    state: ctx.state,
  });
  assert.deepEqual(await host.validate(ctxLogged, sel), { level: "ok", agentFatal: false, problems: [] });
  const [entry] = readFileSync(log, "utf8").trim().split("\n").map((line) => JSON.parse(line));
  assert.deepEqual(entry, { argv: ["session-start", "antigravity"], input: "{}", id: "openviking-memory", enabled: "0" });

  const failing = createContext({
    platform: createPlatform({ env: { ...ctx.platform.env, FAKE_HOOK_EXIT: "3" } }),
    io: { stdout: { write() {} }, stderr: { write() {} } },
    state: ctx.state,
  });
  const result = await host.validate(failing, sel);
  assert.equal(result.level, "fail");
  assert.equal(result.agentFatal, true);
});

test("uninstall removes our plugin and runtime, and keeps a foreign directory", async (t) => {
  const { ctx, sel, host, out } = setup(t);
  ctx.confirm();
  await host.install(ctx, sel);
  assert.deepEqual(await host.uninstall(ctx, sel), { status: "done" });
  assert.equal(existsSync(sel.paths.plugin), false);
  assert.equal(existsSync(ctx.paths.integration("antigravity")), false);
  assert.deepEqual(readdirSync(path.join(ctx.paths.home, ".gemini", "config", "plugins")), []);

  mkdirSync(sel.paths.plugin, { recursive: true });
  writeFileSync(path.join(sel.paths.plugin, "hooks.json"), "not json");
  await host.uninstall(ctx, sel);
  assert.equal(readFileSync(path.join(sel.paths.plugin, "hooks.json"), "utf8"), "not json");
  assert.match(out.join(""), /Left in place because OpenViking did not write it/u);
});

const WIN_HOME = "C:\\Users\\Jane O'Doe 张三";
function winPlatform({ nodeOnPath = true } = {}) {
  const files = nodeOnPath ? ["C:\\Program Files\\nodejs\\node.exe"] : [];
  return createPlatform({
    os: "win32",
    env: { USERPROFILE: WIN_HOME, PATH: nodeOnPath ? "C:\\Program Files\\nodejs" : "C:\\Windows", PATHEXT: ".COM;.EXE;.BAT;.CMD" },
    execPath: "C:\\Program Files\\nodejs\\node.exe",
    probe: memoryProbe({ files, caseInsensitive: true, pathFlavour: path.win32 }),
  });
}

test("win32 render: cmd-safe relative hook literal, launchers by file URL, forward-slash MCP paths", () => {
  const platform = winPlatform();
  const root = `${WIN_HOME}\\.openviking\\agent-integrations\\antigravity`;
  const pluginDir = `${WIN_HOME}\\.gemini\\config\\plugins\\openviking-memory`;
  const rendered = renderAntigravityPlugin({ platform, template: TEMPLATE, root, pluginDir, nodeBin: platform.nodeBin, version: "1.2.3" });
  const events = rendered.hooks["openviking-memory"];
  assert.equal(events.SessionStart[0].command, "node ./scripts/hook.mjs session-start antigravity");
  assert.equal(events.PreToolUse[0].matcher, "*");
  assert.equal(events.PreToolUse[0].hooks[0].command, "node ./scripts/uri-guard.mjs antigravity");
  // No quote, no path and no env prefix reaches cmd.exe.
  for (const reg of rendered.registrations.filter((r) => r.role === "hook")) {
    assert.doesNotMatch(reg.command, /["'%$\\]|OPENVIKING_/u);
    assert.equal(reg.form, "cmd");
    assert.equal(reg.cwd, pluginDir);
  }
  // Re-install and uninstall recognise the Windows form without the env prefix.
  assert.equal(ownsHook(rendered.hooks), true);
  assert.deepEqual(Object.keys(rendered.launchers).sort(), ["scripts/hook.mjs", "scripts/uri-guard.mjs"]);
  const launcher = rendered.launchers["scripts/hook.mjs"];
  assert.match(launcher, /process\.env\.OPENVIKING_INTEGRATION_ID = "openviking-memory";/u);
  assert.match(launcher, /OPENVIKING_INTEGRATION_VERSION = "1\.2\.3";/u);
  assert.ok(launcher.includes('await import("file:///C:/Users/Jane%20O\'Doe%20%E5%BC%A0%E4%B8%89/.openviking/agent-integrations/antigravity/scripts/hook.mjs");'));
  assert.deepEqual(rendered.mcp.mcpServers.openviking.command, "C:/Program Files/nodejs/node.exe");
  assert.deepEqual(rendered.mcp.mcpServers.openviking.args, ["C:/Users/Jane O'Doe 张三/.openviking/agent-integrations/antigravity/servers/mcp-proxy.mjs"]);

  const quoted = renderAntigravityPlugin({ platform, template: TEMPLATE, root, pluginDir, nodeBin: platform.nodeBin, version: "1.2.3", nodeOnPath: false });
  assert.equal(quoted.hooks["openviking-memory"].Stop[0].command, '"C:/Program Files/nodejs/node.exe" ./scripts/hook.mjs stop antigravity');
});

test("POSIX render keeps install.sh's env-prefixed literal", () => {
  const platform = createPlatform({ os: "linux", env: { HOME: "/home/Jane O'Doe 张三" }, probe: memoryProbe() });
  const root = "/home/Jane O'Doe 张三/.openviking/agent-integrations/antigravity";
  const rendered = renderAntigravityPlugin({ platform, template: TEMPLATE, root, pluginDir: "/p", nodeBin: "/usr/bin/node", version: "1.2.3" });
  assert.equal(rendered.hooks["openviking-memory"].SessionStart[0].command,
    "OPENVIKING_INTEGRATION_ID='openviking-memory' OPENVIKING_INTEGRATION_VERSION='1.2.3' OPENVIKING_HOOK_SOURCE='antigravity' "
    + "'/usr/bin/node' '/home/Jane O'\"'\"'Doe 张三/.openviking/agent-integrations/antigravity/scripts/hook.mjs' session-start antigravity # openviking-memory");
  assert.deepEqual(rendered.launchers, {});
});

test("the launcher sets the identity, keeps argv and runs the target", (t) => {
  const dir = mkdtempSync(path.join(tmpdir(), "ov-ag-launcher- '"));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  const target = path.join(dir, "real hook.mjs");
  writeFileSync(target, "process.stdout.write(JSON.stringify([process.argv.slice(2), process.env.OPENVIKING_INTEGRATION_ID, process.env.OPENVIKING_INTEGRATION_VERSION, process.env.OPENVIKING_HOOK_SOURCE]));\n");
  const launcher = path.join(dir, "hook.mjs");
  writeFileSync(launcher, launcherSource({ version: "1.2.3", target: pathToFileURL(target).href }));
  const run = spawnSync(process.execPath, [launcher, "session-start", "antigravity"], { encoding: "utf8" });
  assert.equal(run.status, 0, run.stderr);
  assert.deepEqual(JSON.parse(run.stdout), [["session-start", "antigravity"], "openviking-memory", "1.2.3", "antigravity"]);
});

test("small parsers: user MCP servers, agy versions", () => {
  assert.equal(userHasOpenVikingServer('{"mcpServers": {"my-openviking": {}}}'), true);
  assert.equal(userHasOpenVikingServer('{"mcpServers": {"other": {}}}'), false);
  assert.equal(userHasOpenVikingServer("not json"), false);
  assert.equal(userHasOpenVikingServer(null), false);
  assert.equal(parseVersion("agy version 1.5.10 (abc)"), "1.5.10");
  assert.equal(parseVersion("unknown"), null);
});

// The homes the brief names: a space, and a CJK user name.
const WIN_HOMES = ["C:\\Users\\Jane Doe", "C:\\Users\\张三"];
const NODE_EXE = "C:\\Program Files\\nodejs\\node.exe";
function winPlatformFor(home, { files = [], dirs = [], pathDirs = ["C:\\Program Files\\nodejs"] } = {}) {
  return createPlatform({
    os: "win32",
    env: { USERPROFILE: home, LOCALAPPDATA: `${home}\\AppData\\Local`, PATH: pathDirs.join(";"), PATHEXT: ".COM;.EXE;.BAT;.CMD" },
    execPath: NODE_EXE,
    probe: memoryProbe({ files: [NODE_EXE, ...files], dirs, caseInsensitive: true, pathFlavour: path.win32 }),
  });
}
const quietIo = { stdout: { write() {} }, stderr: { write() {} } };

for (const home of WIN_HOMES) {
  test(`win32 paths, detection, render and next steps for ${home}`, () => {
    const platform = winPlatformFor(home);
    const paths = resolveHarnessPaths(platform, SPEC);
    const pluginDir = `${home}\\.gemini\\config\\plugins\\openviking-memory`;
    // %USERPROFILE%\.gemini\config, shared by the app and agy (https://antigravity.google/docs/plugins.md).
    assert.equal(paths.plugin, pluginDir);
    assert.equal(paths.userMcp, `${home}\\.gemini\\config\\mcp_config.json`);
    const ctx = createContext({ platform, lang: "en", io: quietIo, state: { sourceMode: "archive" } });
    const root = ctx.paths.integration("antigravity");
    assert.equal(root, `${home}\\.openviking\\agent-integrations\\antigravity`);

    const rendered = renderAntigravityPlugin({ platform, template: TEMPLATE, root, pluginDir, nodeBin: platform.nodeBin, version: "1.2.3" });
    const events = rendered.hooks["openviking-memory"];
    // The user name never reaches cmd.exe: the literal is relative to the plugin dir (cwd).
    assert.deepEqual(Object.keys(events).sort(), Object.keys(TEMPLATE["openviking-memory"]).sort());
    for (const reg of rendered.registrations.filter((r) => r.role === "hook")) {
      assert.match(reg.command, /^node \.\/scripts\/(hook|uri-guard)\.mjs [a-z-]*\s?antigravity$/u);
      assert.equal(reg.cwd, pluginDir);
    }
    // A Windows path's file URL on any OS (a POSIX-looking /C:/... resolves against the drive on Windows).
    const url = pathToFileURL(`${root}\\scripts\\hook.mjs`, { windows: true }).href;
    assert.ok(rendered.launchers["scripts/hook.mjs"].includes(`await import(${JSON.stringify(url)});`), rendered.launchers["scripts/hook.mjs"]);
    assert.ok(rendered.launchers["scripts/uri-guard.mjs"].includes("/scripts/uri-guard.mjs\");"));
    const forward = home.replaceAll("\\", "/");
    assert.deepEqual(rendered.mcp.mcpServers.openviking, {
      command: "C:/Program Files/nodejs/node.exe",
      args: [`${forward}/.openviking/agent-integrations/antigravity/servers/mcp-proxy.mjs`],
      env: { OPENVIKING_INTEGRATION_ID: "openviking-memory", OPENVIKING_INTEGRATION_VERSION: "1.2.3", OPENVIKING_HOOK_SOURCE: "antigravity" },
    });

    const host = createAntigravityHost();
    const sel = { id: "antigravity", label: "Antigravity", paths };
    host.plan(ctx, sel);
    assert.deepEqual(ctx.records.plan.at(-1).paths, [pluginDir, root]);
    const next = host.nextSteps(ctx, sel);
    assert.equal(next.verify, `node "$env:USERPROFILE\\.openviking\\agent-integrations\\antigravity\\scripts\\ov-memory-doctor.mjs"`);
    assert.equal(next.uninstall, `& ([scriptblock]::Create((irm https://docs.openviking.ai/dl/memory-plugin-shared/install.ps1))) --uninstall --yes --harness antigravity`);
  });
}

test("win32 detection: agy.exe in its installer's folder, agy on PATH, or the config dir", () => {
  const home = WIN_HOMES[1];
  const agy = `${home}\\AppData\\Local\\agy\\bin\\agy.exe`;
  assert.deepEqual(detectHarness(winPlatformFor(home, { files: [agy] }), SPEC), { detected: true, via: agy });
  const onPath = "C:\\Tools\\agy.exe";
  assert.deepEqual(detectHarness(winPlatformFor(home, { files: [onPath], pathDirs: ["C:\\Tools"] }), SPEC).detected, true);
  const config = `${home}\\.gemini\\config`;
  assert.deepEqual(detectHarness(winPlatformFor(home, { dirs: [config] }), SPEC), { detected: true, via: config });
  assert.equal(detectHarness(winPlatformFor(home), SPEC).detected, false);
});

test("win32 without node on PATH: quoted node.exe literal and the version-floor notices", () => {
  const platform = winPlatformFor(WIN_HOMES[0], { pathDirs: ["C:\\Windows"] });
  const root = `${WIN_HOMES[0]}\\.openviking\\agent-integrations\\antigravity`;
  const rendered = renderAntigravityPlugin({ platform, template: TEMPLATE, root, pluginDir: "x", nodeBin: platform.nodeBin, version: "1", nodeOnPath: false });
  assert.equal(rendered.hooks["openviking-memory"].SessionStart[0].command, '"C:/Program Files/nodejs/node.exe" ./scripts/hook.mjs session-start antigravity');

  const en = createContext({ platform, lang: "en", io: quietIo });
  const zh = createContext({ platform, lang: "zh", io: quietIo });
  assert.equal(quotedNodeNotice(en, { nodeOnPath: true, agyVersion: "1.0.0" }), null);
  assert.equal(quotedNodeNotice(en, { nodeOnPath: false, agyVersion: "1.5.8" }), null);
  assert.equal(quotedNodeNotice(en, { nodeOnPath: false, agyVersion: "1.10.0" }), null);
  const old = quotedNodeNotice(en, { nodeOnPath: false, agyVersion: "1.5.7" });
  assert.equal(old.kind, "notDone");
  assert.match(old.text, /needs agy 1\.5\.8 or newer \(found 1\.5\.7\) or the Antigravity app 2\.33\.0 or newer/u);
  assert.match(quotedNodeNotice(zh, { nodeOnPath: false, agyVersion: "1.5.7" }).text, /agy 1\.5\.8 或更新版本（当前 1\.5\.7）/u);
  const unknown = quotedNodeNotice(en, { nodeOnPath: false, agyVersion: null });
  assert.equal(unknown.kind, "info");
  assert.match(unknown.text, /Antigravity app 2\.33\.0 or newer and agy 1\.5\.8 or newer/u);
  assert.match(quotedNodeNotice(zh, { nodeOnPath: false, agyVersion: null }).text, /Antigravity app 2\.33\.0 及以上/u);
});

test("win32 prepare survives an agy that fails or prints no version", async () => {
  for (const result of [{ status: 1, stdout: "", stderr: "boom" }, { status: 0, stdout: "agy (dev build)\n" }]) {
    const host = createAntigravityHost();
    await host.prepare({ platform: winPlatformFor(WIN_HOMES[1], { pathDirs: ["C:\\Windows"] }), hasCli: () => true, runCli: async () => result });
  }
});

test("win32 prepare asks agy for its version only when node is not on PATH", async () => {
  const calls = [];
  const fake = (platform) => ({
    platform,
    hasCli: (name) => name === "agy",
    runCli: async (name, args, opts) => { calls.push([name, ...args, opts.readOnly]); return { status: 0, stdout: "1.5.3\n" }; },
  });
  const host = createAntigravityHost({ assembleAgentIntegration: async () => { throw new Error("unused"); } });
  await host.prepare(fake(winPlatform({ nodeOnPath: true })));
  assert.deepEqual(calls, []);
  await host.prepare(fake(winPlatform({ nodeOnPath: false })));
  assert.deepEqual(calls, [["agy", "--version", true]]);
});

test("win32: an fnm per-shell node does not count as node on PATH; the hooks get the resolved node.exe", () => {
  const link = `${WIN_HOME}\\AppData\\Local\\fnm_multishells\\123_456\\node.exe`;
  const real = `${WIN_HOME}\\AppData\\Roaming\\fnm\\node-versions\\v22.12.0\\installation\\node.exe`;
  const platform = createPlatform({
    os: "win32",
    env: { USERPROFILE: WIN_HOME, PATH: `${WIN_HOME}\\AppData\\Local\\fnm_multishells\\123_456;C:\\Windows`, PATHEXT: ".COM;.EXE;.BAT;.CMD" },
    execPath: link,
    probe: memoryProbe({ files: [link, real], links: { [link]: real }, caseInsensitive: true, pathFlavour: path.win32 }),
  });
  assert.equal(platform.which("node"), link);
  assert.equal(antigravityFindsNode(platform), false);
  assert.equal(antigravityFindsNode(winPlatform({ nodeOnPath: true })), true);
  assert.equal(antigravityFindsNode(winPlatform({ nodeOnPath: false })), false);
  assert.equal(platform.nodeBin, real);
});

test("win32 next step: restart Antigravity when this run installed Node.js", () => {
  const ctxFor = (env, lang = "en") => createContext({
    platform: createPlatform({ os: "win32", env: { USERPROFILE: WIN_HOME, ...env }, probe: memoryProbe({ caseInsensitive: true, pathFlavour: path.win32 }) }),
    lang, io: quietIo,
  });
  assert.equal(antigravityNext(ctxFor({})), "start a new conversation in the Antigravity app or agy");
  assert.equal(antigravityNext(ctxFor({ OPENVIKING_NODE_SOURCE: "zip" })), "restart Antigravity, then start a new conversation");
  assert.equal(antigravityNext(ctxFor({ OPENVIKING_NODE_SOURCE: "winget" }, "zh")), "重启 Antigravity，然后开启新对话");
});
