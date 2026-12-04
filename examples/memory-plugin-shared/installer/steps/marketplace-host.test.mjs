import assert from "node:assert/strict";
import { existsSync, mkdirSync, readFileSync, readdirSync, writeFileSync } from "node:fs";
import path from "node:path";
import test from "node:test";

import { createPlatform } from "../platform.mjs";
import { EXAMPLES, WIN_HOME, linuxCtx, readCliLog } from "../hosts/support.test.mjs";
import {
  doctorCommand, installMarketplaceHost, marketplaceManifest, marketplacePaths, marketplaceRegistrations,
  renderMarketplaceHooks, uninstallCommand, uninstallMarketplaceHost, validateMarketplaceHost,
} from "./marketplace-host.mjs";

// Skipped on Windows: the fake CLIs here are #! scripts on a ":"-separated PATH,
// which Windows cannot start. Linux runs these; the win32 tests in this file
// drive the same step down its Windows branch.
const POSIX_FAKE_CLIS = { skip: process.platform === "win32" && "fake CLIs are #! scripts Windows cannot start" };

const template = (host) => readFileSync(path.join(EXAMPLES, "agent-hook-plugin", "hosts", host, "hooks.json"), "utf8");
const win = createPlatform({ os: "win32", env: { USERPROFILE: WIN_HOME } });
const linux = createPlatform({ os: "linux", env: { HOME: "/home/Jane O'Doe 张三" } });
const commands = (text) => Object.values(JSON.parse(text).hooks).flat().flatMap((group) => group.hooks);

test("POSIX: the staged hooks are the template, byte for byte (install.sh:3414)", () => {
  for (const host of ["codebuddy", "qoder"]) {
    const { pluginRoot } = marketplacePaths(linux, host);
    assert.equal(renderMarketplaceHooks(template(host), { host, platform: linux, pluginRoot }), template(host));
  }
});

test("win32 CodeBuddy: absolute forward-slash plugin path, double-quoted, no ${CODEBUDDY_PLUGIN_ROOT}", () => {
  const { pluginRoot } = marketplacePaths(win, "codebuddy");
  const rendered = renderMarketplaceHooks(template("codebuddy"), { host: "codebuddy", platform: win, pluginRoot });
  const root = "C:/Users/Jane O'Doe 张三/.openviking/agent-integrations/codebuddy/marketplace/openviking-memory";
  const hooks = commands(rendered);
  assert.equal(hooks.length, 6);
  assert.equal(hooks[0].command, `node "${root}/agent-integrations/codebuddy/scripts/hook.mjs" session-start codebuddy`);
  assert.ok(hooks.every((hook) => !hook.command.includes("${") && !hook.command.includes("\\")));
  assert.ok(hooks.some((hook) => hook.command === `node "${root}/agent-integrations/codebuddy/scripts/uri-guard.mjs" codebuddy`));
});

test("win32 Qoder: exec form with args, placeholders kept, PowerShell added to the guard matcher", () => {
  const { pluginRoot } = marketplacePaths(win, "qoder");
  const rendered = JSON.parse(renderMarketplaceHooks(template("qoder"), { host: "qoder", platform: win, pluginRoot }));
  const start = rendered.hooks.SessionStart[0].hooks[0];
  assert.deepEqual(start, {
    type: "command", command: "node",
    args: ["${QODER_PLUGIN_ROOT}/agent-integrations/qoder/scripts/hook.mjs", "session-start", "qoder"], timeout: 120,
  });
  assert.equal(rendered.hooks.PreToolUse[0].matcher, "Read|Write|Edit|Glob|Grep|Bash|PowerShell");
  // Below the hook-args floor the shell string stays (Qoder runs it through Git Bash).
  const old = JSON.parse(renderMarketplaceHooks(template("qoder"), { host: "qoder", platform: win, pluginRoot, qoderExec: false }));
  assert.equal(typeof old.hooks.SessionStart[0].hooks[0].command, "string");
  assert.equal(old.hooks.SessionStart[0].hooks[0].args, undefined);
  // Idempotent on the matcher.
  const twice = renderMarketplaceHooks(JSON.stringify(rendered), { host: "qoder", platform: win, pluginRoot });
  assert.equal(JSON.parse(twice).hooks.PreToolUse[0].matcher, "Read|Write|Edit|Glob|Grep|Bash|PowerShell");
});

test("registrations carry the form each host uses on each OS", () => {
  const mcpText = readFileSync(path.join(EXAMPLES, "agent-hook-plugin", "hosts", "qoder", ".mcp.json"), "utf8");
  const winQoder = marketplaceRegistrations({
    host: "qoder", platform: win, mcpText,
    hooksText: renderMarketplaceHooks(template("qoder"), { host: "qoder", platform: win, pluginRoot: "C:\\x" }),
  });
  assert.equal(winQoder.find((reg) => reg.event === "SessionStart").form, "exec");
  assert.equal(winQoder.find((reg) => reg.role === "mcp").command, "node");
  const winBuddy = marketplaceRegistrations({
    host: "codebuddy", platform: win,
    hooksText: renderMarketplaceHooks(template("codebuddy"), { host: "codebuddy", platform: win, pluginRoot: "C:\\x" }),
  });
  assert.ok(winBuddy.every((reg) => reg.form === "powershell"));
  assert.ok(marketplaceRegistrations({ host: "qoder", platform: linux, hooksText: template("qoder") }).every((reg) => reg.form === "sh"));
});

test("uninstall and verify commands: install.sh's on POSIX, PowerShell-safe paths to the kept engine copy on win32", () => {
  const posixCtx = { platform: linux, paths: { engineCopy: "/x" } };
  assert.equal(uninstallCommand(posixCtx, "qoder"), "curl -fsSL https://openviking.ai/install | bash -s -- --uninstall --yes --harness qoder");
  const winCtx = { platform: win, paths: { engineCopy: `${WIN_HOME}\\.openviking\\installer` } };
  assert.equal(uninstallCommand(winCtx, "codebuddy"),
    'node "$env:USERPROFILE\\.openviking\\installer\\memory-plugin-shared\\installer\\install.mjs" --uninstall --yes --harness codebuddy');
  assert.equal(uninstallCommand({ platform: win, state: { installCommand: "node x" } }, "qoder"), "node x --uninstall --yes --harness qoder");
  // A `$` in the home is covered by $env:USERPROFILE; one elsewhere would be
  // expanded inside double quotes, so that path is a single-quoted literal.
  const dollarHome = createPlatform({ os: "win32", env: { USERPROFILE: "C:\\Users\\a$b" } });
  assert.equal(uninstallCommand({ platform: dollarHome }, "qoder"),
    'node "$env:USERPROFILE\\.openviking\\installer\\memory-plugin-shared\\installer\\install.mjs" --uninstall --yes --harness qoder');
  const dollarOv = createPlatform({ os: "win32", env: { USERPROFILE: "C:\\Users\\j", OPENVIKING_HOME: "D:\\o$v`x" } });
  assert.equal(uninstallCommand({ platform: dollarOv }, "qoder"),
    "node 'D:\\o$v`x\\installer\\memory-plugin-shared\\installer\\install.mjs' --uninstall --yes --harness qoder");
  assert.equal(doctorCommand(dollarOv, "C:\\Users\\j\\a$b\\d.mjs"), "node 'C:\\Users\\j\\a$b\\d.mjs'");
  assert.equal(doctorCommand(linux, "/home/Jane O'Doe 张三/.openviking/d.mjs"), "node ~/.openviking/d.mjs");
});

test("marketplace manifest matches install.sh's", () => {
  assert.deepEqual(JSON.parse(marketplaceManifest("Qoder CLI", "1.0.1")), {
    name: "openviking",
    description: "OpenViking plugins for Qoder CLI (managed by the OpenViking installer).",
    owner: { name: "OpenViking" },
    plugins: [{ name: "openviking-memory", description: "Persistent context for Qoder CLI, powered by OpenViking.", version: "1.0.1", source: "./openviking-memory", category: "productivity" }],
  });
});

test("Qoder on this OS: stage, remove → add → install per CLI, validate, uninstall (install.sh:3388-3470)", POSIX_FAKE_CLIS, async (t) => {
  const responses = [
    { prefix: ["plugins", "list"], stdout: "openviking-memory@openviking 1.0.1\n" },
    { prefix: ["plugins"] },
  ];
  const { ctx, home, platform } = linuxCtx(t, { clis: { qodercli: responses }, env: { QODER_CONFIG_DIR: "" } });
  const qoderHome = path.join(home, ".qoder");
  const stale = path.join(qoderHome, "plugins", "cache", "openviking", "openviking-memory", "0.0.1");
  mkdirSync(stale, { recursive: true });
  writeFileSync(path.join(stale, "x"), "old");

  const result = await installMarketplaceHost(ctx, { host: "qoder", clis: ["qodercli"], cliHome: () => qoderHome });
  assert.deepEqual(result, { status: "done" });
  const { marketplace, pluginRoot, runtime } = marketplacePaths(platform, "qoder");
  assert.equal(readFileSync(path.join(pluginRoot, "hooks", "hooks.json"), "utf8"), template("qoder"));
  assert.equal(readFileSync(path.join(pluginRoot, ".mcp.json"), "utf8"),
    readFileSync(path.join(EXAMPLES, "agent-hook-plugin", "hosts", "qoder", ".mcp.json"), "utf8"));
  const manifest = JSON.parse(readFileSync(path.join(marketplace, ".qoder-plugin", "marketplace.json"), "utf8"));
  const plugin = JSON.parse(readFileSync(path.join(pluginRoot, ".qoder-plugin", "plugin.json"), "utf8"));
  assert.equal(manifest.plugins[0].version, plugin.version);
  assert.deepEqual(readdirSync(path.join(runtime, "hosts")).sort(), ["index.mjs", "qoder"]);
  assert.deepEqual(readdirSync(path.join(runtime, "hosts", "qoder")).sort(), ["decode.mjs", "host.mjs"]);
  assert.ok(existsSync(path.join(pluginRoot, "skills", "openviking-memory", "SKILL.md")));
  assert.ok(!existsSync(path.join(runtime, "skills")), "skills moved to the plugin root");
  for (const gone of [".claude-plugin", ".codex-plugin", ".mcp.json", "hooks", "commands", "mods", "README.md", "plugin.json", "scripts/statusline.mjs"]) {
    assert.ok(!existsSync(path.join(runtime, gone)), gone);
  }
  assert.ok(!existsSync(path.join(qoderHome, "plugins", "cache", "openviking")), "stale cache dropped");
  assert.ok(!readdirSync(path.join(home, ".openviking", "agent-integrations")).some((name) => name.includes("-bundle.")));
  assert.deepEqual(readCliLog(home).map((entry) => entry.argv), [
    ["plugins", "marketplace", "remove", "openviking"],
    ["plugins", "marketplace", "add", marketplace],
    ["plugins", "install", "openviking-memory@openviking", "-s", "user"],
  ]);

  const validation = await validateMarketplaceHost(ctx, { host: "qoder", clis: ["qodercli"] });
  assert.deepEqual(validation, { level: "ok", agentFatal: false, problems: [] });

  // Re-run is idempotent: same tree, same calls.
  await installMarketplaceHost(ctx, { host: "qoder", clis: ["qodercli"], cliHome: () => qoderHome });
  assert.equal(readFileSync(path.join(pluginRoot, "hooks", "hooks.json"), "utf8"), template("qoder"));

  await uninstallMarketplaceHost(ctx, { host: "qoder", cli: "qodercli", configDir: qoderHome });
  assert.ok(!existsSync(path.join(home, ".openviking", "agent-integrations", "qoder")));
  assert.deepEqual(readCliLog(home).slice(-2).map((entry) => entry.argv), [
    ["plugins", "uninstall", "openviking-memory@openviking"],
    ["plugins", "marketplace", "remove", "openviking"],
  ]);
});

test("a missing CLI leaves the assembled marketplace and prints the manual commands", async (t) => {
  const { ctx, out, platform } = linuxCtx(t);
  await installMarketplaceHost(ctx, { host: "codebuddy", clis: ["codebuddy"] });
  const { pluginRoot } = marketplacePaths(platform, "codebuddy");
  assert.ok(existsSync(path.join(pluginRoot, ".codebuddy-plugin", "plugin.json")));
  assert.match(out.join(""), /codebuddy not found in PATH\. Register the marketplace and install the plugin with: codebuddy plugin marketplace add /u);
  const validation = await validateMarketplaceHost(ctx, { host: "codebuddy", clis: ["codebuddy"] });
  assert.equal(validation.agentFatal, false);
  assert.match(out.join(""), /plugin assembled but not installed: codebuddy is not on PATH/u);
});

test("an incomplete assembly fails validation as agent-fatal", async (t) => {
  const { ctx } = linuxCtx(t);
  const validation = await validateMarketplaceHost(ctx, { host: "qoder", clis: ["qodercli"] });
  assert.equal(validation.level, "fail");
  assert.equal(validation.agentFatal, true);
});
