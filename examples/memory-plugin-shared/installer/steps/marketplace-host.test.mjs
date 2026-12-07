import assert from "node:assert/strict";
import { existsSync, readFileSync } from "node:fs";
import path from "node:path";
import test from "node:test";

import { createPlatform } from "../platform.mjs";
import { nodeCommand, uninstallCommand } from "../self-copy.mjs";
import { EXAMPLES, WIN_HOME, linuxCtx } from "../hosts/support.test.mjs";
import {
  installMarketplaceHost, marketplaceManifest, marketplacePaths, marketplaceRegistrations,
  renderMarketplaceHooks, validateMarketplaceHost,
} from "./marketplace-host.mjs";

const template = (host) => readFileSync(path.join(EXAMPLES, "agent-hook-plugin", "hosts", host, "hooks.json"), "utf8");
const win = createPlatform({ os: "win32", env: { USERPROFILE: WIN_HOME } });
const linux = createPlatform({ os: "linux", env: { HOME: "/home/Jane O'Doe 张三" } });

test("POSIX: the staged hooks are the template, byte for byte", () => {
  for (const host of ["codebuddy", "qoder"]) {
    const { pluginRoot } = marketplacePaths(linux, host);
    assert.equal(renderMarketplaceHooks(template(host), { host, platform: linux, pluginRoot }), template(host));
  }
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

test("uninstall and verify commands: install.sh's on POSIX, the launcher and PowerShell-safe paths on win32", () => {
  assert.equal(uninstallCommand({ platform: linux }, "qoder"), "curl -fsSL https://openviking.ai/install | bash -s -- --uninstall --yes --harness qoder");
  assert.equal(uninstallCommand({ platform: win }, "codebuddy"), "& ([scriptblock]::Create((irm https://docs.openviking.ai/dl/memory-plugin-shared/install.ps1))) --uninstall --yes --harness codebuddy");
  assert.equal(uninstallCommand({ platform: win, state: { installCommand: "node x" } }, "qoder"), "node x --uninstall --yes --harness qoder");
  // PowerShell expands `$` inside double quotes, so such a path is a single-quoted literal.
  const dollarOv = createPlatform({ os: "win32", env: { USERPROFILE: "C:\\Users\\j" } });
  assert.equal(nodeCommand(dollarOv, "C:\\Users\\j\\a$b\\d.mjs"), "node 'C:\\Users\\j\\a$b\\d.mjs'");
  assert.equal(nodeCommand(linux, "/home/Jane O'Doe 张三/.openviking/d.mjs"), "node ~/.openviking/d.mjs");
});

test("marketplace manifest matches install.sh's", () => {
  assert.deepEqual(JSON.parse(marketplaceManifest("Qoder CLI", "1.0.1")), {
    name: "openviking",
    description: "OpenViking plugins for Qoder CLI (managed by the OpenViking installer).",
    owner: { name: "OpenViking" },
    plugins: [{ name: "openviking-memory", description: "Persistent context for Qoder CLI, powered by OpenViking.", version: "1.0.1", source: "./openviking-memory", category: "productivity" }],
  });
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
