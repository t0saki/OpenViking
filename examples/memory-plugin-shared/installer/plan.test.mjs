import assert from "node:assert/strict";
import path from "node:path";
import test from "node:test";

import { UNSET } from "./catalog.mjs";
import { createContext } from "./context.mjs";
import { detectLangDefault, langFromLocale } from "./i18n.mjs";
import { planEntryLines, planLines, printPlan, warnDefaultConnection } from "./plan.mjs";
import { createPlatform, memoryProbe } from "./platform.mjs";
import { installCommand, rerunCommand, uninstallCommand } from "./self-copy.mjs";
import { nextStepLines, onboardingUrl, printSummary } from "./summary.mjs";

function capture() {
  let text = "";
  return { stream: { write: (s) => { text += s; return true; } }, text: () => text };
}

function windowsCtx(lang = "en") {
  const out = capture();
  const platform = createPlatform({
    os: "win32",
    env: { USERPROFILE: "C:\\Users\\Jane O'Doe 张三", PATH: "C:\\bin" },
    probe: memoryProbe({ caseInsensitive: true, pathFlavour: path.win32 }),
  });
  const ctx = createContext({ platform, lang, options: { url: "", apiKey: UNSET }, io: { stdout: out.stream, stderr: out.stream, color: false } });
  ctx.bundle = { mode: "archive", plannedRoot: path.win32.join(platform.ovHome, "memory-plugin-marketplace") };
  ctx.state.connection = { url: "https://api.vikingdb.cn-beijing.volces.com/openviking", key: "abcdefghijklmnop", account: "", user: "", curUrl: "", curKey: "", curAccount: "", curUser: "" };
  const run = {
    io: { stdout: out.stream, stderr: out.stream, color: false },
    UNSET,
    selection: { selected: ["cursor", "cli"], publicSelected: null, claudeBins: [], codexBins: [], traecodeCliBin: "", dshProfile: "", claudeBinsArg: "", codexBinsArg: "" },
    stepHeading: (title) => ctx.heading(`[2/5] ${title}`),
  };
  return { ctx, run, out, platform };
}

test("plan entries print the way plan_paths and plan_item do", () => {
  const platform = createPlatform({ os: "linux", env: { HOME: "/home/u" } });
  assert.deepEqual(planEntryLines(platform, { label: "Cursor", paths: ["/home/u/.cursor/hooks.json", "/etc/x"] }), ["Cursor: ~/.cursor/hooks.json, /etc/x"]);
  assert.deepEqual(planEntryLines(platform, { label: "Claude Code", commands: ["claude plugin install x", "~/.claude/settings.json (statusline)"] }),
    ["claude plugin install x", "~/.claude/settings.json (statusline)"]);
  assert.deepEqual(planEntryLines(platform, { label: "npm install -g @openviking/cli@latest (~/.local/bin/ov)" }), ["npm install -g @openviking/cli@latest (~/.local/bin/ov)"]);
  assert.deepEqual(planEntryLines(platform, { label: "DeepSeek Harness Desktop", note: "nothing" }), ["DeepSeek Harness Desktop: nothing"]);
});

test("Windows: the plan says Windows (Beta) once, shortens paths with ~\\, and keeps the bundle and shared lines", () => {
  const { ctx, run, out, platform } = windowsCtx();
  const groups = new Map([["cursor", [{ label: "Cursor", paths: [path.win32.join(platform.home, ".cursor", "hooks.json")] }]], ["cli", [{ label: "npm install -g @openviking/cli@latest" }]]]);
  printPlan(ctx, run, groups);
  const text = out.text();
  assert.equal(text.match(/Windows \(Beta\)/gu)?.length, 1);
  assert.match(text, /\[2\/5\] Review · Windows \(Beta\)/u);
  assert.match(text, /API key: abcd…mnop \(16\)/u);
  assert.deepEqual(planLines(ctx, run, groups), [
    "~\\.openviking\\ovcli.conf",
    "~\\.openviking\\memory-plugin-marketplace (plugin bundle download)",
    "Cursor: ~\\.cursor\\hooks.json",
    "Shared hook runtime: ~\\.openviking\\agent-integrations\\memory-plugin-shared",
    "npm install -g @openviking/cli@latest",
  ]);
  assert.ok(!text.includes("abcdefghijklmnop"));
});

test("Windows: the default-connection notice shows the PowerShell re-run command", () => {
  const { ctx, run, out } = windowsCtx();
  ctx.state.connection = { url: "http://127.0.0.1:1933", key: "", account: "", user: "", curUrl: "", curKey: "", curAccount: "", curUser: "" };
  ctx.state.rerunCommand = rerunCommand(ctx.platform, "https://openviking.ai");
  warnDefaultConnection(ctx, run);
  assert.match(out.text(), /& \(\[scriptblock\]::Create\(\(irm https:\/\/openviking\.ai\/install\.ps1\)\)\) --yes --harness cursor,cli --url <server-url> --api-key <api-key>/u);
});

test("uninstall and re-run commands per OS", () => {
  const linux = createPlatform({ os: "linux", env: { HOME: "/home/u" } });
  assert.equal(uninstallCommand(linux, "https://openviking.ai"), "curl -fsSL https://openviking.ai/install | bash -s -- --uninstall --yes --harness");
  assert.equal(installCommand(linux, "https://openviking.ai"), "curl -fsSL https://openviking.ai/install | bash -s --");
  const win = createPlatform({ os: "win32", env: { USERPROFILE: "C:\\Users\\U" } });
  assert.equal(uninstallCommand(win, "https://openviking.ai"),
    'node "C:\\Users\\U\\.openviking\\installer\\memory-plugin-shared\\installer\\install.mjs" --uninstall --yes --harness');
  assert.equal(rerunCommand(linux, "https://openviking.ai"), installCommand(linux, "https://openviking.ai"));
  assert.equal(rerunCommand(win, "https://openviking.ai"), "& ([scriptblock]::Create((irm https://openviking.ai/install.ps1)))");
});

test("summary: Done with Windows (Beta) once, blocks, Not done last, onboarding by download host", () => {
  const { ctx, run, out } = windowsCtx("zh");
  ctx.state.release = { version: "20261204-abc" };
  ctx.state.downloadBase = "https://docs.openviking.net/dl";
  ctx.nextStep({ harness: "cursor", title: "Cursor", next: "重启 Cursor", updates: "重新运行本安装脚本", verify: null, uninstall: "x" });
  ctx.notDone("未找到 npm");
  printSummary(ctx, run);
  const text = out.text();
  assert.match(text, /\n完成 · Windows（Beta）\n/u);
  assert.match(text, /发布版本： 20261204-abc/u);
  assert.match(text, /\n {2}Cursor\n {4}下一步： 重启 Cursor\n {4}更新： 重新运行本安装脚本\n {4}卸载： x\n/u);
  assert.ok(text.indexOf("未完成：") > text.indexOf("卸载： x"));
  assert.match(text, /接入引导（给 Agent 看）： https:\/\/docs\.openviking\.net\/agents\/zh\/onboarding\.md/u);
});

test("onboarding host follows the download base; other bases fall back by language", () => {
  assert.equal(onboardingUrl("https://docs.openviking.net/dl", "en"), "https://docs.openviking.net/agents/en/onboarding.md");
  assert.equal(onboardingUrl("https://docs.openviking.ai/dl", "zh"), "https://docs.openviking.ai/agents/zh/onboarding.md");
  assert.equal(onboardingUrl("file:///tmp/tos", "zh"), "https://docs.openviking.net/agents/zh/onboarding.md");
  assert.equal(onboardingUrl("", "en"), "https://docs.openviking.ai/agents/en/onboarding.md");
  assert.deepEqual(nextStepLines((en) => en, { title: "T", next: "n", updates: "u", verify: "v", uninstall: "x" }),
    ["", "  T", "    Next: n", "    Updates: u", "    Verify: v", "    Uninstall: x"]);
});

test("language: OPENVIKING_LANG > LC_ALL > LANG; macOS defaults and the Windows UI locale when unset", () => {
  const linux = (env) => createPlatform({ os: "linux", env: { HOME: "/h", ...env } });
  assert.equal(detectLangDefault(linux({ LANG: "zh_CN.UTF-8" })), "zh");
  assert.equal(detectLangDefault(linux({ LANG: "zh_CN.UTF-8", LC_ALL: "en_US.UTF-8" })), "en");
  assert.equal(detectLangDefault(linux({ LC_ALL: "en_US.UTF-8", OPENVIKING_LANG: "zh" })), "zh");
  assert.equal(detectLangDefault(linux({ LANG: "C" }), { intlLocale: () => "zh-CN" }), "en", "Linux has no other source");
  const mac = createPlatform({ os: "darwin", env: { HOME: "/h", LANG: "C.UTF-8" } });
  assert.equal(detectLangDefault(mac, { appleLocale: () => "zh_CN" }), "zh");
  const win = createPlatform({ os: "win32", env: { USERPROFILE: "C:\\U" } });
  assert.equal(detectLangDefault(win, { intlLocale: () => "zh-Hans-CN" }), "zh");
  assert.equal(detectLangDefault(win, { intlLocale: () => "en-US" }), "en");
  assert.equal(langFromLocale("en_HK.zh_TW"), "zh");
});
