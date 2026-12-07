import assert from "node:assert/strict";
import { chmodSync, existsSync, mkdirSync, mkdtempSync, readFileSync, readdirSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, win32 } from "node:path";
import { PassThrough } from "node:stream";
import test from "node:test";

import { HARNESSES } from "./catalog.mjs";
import { checkPathNode, countSteps, main, stepTitle } from "./install.mjs";
import { createPlatform } from "./platform.mjs";
import { memoryProbe } from "../testing/memory-probe.mjs";

const WIN = process.platform === "win32";
const ENGINE = { root: "/nowhere", kind: "zip", checkoutDir: null };
/** A `~/...` path as the plan shows it on this OS. */
const shown = (text) => (WIN ? text.replaceAll("/", "\\") : text);
/** install.sh's re-run command, or the Windows launcher's. */
const RERUN = WIN
  ? "& ([scriptblock]::Create((irm https://docs.openviking.ai/dl/memory-plugin-shared/install.ps1)))"
  : "curl -fsSL https://openviking.ai/install | bash -s --";
const escapeRegExp = (text) => text.replace(/[.*+?^${}()|[\]\\]/gu, "\\$&");

/** Host modules that record what the engine asks of them. */
function fakeHosts({ install = {}, uninstall = {}, validate = {}, planned = true } = {}) {
  const calls = [];
  const hosts = {};
  for (const spec of HARNESSES) {
    hosts[spec.module] ??= {
      ids: [],
      detect: () => ({ detected: false, via: null }),
      plan(ctx, sel) {
        calls.push(["plan", sel.publicId, sel.bin]);
        if (planned) ctx.plan({ harness: sel.id, label: sel.label, paths: [ctx.platform.path.join(ctx.platform.home, `.${sel.id}`, "x.json")] });
      },
      async install(ctx, sel) {
        calls.push(["install", sel.publicId, sel.bin]);
        return install[sel.id] || { status: "done" };
      },
      async uninstall(ctx, sel) {
        calls.push(["uninstall", sel.publicId]);
        return uninstall[sel.publicId] || { status: "done" };
      },
      async validate(ctx, sel) {
        calls.push(["validate", sel.publicId]);
        return validate[sel.id] || { level: "ok", agentFatal: false, problems: [] };
      },
      nextSteps(ctx, sel) {
        return { harness: sel.publicId, title: sel.label, next: "restart", updates: "re-run", verify: null, uninstall: "rm" };
      },
    };
  }
  return { hosts, calls };
}

/**
 * A home for the running OS: on win32 the profile is USERPROFILE, PATH is
 * ';'-separated and a CLI is a .cmd; the profile name has a space, an
 * apostrophe and CJK, as a Windows user name can.
 */
function setup(t, { env = {}, bins = [], os = WIN ? "win32" : "linux" } = {}) {
  const home = mkdtempSync(join(tmpdir(), "ov-engine-Jane O'Doe 张三-"));
  t.after(() => rmSync(home, { recursive: true, force: true }));
  const bin = join(home, "bin");
  mkdirSync(bin);
  for (const name of bins) {
    if (WIN) {
      writeFileSync(join(bin, `${name}.cmd`), "@exit /b 0\r\n");
    } else {
      writeFileSync(join(bin, name), "#!/bin/sh\nexit 0\n");
      chmodSync(join(bin, name), 0o755);
    }
  }
  const osEnv = WIN
    ? {
      USERPROFILE: home,
      LOCALAPPDATA: join(home, "AppData", "Local"),
      APPDATA: join(home, "AppData", "Roaming"),
      SystemRoot: process.env.SystemRoot,
      ComSpec: process.env.ComSpec,
      PATHEXT: process.env.PATHEXT,
      PATH: `${bin};${process.env.SystemRoot}\\System32`,
    }
    : { HOME: home, PATH: `${bin}:/bin:/usr/bin` };
  const platform = createPlatform({
    os,
    // One download base: no race, no network.
    env: { ...osEnv, OPENVIKING_SKIP_VERSION_CHECK: "1", OPENVIKING_INSTALLER_REEXEC: "0", OPENVIKING_DOWNLOAD_BASE: "https://dl.invalid/dl", ...env },
  });
  let out = "";
  let err = "";
  const io = (input = null) => ({
    stdout: { write: (s) => { out += s; return true; } },
    stderr: { write: (s) => { err += s; return true; } },
    color: false,
    interactive: Boolean(input),
    raw: false,
    input,
  });
  return { home, platform, io, output: () => out, errors: () => err };
}

const run = (env, argv, { input = null, hosts } = {}) => main({ argv, platform: env.platform, io: env.io(input), engine: ENGINE, hosts });
const lines = (...answers) => {
  const input = new PassThrough();
  input.end(`${answers.join("\n")}\n`);
  return input;
};

test("exit codes for help, bad arguments and nothing installable", async (t) => {
  const { hosts } = fakeHosts();
  const cases = [
    [["--help"], 0, WIN ? /Usage: install\.ps1/u : /Usage: install\.sh/u],
    [["--bogus"], 2, /Unknown argument: --bogus/u],
    [["--yes", "--lang", "fr"], 2, /Invalid --lang: fr/u],
    [["--yes", "--harness", "claude,emacs"], 2, /Unsupported harness: emacs/u],
    // Desktop is offered on Windows and macOS, so only Linux refuses it.
    ...(WIN ? [] : [[["--yes", "--harness", "dsh-desktop"], 2, /DeepSeek Harness Desktop/u]]),
    [["--yes", "--harness", "claude"], 2, /No selected compatible CLI command was found in PATH/u],
    [["--yes", "--harness", "cursor", "--dist", "gitlab"], 2, /Invalid --dist: gitlab/u],
    [["--yes", "--harness", "cursor", "--source", "git"], 2, /Invalid --source: git/u],
  ];
  for (const [argv, code, pattern] of cases) {
    const env = setup(t);
    assert.equal(await run(env, argv, { hosts }), code, argv.join(" "));
    assert.match(env.output() + env.errors(), pattern, argv.join(" "));
    assert.deepEqual(readdirSync(env.home), ["bin"], `${argv.join(" ")} wrote nothing`);
  }
});

test("--yes install: ovcli.conf, installs in install order, validation, summary with Not done", async (t) => {
  const env = setup(t, { bins: ["codex", "traex"] });
  const { hosts, calls } = fakeHosts({ install: { pi: { status: "skipped" } } });
  const code = await run(env, ["--yes", "--lang", "en", "--harness", "pi,cursor,codex,cli,trae-cli", "--url", "http://127.0.0.1:9", "--api-key", ""], { hosts });
  assert.equal(code, 0, env.errors());
  assert.deepEqual(calls.filter(([kind]) => kind === "install").map(([, id, bin]) => (bin ? `${id}:${bin}` : id)),
    ["codex:codex", "trae-cli:traex", "cursor", "pi", "cli"]);
  assert.deepEqual(JSON.parse(readFileSync(join(env.home, ".openviking", "ovcli.conf"), "utf8")), { url: "http://127.0.0.1:9", api_key: "" });
  const text = env.output();
  assert.match(text, /\[1\/8\] OpenViking credentials/u);
  assert.match(text, /\[2\/8\] Review/u);
  assert.match(text, /Selected harnesses: pi cursor codex cli trae-cli/u);
  assert.match(text, /TraeCode CLI 2\.0: traex/u);
  assert.match(text, /\[3\/8\] Codex plugin\n/u);
  assert.match(text, /\[4\/8\] TraeCode CLI 2\.0\n/u);
  assert.match(text, /\[5\/8\] Cursor integration/u);
  assert.match(text, /\[8\/8\] Validation/u);
  assert.match(text, /Not done:\n {6}- Cannot reach http:\/\/127\.0\.0\.1:9/u);
  assert.ok(text.indexOf("Not done:") > text.indexOf("Done"), "Not done comes after the next steps");
  assert.match(text, /Onboarding guide \(for your agent\): https:\/\/docs\.openviking\.ai\/agents\/en\/onboarding\.md/u);
});

test("the plan lists ovcli.conf, host entries, the bundle and the shared runtime in install.sh's order", async (t) => {
  const env = setup(t);
  const { hosts } = fakeHosts();
  await run(env, ["--lang", "en", "--harness", "copilot,cursor,kimicode", "--url", "http://127.0.0.1:9", "--api-key", "k"], { input: lines("2"), hosts });
  const text = env.output();
  const plan = text.slice(text.indexOf("The install will change:"), text.indexOf("Proceed with the install?"));
  assert.deepEqual(plan.split("\n").slice(1).filter(Boolean), [
    "      ~/.openviking/ovcli.conf",
    "      ~/.openviking/memory-plugin-marketplace (plugin bundle download)",
    "      Cursor: ~/.cursor/x.json",
    "      GitHub Copilot: ~/.copilot/x.json",
    "      Shared hook runtime: ~/.openviking/agent-integrations/memory-plugin-shared",
    "      Kimi Code: ~/.kimicode/x.json",
  ].map(shown));
  assert.match(text, /Source: OpenViking release/u);
  assert.match(text, /API key: \*\*\*\*/u);
});

test("numbered prompts through piped stdin: language, harness, connection, then Cancel leaves the home untouched", async (t) => {
  const env = setup(t);
  const { hosts, calls } = fakeHosts();
  const input = lines(
    "2", // Language: 中文
    "cursor", // AI tools to install
    "3", // Custom URL
    "http://127.0.0.1:9", // server URL
    "", // API key: none
    "2", // server unreachable: continue anyway
    "2", // Cancel
  );
  const code = await run(env, [], { input, hosts });
  assert.equal(code, 0, env.errors());
  const text = env.output();
  assert.match(text, /Language \/ 语言\n {2}1\) English\n {2}2\) 中文/u);
  assert.match(text, /OpenViking 上下文插件安装/u);
  assert.match(text, /要安装的 AI 工具 \[claude,codex,cli\]: /u);
  assert.match(text, /连接到哪个 OpenViking 服务？/u);
  assert.match(text, /已选择： cursor/u);
  assert.match(text, /服务地址： http:\/\/127\.0\.0\.1:9/u);
  assert.match(text, /已取消，未做任何修改。/u);
  assert.deepEqual(readdirSync(env.home), ["bin"]);
  assert.ok(!calls.some(([kind]) => kind === "install"));
});

test("a missing API key at the OpenViking Service prompt cancels with exit 0", async (t) => {
  const env = setup(t);
  const { hosts } = fakeHosts();
  const code = await run(env, ["--lang", "en", "--harness", "cursor"], { input: lines("2", "1"), hosts });
  assert.equal(code, 0);
  assert.match(env.output(), /Get an API key in the OpenViking console/u);
  assert.match(env.output(), /Cancelled; nothing was changed\./u);
  assert.deepEqual(readdirSync(env.home), ["bin"]);
});

test("existing credentials: Keep is the default; the default-connection notice is only for silent runs", async (t) => {
  const env = setup(t);
  mkdirSync(join(env.home, ".openviking"));
  writeFileSync(join(env.home, ".openviking", "ovcli.conf"), JSON.stringify({ url: "http://127.0.0.1:9", api_key: "storedkey123" }));
  const { hosts } = fakeHosts();
  assert.equal(await run(env, ["--lang", "en", "--harness", "cursor"], { input: lines("", "", "2"), hosts }), 0);
  assert.match(env.output(), /Existing credentials found — what next\?/u);
  assert.match(env.output(), /API key: stor…y123 \(12\)/u);

  const silent = setup(t);
  assert.equal(await run(silent, ["--yes", "--lang", "en", "--harness", "cursor,cli", "--codex-bin", "x"], { hosts }), 0);
  assert.match(silent.output(), /No server was given: the plugin is configured for http:\/\/127\.0\.0\.1:1933 without an API key\./u);
  assert.match(silent.output(), new RegExp(escapeRegExp(`${RERUN} --yes --harness cursor,cli --codex-bin x --url <server-url> --api-key <api-key>`), "u"));
});

test("a URL change that could reuse another server's key stops with exit 1", async (t) => {
  // A key the agents read from the environment. On Windows OPENVIKING_API_KEY
  // is the --api-key flag of a plain `irm | iex` run instead (below), so the
  // agents' other name for it carries the case there.
  const agentKey = WIN ? "OPENVIKING_BEARER_TOKEN" : "OPENVIKING_API_KEY";
  const env = setup(t, { env: { [agentKey]: "envkey" } });
  mkdirSync(join(env.home, ".openviking"));
  const conf = join(env.home, ".openviking", "ovcli.conf");
  writeFileSync(conf, JSON.stringify({ url: "http://127.0.0.1:8" }));
  const { hosts, calls } = fakeHosts();
  const code = await run(env, ["--yes", "--lang", "en", "--harness", "cursor", "--url", "http://127.0.0.1:9"], { hosts });
  assert.equal(code, 1);
  assert.match(env.errors(), /could reuse a key from another server/u);
  assert.deepEqual(JSON.parse(readFileSync(conf, "utf8")), { url: "http://127.0.0.1:8" });
  assert.ok(!calls.some(([kind]) => kind === "install"));

  if (!WIN) return;
  // Windows: OPENVIKING_API_KEY gives the new connection its own key, as --api-key does.
  const flagged = setup(t, { env: { OPENVIKING_API_KEY: "newkey" } });
  mkdirSync(join(flagged.home, ".openviking"));
  const flaggedConf = join(flagged.home, ".openviking", "ovcli.conf");
  writeFileSync(flaggedConf, JSON.stringify({ url: "http://127.0.0.1:8" }));
  assert.equal(await run(flagged, ["--yes", "--lang", "en", "--harness", "cursor", "--url", "http://127.0.0.1:9"], { hosts: fakeHosts().hosts }), 0, flagged.errors());
  assert.deepEqual(JSON.parse(readFileSync(flaggedConf, "utf8")), { url: "http://127.0.0.1:9", api_key: "newkey" });
});

test("a fatal step stops the run with the unexpected-failure report; failed validation exits 1", async (t) => {
  const base = ["--yes", "--lang", "en", "--url", "http://127.0.0.1:9", "--api-key", ""];
  const failing = setup(t);
  const fatal = fakeHosts({ install: { cursor: { status: "failed", fatal: true } } });
  assert.equal(await run(failing, [...base, "--harness", "cursor,trae"], { hosts: fatal.hosts }), 1);
  assert.match(failing.errors(), /OpenViking installer stopped unexpectedly\.\n {4}Exit status: 1\n {4}Step: Cursor integration/u);
  assert.ok(!fatal.calls.some(([kind, id]) => kind === "install" && id === "trae"), "nothing runs after a fatal step");

  const broken = setup(t);
  const invalid = fakeHosts({ validate: { trae: { level: "fail", agentFatal: true, problems: [] } } });
  assert.equal(await run(broken, [...base, "--harness", "trae"], { hosts: invalid.hosts }), 1);
  assert.match(broken.errors(), /Installation validation failed\. No success result will be reported\./u);
  assert.doesNotMatch(broken.output(), /\nDone\n/u);

  const warned = setup(t);
  const soft = fakeHosts({ validate: { trae: { level: "warn", agentFatal: false, problems: [] } } });
  assert.equal(await run(warned, [...base, "--harness", "trae"], { hosts: soft.hosts }), 0);
  assert.match(warned.output(), /Validation reported issues/u);

  const crashing = setup(t);
  const crash = fakeHosts();
  crash.hosts.trae = { ...crash.hosts.trae, async install() { throw new Error("disk full"); } };
  assert.equal(await run(crashing, [...base, "--harness", "trae"], { hosts: crash.hosts }), 1);
  assert.match(crashing.errors(), /Step: TRAE integration\n {4}Error: disk full/u);
});

test("--uninstall: only the installer-removed hosts, in install.sh's order, no credentials step", async (t) => {
  const env = setup(t);
  const { hosts, calls } = fakeHosts();
  const code = await run(env, ["--yes", "--lang", "en", "--uninstall", "--harness", "copilot,claude,trae-cli,cursor,cli"], { hosts });
  assert.equal(code, 0, env.errors());
  assert.deepEqual(calls.filter(([kind]) => kind === "uninstall").map(([, id]) => id), ["cursor", "trae-cli", "copilot"]);
  assert.doesNotMatch(env.output(), /credentials/iu);
  assert.match(env.output(), /The CLI is removed with: npm uninstall -g @openviking\/cli/u);
  assert.ok(!existsSync(join(env.home, ".openviking", "ovcli.conf")));

  const failing = setup(t);
  const kimi = fakeHosts({ uninstall: { kimicode: { status: "failed", fatal: true } } });
  assert.equal(await run(failing, ["--yes", "--uninstall", "--harness", "kimicode,copilot"], { hosts: kimi.hosts }), 1);
  assert.ok(!kimi.calls.some(([kind, id]) => kind === "uninstall" && id === "copilot"));
});

test("--yes dsh-desktop: the Desktop dsh the run resolves gets the plugin added", async (t) => {
  // Desktop ships for macOS and Windows; the engine reads only platform.os, so POSIX runs this as darwin.
  const dir = mkdtempSync(join(tmpdir(), "ov-dsh-"));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  const cli = join(dir, WIN ? "dsh.cmd" : "dsh");
  const env = setup(t, { os: WIN ? "win32" : "darwin", env: { OPENVIKING_DSH_DESKTOP_CLI: cli } });
  const log = join(env.home, "dsh.log");
  writeFileSync(`${cli}.cjs`, `require("fs").appendFileSync(${JSON.stringify(log)}, process.argv.slice(2).join(" ") + "\\n");
if (process.argv.includes("ls")) console.log("@openviking/dsh-memory-plugin@latest");`);
  writeFileSync(cli, WIN ? `@"${process.execPath}" "%~f0.cjs" %*\r\n` : `#!/bin/sh\nexec "${process.execPath}" "$0.cjs" "$@"\n`, { mode: 0o755 });
  mkdirSync(join(env.home, ".dsh", "profiles", "desktop"), { recursive: true });
  writeFileSync(join(env.home, ".dsh", "profiles", "desktop", "package.json"), '{"dsh":{"profile":{"bundles":["@openviking/dsh-memory-plugin"]}}}');
  const code = await run(env, ["--yes", "--lang", "en", "--harness", "dsh-desktop", "--url", "http://127.0.0.1:9", "--api-key", ""]);
  assert.equal(code, 0, env.errors());
  assert.match(readFileSync(log, "utf8"), /^plugin --profile desktop add @openviking\/dsh-memory-plugin@latest$/mu);
});

test("step titles and the step count follow install.sh", () => {
  const t = (en) => en;
  const sel = (id, bin = null) => ({ id, bin, spec: HARNESSES.find((h) => h.id === id) });
  assert.equal(stepTitle(t, sel("claude", "seed")), "Claude Code plugin");
  assert.equal(stepTitle(t, sel("codex", "/usr/bin/codex")), "Codex plugin");
  assert.equal(stepTitle(t, sel("codex", "traecli")), "TraeCode CLI 2.0");
  assert.equal(stepTitle(t, sel("codex", "mycodex")), "mycodex (Codex-format)");
  assert.equal(stepTitle(t, sel("trae-cn")), "TRAE CN integration");
  assert.equal(stepTitle(t, sel("qoder")), "Qoder CLI integration");
  assert.equal(stepTitle(t, sel("kimicode")), "Kimi Code CLI integration");
  assert.equal(countSteps({ selected: ["claude", "codex", "cursor", "cli"], claudeBins: ["a", "b"], codexBins: ["c"] }), 8);
});

test("win32: a node on PATH older than the runtime needs is not registered; the running node is", () => {
  const privateNode = "C:\\Users\\j\\AppData\\Local\\OpenViking\\node\\node.exe";
  const at = (answer) => {
    const asked = [];
    const platform = createPlatform({
      os: "win32",
      env: { USERPROFILE: "C:\\Users\\j", PATH: "C:\\Program Files\\nodejs;C:\\Users\\j\\AppData\\Local\\OpenViking\\node" },
      execPath: privateNode,
      probe: memoryProbe({ files: ["C:\\Program Files\\nodejs\\node.exe", privateNode], caseInsensitive: true, pathFlavour: win32 }),
      spawnSync: (cmd, args) => { asked.push([cmd, ...args]); return answer; },
    });
    return { platform, result: checkPathNode(platform), asked };
  };
  const old = at({ status: 0, stdout: "16.20.2\n" });
  assert.equal(old.platform.nodeBin, "C:\\Program Files\\nodejs\\node.exe");
  assert.deepEqual(old.asked, [["C:\\Program Files\\nodejs\\node.exe", "-p", "process.versions.node"]]);
  assert.equal(old.result.platform.nodeBin, privateNode);
  assert.equal(old.result.platform.home, "C:\\Users\\j");
  assert.equal(old.result.version, "16.20.2");
  assert.equal(old.result.floor, 22);
  assert.equal(at({ status: 0, stdout: "20.11.1\n" }).result, null, "18+ has the fetch the hooks use");
  assert.equal(at({ status: 1, stdout: "" }).result.version, "", "a node that cannot answer counts as too old");
  // The running node is the one on PATH, or POSIX: nothing to check.
  const same = createPlatform({ os: "win32", env: { USERPROFILE: "C:\\Users\\j", PATH: "C:\\n" }, execPath: "C:\\n\\node.exe",
    probe: memoryProbe({ files: ["C:\\n\\node.exe"], caseInsensitive: true, pathFlavour: win32 }), spawnSync: () => { throw new Error("not asked"); } });
  assert.equal(checkPathNode(same), null);
  // Under the launcher the running node is first on PATH; a restarted agent's PATH decides.
  const launched = createPlatform({ os: "win32", env: { USERPROFILE: "C:\\Users\\j", PATH: "C:\\n", OPENVIKING_AGENT_PATH: "C:\\old;C:\\n" }, execPath: "C:\\n\\node.exe",
    probe: memoryProbe({ files: ["C:\\n\\node.exe", "C:\\old\\node.exe"], caseInsensitive: true, pathFlavour: win32 }), spawnSync: () => ({ status: 0, stdout: "16.20.2\n" }) });
  assert.equal(checkPathNode(launched).found, "C:\\old\\node.exe");
  assert.equal(checkPathNode(createPlatform({ os: "linux", env: { HOME: "/h" } })), null);
});

test("win32: no node on the PATH a newly started agent gets is reported; configs get the running node", () => {
  const platform = createPlatform({ os: "win32", env: { USERPROFILE: "C:\\Users\\j", PATH: "C:\\fnm;C:\\Windows", OPENVIKING_AGENT_PATH: "C:\\Windows" }, execPath: "C:\\fnm\\node.exe",
    probe: memoryProbe({ files: ["C:\\fnm\\node.exe"], caseInsensitive: true, pathFlavour: win32 }), spawnSync: () => { throw new Error("not asked"); } });
  const result = checkPathNode(platform);
  assert.equal(result.found, "");
  assert.equal(result.platform.nodeBin, "C:\\fnm\\node.exe");
});
