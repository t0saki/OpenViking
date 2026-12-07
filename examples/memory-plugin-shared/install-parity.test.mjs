/**
 * install.sh and the Node engine (installer/install.mjs) must do the same
 * thing: for every scenario below, both run with the same arguments and the
 * same fake CLIs in two fresh homes, and the exit status, the normalised file
 * tree and the logged CLI calls must match. A harness or a call on one side
 * only is a failure, and the failure message is a diff of the two.
 *
 * Linux and macOS only (install.sh needs bash). Runs from the staged bundle,
 * which is built once outside the repo (testing/staged-bundle.mjs).
 *
 * Run everything:
 *   node --test examples/memory-plugin-shared/install-parity.test.mjs
 * Run one scenario (names are "agent: <id>" or "core: <what>"; the helpers' own
 * tests are under "parity test helpers"):
 *   node --test --test-name-pattern="agent: cursor" examples/memory-plugin-shared/install-parity.test.mjs
 * Keep the temp homes for a look afterwards (the path is printed at exit):
 *   OPENVIKING_PARITY_KEEP=1 node --test ...
 * Stage the bundle somewhere else (default <tmpdir>/openviking-test-bundle):
 *   OPENVIKING_TEST_BUNDLE_DIR=/path node --test ...
 */

import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, symlinkSync, writeFileSync } from "node:fs";
import { availableParallelism, tmpdir } from "node:os";
import { delimiter, dirname, join } from "node:path";
import { describe, test } from "node:test";

import { resolveCliLaunch, runCliSync } from "../agent-hook-plugin/lib/cli-launch.mjs";
import { FAKES, installFakeCli, readCliLog } from "./testing/fake-cli.mjs";
import {
  createWorkspace, normaliseCalls, normaliseOutput, replacementsFor, runBoth, runSide, unifiedDiff,
} from "./testing/parity.mjs";
import { stagedBundle } from "./testing/staged-bundle.mjs";
import { withMockOpenViking, writeJson as answerJson } from "./testing/support.mjs";
import { writeZip } from "./testing/zip.mjs";

const posixOnly = process.platform === "win32" ? "install.sh needs bash; the Windows runner proves the engine with its own tests" : false;
const concurrency = Math.max(1, Math.min(4, availableParallelism() - 1));

// An unreachable server: both sides record the same "Cannot reach" note.
const OFFLINE = ["--lang", "en", "--url", "http://127.0.0.1:9", "--api-key", "", "--yes"];
const install = (harness, extra = []) => ["--harness", harness, ...OFFLINE, ...extra];

function writeJsonFile(file, value) {
  mkdirSync(dirname(file), { recursive: true });
  writeFileSync(file, `${JSON.stringify(value, null, 2)}\n`);
}

let bundle;
async function both(scenario) {
  bundle ??= await stagedBundle();
  const result = await runBoth(scenario, bundle);
  assert.ok(result.ok, `\n${result.report}`);
  return result;
}

// One scenario per agent: its CLI (when it has one) on PATH, then an install,
// a re-run in Chinese and an uninstall in the same home, compared after every
// step (files, CLI calls and every line of output).
const AGENTS = [
  { id: "claude", fakes: { claude: true } },
  { id: "codex", fakes: { codex: true } },
  { id: "trae-cli", fakes: { "trae-cli": true } },
  { id: "cursor" },
  { id: "trae" },
  { id: "trae-cn" },
  { id: "zcode" },
  { id: "copilot" },
  { id: "kimicode", fakes: { kimi: true } },
  { id: "codebuddy", fakes: { codebuddy: true } },
  { id: "qoder", fakes: { qodercli: true, qoderclicn: true } },
  { id: "antigravity", fakes: { agy: true } },
  { id: "opencode", fakes: { opencode: true } },
  { id: "pi", fakes: { pi: true } },
  { id: "dsh", fakes: { dsh: true } },
  { id: "cli" },
];

describe("install.sh / engine parity", { skip: posixOnly, concurrency }, () => {
  for (const agent of AGENTS) {
    test(`agent: ${agent.id}`, async () => {
      const { runs } = await both({
        title: `agent ${agent.id}`,
        fakes: agent.fakes,
        snapshotAfter: "each",
        steps: [
          { args: install(agent.id) },
          { args: install(agent.id, ["--lang", "zh"]) },
          { args: ["--harness", agent.id, "--uninstall", "--yes"] },
        ],
      });
      assert.deepEqual(runs.engine.statuses, [0, 0, 0]);
    });
  }

  // Cursor beyond the fresh install above (install.sh install_cursor,
  // cursor_legacy_claude_plugins, skills_predate_ownership, uninstall).
  test("agent: cursor over foreign entries, older OpenViking hooks, an edited skill and legacy Claude plugin ids", async () => {
    await both({
      title: "agent cursor, existing config",
      prepare: (home) => {
        writeJsonFile(join(home, ".cursor", "hooks.json"), {
          version: 1,
          extra: { keep: true },
          hooks: {
            sessionStart: [
              { command: "echo mine" },
              { command: "node /old/agent-integrations/cursor/scripts/hook.mjs sessionStart cursor", timeout: 30 },
            ],
            stop: [{ command: "OPENVIKING_INTEGRATION_ID='openviking-memory' node '/old/x/scripts/hook.mjs' stop cursor # openviking-memory" }],
            custom: [{ command: "mine-too" }],
          },
        });
        writeJsonFile(join(home, ".cursor", "mcp.json"), {
          top: true, mcpServers: { other: { command: "other-server" }, openviking: { command: "old" } },
        });
        mkdirSync(join(home, ".cursor", "rules"), { recursive: true });
        writeFileSync(join(home, ".cursor", "rules", "mine.mdc"), "mine\n");
        mkdirSync(join(home, ".cursor", "skills", "openviking-memory"), { recursive: true });
        writeFileSync(join(home, ".cursor", "skills", "openviking-memory", "SKILL.md"), "edited by the user\n");
        writeJsonFile(join(home, ".claude", "plugins", "installed_plugins.json"), {
          version: 2, plugins: { "openviking-memory@openviking": [], "openviking-memory@old-market": [], "other@x": [] },
        });
      },
      snapshotAfter: "each",
      steps: [
        { args: install("cursor") },
        { args: install("cursor") },
        { args: ["--harness", "cursor", "--uninstall", "--yes"] },
      ],
    });
  });

  test("agent: cursor integration from before skill ownership records replaces untracked skills", async () => {
    await both({
      title: "agent cursor, pre-ownership integration",
      prepare: (home) => {
        writeJsonFile(join(home, ".openviking", "agent-integrations", "cursor", "integration.json"), { old: true });
        mkdirSync(join(home, ".cursor", "skills", "openviking-memory"), { recursive: true });
        writeFileSync(join(home, ".cursor", "skills", "openviking-memory", "SKILL.md"), "old copy\n");
      },
      args: ["--harness", "cursor", "--lang", "zh", "--url", "http://127.0.0.1:9", "--api-key", "", "--yes"],
    });
  });

  // install.sh never runs the Cursor CLI: it is only a detection signal, so a
  // CLI that fails when run still selects Cursor and is never called.
  test("agent: cursor detected from a cursor-agent CLI that fails when run", async () => {
    await both({
      title: "agent cursor, detected from cursor-agent",
      fakes: { "cursor-agent": { behavior: "fail", stderr: "cursor-agent: broken\n" } },
      args: OFFLINE,
    });
  });

  // TRAE and TRAE CN beyond the fresh install above (install.sh
  // install_trae_variant, trae_mcp_path, skills_predate_ownership, uninstall).
  // TRAE has no CLI and install.sh checks no version, so there is no
  // too-old or failing-CLI case to compare.
  for (const id of ["trae", "trae-cn"]) {
    test(`agent: ${id} over foreign entries, older OpenViking hooks, a legacy MCP server and the user's skills`, async () => {
      await both({
        title: `agent ${id}, existing config`,
        prepare: (home) => {
          writeJsonFile(join(home, `.${id}`, "hooks.json"), {
            version: 1,
            extra: { keep: true },
            hooks: {
              SessionStart: [
                { hooks: [{ type: "command", command: "echo mine" }] },
                { hooks: [{ type: "command", command: `OPENVIKING_INTEGRATION_ID='openviking-memory' '/old/node' '/old/.openviking/agent-integrations/${id}/scripts/hook.mjs' session-start ${id} # openviking-memory` }] },
              ],
              UserPromptSubmit: [{ hooks: [{ type: "command", command: "node /x/openviking/trae-auto-recall.mjs" }] }],
              PreToolUse: [{ matcher: "Bash", hooks: [{ type: "command", command: `node 'C:/Users/x/.openviking/agent-integrations/${id}/scripts/uri-guard.mjs' ${id}` }] }],
              Stop: [{ hooks: [{ type: "command", command: "echo bye" }] }],
            },
          });
          writeJsonFile(join(home, `.${id}`, "mcp.json"), {
            top: true, mcpServers: { other: { command: "other-server" }, openviking: { url: "http://127.0.0.1:1933/mcp" } },
          });
          mkdirSync(join(home, `.${id}`, "skills", "ov-memory-doctor"), { recursive: true });
          writeFileSync(join(home, `.${id}`, "skills", "ov-memory-doctor", "SKILL.md"), "edited by the user\n");
          mkdirSync(join(home, `.${id}`, "skills", "my-own"), { recursive: true });
          writeFileSync(join(home, `.${id}`, "skills", "my-own", "SKILL.md"), "mine\n");
        },
        snapshotAfter: "each",
        steps: [
          { args: install(id) },
          { args: install(id) },
          { args: ["--harness", id, "--uninstall", "--yes"] },
        ],
      });
    });
  }

  test("agent: trae-cn integration from before skill ownership records replaces untracked skills", async () => {
    await both({
      title: "agent trae-cn, pre-ownership integration",
      prepare: (home) => {
        writeJsonFile(join(home, ".openviking", "agent-integrations", "trae-cn", "integration.json"), { old: true });
        mkdirSync(join(home, ".trae-cn", "skills", "ov-memory-doctor"), { recursive: true });
        writeFileSync(join(home, ".trae-cn", "skills", "ov-memory-doctor", "SKILL.md"), "old copy\n");
      },
      args: ["--harness", "trae-cn", "--lang", "zh", "--url", "http://127.0.0.1:9", "--api-key", "", "--yes"],
    });
  });

  // A malformed mcp.json stops both installers before anything is written to
  // it, and the uninstall too (host-json-config.mjs readJson).
  test("agent: trae with a malformed mcp.json leaves it alone", async () => {
    await both({
      title: "agent trae, malformed mcp.json",
      prepare: (home) => {
        mkdirSync(join(home, ".trae"), { recursive: true });
        writeFileSync(join(home, ".trae", "mcp.json"), "{ not json\n");
      },
      snapshotAfter: "each",
      steps: [{ args: install("trae") }, { args: ["--harness", "trae", "--uninstall", "--yes"] }],
    });
  });

  // ZCode beyond the fresh install above (install.sh install_zcode :3122-3140,
  // merge-zcode, the uninstall heredoc :2930-2972). ZCode's CLI is only a
  // detection signal and install.sh checks no version, so a failing CLI is
  // the only CLI case to compare.
  const zcodeRuns = [
    { args: install("zcode") },
    { args: install("zcode") },
    { args: ["--harness", "zcode", "--uninstall", "--yes"] },
  ];

  test("agent: zcode over a config.json with foreign entries, older OpenViking hooks and a foreign openviking server", async () => {
    await both({
      title: "agent zcode, existing config",
      prepare: (home) => {
        writeJsonFile(join(home, ".zcode", "cli", "config.json"), {
          theme: "dark",
          model: { name: "glm" },
          hooks: {
            enabled: false,
            timeoutMs: 1000,
            events: {
              SessionStart: [
                { hooks: [{ type: "command", command: "echo mine" }] },
                { hooks: [{ type: "command", command: "OPENVIKING_INTEGRATION_ID='openviking-memory' '/old/node' '/old/.openviking/agent-integrations/zcode/scripts/hook.mjs' session-start zcode # openviking-memory" }] },
              ],
              PreToolUse: [{ matcher: "Bash", hooks: [{ type: "process", command: "node", args: ["/x/guard.mjs"] }] }],
              PostToolUse: [{ hooks: [{ type: "command", command: "echo after" }] }],
            },
          },
          mcp: { servers: { other: { command: "other-server" }, openviking: { url: "http://127.0.0.1:1933/mcp" } } },
        });
        mkdirSync(join(home, ".zcode", "skills", "ov-memory-doctor"), { recursive: true });
        writeFileSync(join(home, ".zcode", "skills", "ov-memory-doctor", "SKILL.md"), "edited by the user\n");
        mkdirSync(join(home, ".zcode", "skills", "my-own"), { recursive: true });
        writeFileSync(join(home, ".zcode", "skills", "my-own", "SKILL.md"), "mine\n");
      },
      snapshotAfter: "each",
      steps: zcodeRuns,
    });
  });

  test("agent: zcode over our own earlier install keeps the user's settings and replaces our entries", async () => {
    await both({
      title: "agent zcode, earlier install",
      prepare: (home) => {
        writeJsonFile(join(home, ".zcode", "cli", "config.json"), {
          hooks: {
            enabled: true,
            events: {
              Stop: [{ hooks: [{ type: "command", command: "node /old/.openviking/agent-integrations/zcode/scripts/hook.mjs stop zcode", timeout: 30 }] }],
            },
          },
          mcp: { servers: { openviking: { command: "node", args: ["/old/servers/mcp-proxy.mjs"], env: { OPENVIKING_INTEGRATION_ID: "openviking-memory" } } } },
        });
        writeJsonFile(join(home, ".openviking", "agent-integrations", "zcode", "integration.json"), { old: true });
        mkdirSync(join(home, ".zcode", "skills", "openviking-memory"), { recursive: true });
        writeFileSync(join(home, ".zcode", "skills", "openviking-memory", "SKILL.md"), "old copy\n");
      },
      snapshotAfter: "each",
      steps: zcodeRuns,
    });
  });

  // A malformed config.json stops the install after the intermediate files are
  // written (install.sh:3134-3135) and is never rewritten; the uninstall skips it.
  test("agent: zcode with a malformed config.json leaves it alone", async () => {
    await both({
      title: "agent zcode, malformed config.json",
      prepare: (home) => {
        mkdirSync(join(home, ".zcode", "cli"), { recursive: true });
        writeFileSync(join(home, ".zcode", "cli", "config.json"), "{ not json\n");
      },
      snapshotAfter: "each",
      steps: [{ args: install("zcode") }, { args: ["--harness", "zcode", "--uninstall", "--yes"] }],
    });
  });

  test("agent: zcode detected from a zcode CLI that fails when run", async () => {
    await both({
      title: "agent zcode, detected from the CLI",
      fakes: { zcode: { behavior: "fail", stderr: "zcode: broken\n" } },
      args: OFFLINE,
    });
  });

  // Claude Code beyond the fresh install above (install.sh install_claude,
  // choose_statusline, claude_remove_legacy).
  const claudeState = (ws, value) => writeJsonFile(join(ws.state, "claude.json"), value);
  const CLAUDE = [
    {
      what: "an existing config with foreign entries and an earlier installer's leftovers",
      fakes: { claude: true },
      prepare: (home, side, ws) => {
        writeJsonFile(join(home, ".claude", "settings.json"), {
          model: "opus",
          statusLine: { type: "command", command: `node "${home}/.openviking/claude-code-memory-plugin/scripts/statusline.mjs"` },
          extraKnownMarketplaces: { mine: { source: { source: "github", repo: "me/mine" } } },
          hooks: {
            Stop: [
              { hooks: [{ type: "command", command: `node "${home}/.openviking/claude-code-memory-plugin/scripts/auto-capture.mjs"` }] },
              { hooks: [{ type: "command", command: "echo mine" }] },
            ],
            SessionStart: [{ hooks: [{ type: "command", command: `node "${home}/.openviking/claude-code-memory-plugin/scripts/session-start.mjs"` }] }],
          },
        });
        writeJsonFile(join(home, ".claude.json"), {
          mcpServers: {
            openviking: { command: "node", args: [`${home}/.openviking/claude-code-memory-plugin/servers/mcp-proxy.mjs`] },
            other: { command: "other-server" },
          },
        });
        claudeState(ws, {
          marketplaces: [{ name: "openviking-plugins-local", path: `${home}/.openviking/old-marketplace` }],
          plugins: ["claude-code-memory-plugin@openviking-plugins-local"],
        });
      },
      steps: [{ args: install("claude") }, { args: install("claude") }],
    },
    {
      what: "a foreign status line is kept without a tty, replaced with --statusline, skipped with --no-statusline",
      fakes: { claude: true },
      prepare: (home) => writeJsonFile(join(home, ".claude", "settings.json"), {
        statusLine: { type: "command", command: "npx ccstatusline" },
      }),
      steps: [
        { args: install("claude") },
        { args: install("claude", ["--no-statusline"]) },
        { args: install("claude", ["--statusline"]) },
        { args: install("claude", ["--statusline"]) },
      ],
    },
    {
      what: "older than the URL marketplace floor uses the bundle directory",
      fakes: { claude: FAKES.claude({ version: "2.1.100 (Claude Code)" }) },
      steps: [{ args: install("claude") }, { args: install("claude") }],
    },
    {
      what: "a URL marketplace registered by hand is moved to the bundle directory when too old",
      fakes: { claude: FAKES.claude({ version: "2.1.100 (Claude Code)" }) },
      prepare: (home, side, ws) => claudeState(ws, {
        marketplaces: [{ name: "openviking", path: "https://example.invalid/plugins/claude/marketplace.json" }],
        plugins: ["openviking-memory@openviking"],
      }),
      steps: [{ args: install("claude") }],
    },
    {
      what: "no plugin command is skipped as not done",
      fakes: { claude: FAKES.claude({ version: "1.0.80 (Claude Code)", responses: [{ prefix: ["plugin"], exit: 1, stderr: "error: unknown command 'plugin'\n" }] }) },
      steps: [{ args: install("claude") }],
    },
    {
      what: "marketplace add failing everywhere stops the run",
      fakes: { claude: FAKES.claude({ responses: [{ prefix: ["plugin", "marketplace", "add"], exit: 1, stderr: "network down\n" }] }) },
      steps: [{ args: install("claude") }],
    },
    {
      what: "plugin install failing everywhere stops the run",
      fakes: { claude: FAKES.claude({ responses: [{ prefix: ["plugin", "install"], exit: 1, stderr: "install failed\n" }] }) },
      steps: [{ args: install("claude") }],
    },
    {
      what: "plugin update failing is a warning",
      fakes: { claude: FAKES.claude({ responses: [{ prefix: ["plugin", "update"], exit: 1, stderr: "update failed\n" }] }) },
      steps: [{ args: install("claude") }, { args: install("claude") }],
    },
    {
      what: "a custom Claude-format command beside the native one",
      fakes: { claude: true, "claude-internal": FAKES.claude({ version: "0.9.0" }) },
      steps: [
        { args: install("claude", ["--claude-bin", "claude,claude-internal"]) },
        { args: install("claude", ["--claude-bin", "claude,claude-internal"]) },
        { args: ["--harness", "claude", "--claude-bin", "claude,claude-internal", "--uninstall", "--yes"] },
      ],
    },
    {
      what: "CLAUDE_CONFIG_DIR and a custom marketplace name",
      fakes: { claude: true },
      prepare: (home) => mkdirSync(join(home, "cc-config"), { recursive: true }),
      // Relative to the home, the working directory of both runs, so one value serves both sides.
      steps: [{ args: install("claude", ["--statusline"]), env: { OPENVIKING_MARKETPLACE_NAME: "ov-test", CLAUDE_CONFIG_DIR: "cc-config" } }],
    },
  ];
  for (const scenario of CLAUDE) {
    test(`agent: claude, ${scenario.what}`, async () => {
      await both({
        title: `claude ${scenario.what}`,
        fakes: scenario.fakes,
        prepare: scenario.prepare,
        snapshotAfter: "each",
        steps: scenario.steps,
      });
    });
  }

  // Codex beyond the plain run (install.sh install_codex :2715-2760).
  const CODEX_GIT = "https://example.invalid/plugins/memory-plugins.git";
  const codexRuns = (harness = "codex", extra = []) => [
    { args: install(harness, extra) },
    { args: install(harness, extra) },
    { args: ["--harness", harness, "--uninstall", "--yes"] },
  ];

  test("agent: codex, over a foreign config.toml, an old marketplace and a registration elsewhere", async () => {
    const legacy = "openviking-plugins-local";
    await both({
      title: "codex foreign",
      fakes: { codex: true },
      prepare: (home, side, ws) => {
        const codexHome = join(home, ".codex");
        mkdirSync(join(codexHome, `${legacy}-marketplace`, "plugins"), { recursive: true });
        mkdirSync(join(codexHome, "plugins", "cache", legacy, "openviking-memory"), { recursive: true });
        // A cached proxy the validation step checks with node --check.
        const proxy = join(codexHome, "plugins", "cache", "openviking", "openviking-memory", "1.0.0", "servers");
        mkdirSync(proxy, { recursive: true });
        writeFileSync(join(proxy, "mcp-proxy.mjs"), "export {};\n");
        writeFileSync(join(codexHome, "config.toml"), [
          'model = "gpt-x"', "", "[features]", "web_search = true", "",
          `[plugins."openviking-memory@${legacy}"]`, "enabled = true", "",
          '[mcp_servers.other]', 'command = "other-server"', "",
        ].join("\n"));
        writeJsonFile(join(ws.state, "codex.json"), {
          marketplaces: [{ name: "openviking", path: "/srv/elsewhere" }, { name: legacy, path: "/srv/old" }],
          plugins: ["other@else", `openviking-memory@${legacy}`],
        });
      },
      snapshotAfter: "each",
      steps: codexRuns(),
    });
  });

  test("agent: codex, git marketplace unavailable falls back to the bundle directory", async () => {
    await both({
      title: "codex git fails",
      fakes: {
        codex: FAKES.codex({
          responses: [{ argv: ["plugin", "marketplace", "add", CODEX_GIT], exit: 1, stderr: "fatal: could not clone\n" }],
        }),
      },
      snapshotAfter: "each",
      steps: codexRuns().map((step) => ({ ...step, env: { OPENVIKING_CODEX_TOS_GIT_URL: CODEX_GIT } })),
    });
  });

  test("agent: codex, a CLI that fails every marketplace add stops the install", async () => {
    const { runs } = await both({
      title: "codex add fails",
      fakes: {
        codex: FAKES.codex({
          responses: [{
            prefix: ["plugin", "marketplace", "add"], exit: 1, stderr: "marketplace 'openviking' is already added from a different source\n",
          }],
        }),
      },
      args: install("codex"),
    });
    assert.notEqual(runs.sh.status, 0);
  });

  test("agent: codex, plugin add/install and enable failing still write config.toml", async () => {
    await both({
      title: "codex plugin fails",
      fakes: {
        codex: FAKES.codex({
          responses: [
            { prefix: ["plugin", "add"], exit: 1, stderr: "no\n" },
            { prefix: ["plugin", "install"], exit: 1, stderr: "no\n" },
            { prefix: ["plugin", "enable"], exit: 1, stderr: "no\n" },
          ],
        }),
      },
      args: install("codex"),
    });
  });

  test("agent: codex, --codex-bin with a Codex-format CLI and a missing codex", async () => {
    await both({
      title: "codex bins",
      fakes: { "codex-internal": FAKES.codex() },
      snapshotAfter: "each",
      steps: codexRuns("codex,cursor", ["--codex-bin", "codex,codex-internal"]),
    });
  });

  // GitHub Copilot beyond the plain run (install.sh install_copilot :3142-3159,
  // uninstall :3034-3040). No copilot CLI is ever called, so there is no
  // too-old or failing-CLI case; a config that cannot be parsed is the failure.
  const COPILOT = [
    {
      what: "over foreign hooks, a foreign MCP server and another OpenViking hook file",
      prepare: (home) => {
        const hooks = join(home, ".copilot", "hooks");
        writeJsonFile(join(hooks, "theirs.json"), { version: 1, hooks: { sessionStart: [{ type: "command", bash: "echo mine" }] } });
        // Copilot loads every file in hooks/: install.sh warns about this one and leaves it.
        writeJsonFile(join(hooks, "old-openviking.json"), { version: 1, hooks: { sessionStart: [{ type: "command", bash: "node openviking.mjs" }] } });
        writeJsonFile(join(home, ".copilot", "mcp-config.json"), { mcpServers: { other: { type: "stdio", command: "other-server", args: [] } } });
      },
    },
    {
      what: "under COPILOT_HOME",
      prepare: (home) => mkdirSync(join(home, "copilot home"), { recursive: true }),
      // Relative to the home, the working directory of both runs, so one value serves both sides.
      env: { COPILOT_HOME: "copilot home" },
    },
    {
      what: "a malformed mcp-config.json is left alone",
      prepare: (home) => {
        mkdirSync(join(home, ".copilot"), { recursive: true });
        writeFileSync(join(home, ".copilot", "mcp-config.json"), "{ not json\n");
      },
    },
  ];
  for (const scenario of COPILOT) {
    test(`agent: copilot, ${scenario.what}`, async () => {
      await both({
        title: `copilot ${scenario.what}`,
        prepare: scenario.prepare,
        snapshotAfter: "each",
        steps: [
          { args: install("copilot"), env: scenario.env },
          { args: install("copilot"), env: scenario.env },
          { args: ["--harness", "copilot", "--uninstall", "--yes"], env: scenario.env },
        ],
      });
    });
  }

  // Qoder CLI beyond the plain round trip: what a user's machine already has,
  // a CLI that refuses a step, and no CLI at all (install.sh:3317-3470, 3766).
  describe("agent: qoder", () => {
    const qoder = (args, more = {}) => both({ title: `qoder ${more.title || ""}`.trim(), snapshotAfter: "each", ...more, steps: args.map((a) => ({ args: a })) });
    const QODER_ROUND = [install("qoder"), ["--harness", "qoder", "--uninstall", "--yes"]];

    test("agent: qoder over foreign marketplaces, plugins and a stale cache", async () => {
      const result = await qoder([install("qoder"), install("qoder"), QODER_ROUND[1]], {
        title: "foreign entries",
        fakes: { qodercli: true },
        prepare: (home, side, ws) => {
          // An `openviking` marketplace added from GitHub is replaced; the rest stays.
          writeJsonFile(join(ws.state, "qodercli.json"), {
            marketplaces: [
              { name: "openviking", path: "https://github.com/volcengine/OpenViking" },
              { name: "other", path: "/opt/other-marketplace" },
            ],
            plugins: ["other-plugin@other"],
          });
          writeJsonFile(join(home, ".qoder", "plugins", "cache", "openviking", "openviking-memory", "0.0.1", "stale.json"), { stale: true });
          writeJsonFile(join(home, ".qoder", "plugins", "cache", "other", "other-plugin", "1.0.0", "keep.json"), { keep: true });
          writeJsonFile(join(home, ".qoder", "settings.json"), { theme: "dark", hooks: { Stop: [] } });
        },
      });
      for (const side of ["sh", "engine"]) {
        const state = JSON.parse(readFileSync(join(result.runs[side].ws.state, "qodercli.json"), "utf8"));
        assert.deepEqual(state.marketplaces, [{ name: "other", path: "/opt/other-marketplace" }], `${side}: foreign marketplace kept`);
        assert.deepEqual(state.plugins, ["other-plugin@other"], `${side}: foreign plugin kept`);
      }
    });

    test("agent: qoder honours QODER_CONFIG_DIR and ignores the CLI version on POSIX", async () => {
      // cwd is the home on both sides, so a relative config dir lands in it.
      await both({
        title: "qoder config dir",
        fakes: { qodercli: FAKES.qodercli({ version: "1.0.0" }) },
        prepare: (home) => writeJsonFile(join(home, "qcfg", "plugins", "cache", "openviking", "stale.json"), { stale: true }),
        snapshotAfter: "each",
        steps: QODER_ROUND.map((args) => ({ args, env: { QODER_CONFIG_DIR: "qcfg" } })),
      });
    });

    test("agent: qoder when the CLI cannot install the plugin", async () => {
      await qoder(QODER_ROUND, {
        title: "install refused",
        fakes: {
          qodercli: FAKES.qodercli({ responses: [
            { prefix: ["plugins", "marketplace", "add"], exit: 1, stderr: "Error: cannot add marketplace\n" },
            { prefix: ["plugins", "install"], exit: 1, stderr: "Error: plugin not found\n" },
          ] }),
        },
      });
    });

    test("agent: qoder when the CLI cannot uninstall the plugin", async () => {
      await qoder(QODER_ROUND, {
        title: "uninstall refused",
        fakes: { qoderclicn: FAKES.qoderclicn({ responses: [{ prefix: ["plugins", "uninstall"], exit: 1, stderr: "Error: busy\n" }] }) },
      });
    });

    test("agent: qoder with no Qoder CLI on PATH", async () => {
      await qoder(QODER_ROUND, { title: "no cli" });
    });
  });

  // CodeBuddy Code beyond the plain round trip: what a user's machine already
  // has, a CLI that refuses or breaks, and no CLI at all (install.sh:3317-3470,
  // 3765). install.sh has no CodeBuddy version floor, so there is no too-old case.
  describe("agent: codebuddy", () => {
    const UNINSTALL = ["--harness", "codebuddy", "--uninstall", "--yes"];
    const codebuddy = (args, more = {}) => both({ title: `codebuddy ${more.title || ""}`.trim(), snapshotAfter: "each", ...more, steps: args.map((a) => ({ args: a })) });

    test("agent: codebuddy over foreign marketplaces, plugins, settings and a stale install", async () => {
      const result = await codebuddy([install("codebuddy"), install("codebuddy"), UNINSTALL], {
        title: "foreign entries",
        fakes: { codebuddy: true },
        prepare: (home, side, ws) => {
          // An `openviking` marketplace added from GitHub is replaced by `add`; the rest stays.
          writeJsonFile(join(ws.state, "codebuddy.json"), {
            marketplaces: [
              { name: "openviking", path: "https://github.com/volcengine/OpenViking" },
              { name: "other", path: "/opt/other-marketplace" },
            ],
            plugins: ["other-plugin@other", "openviking-memory@openviking"],
          });
          writeJsonFile(join(home, ".codebuddy", "plugins", "cache", "openviking", "openviking-memory", "0.0.1", "stale.json"), { stale: true });
          writeJsonFile(join(home, ".codebuddy", "plugins", "cache", "other", "other-plugin", "1.0.0", "keep.json"), { keep: true });
          writeJsonFile(join(home, ".codebuddy", "settings.json"), { theme: "dark", hooks: { Stop: [] } });
          // A previous install's marketplace with a file the new one does not ship.
          writeJsonFile(join(home, ".openviking", "agent-integrations", "codebuddy", "marketplace", "openviking-memory", "old.json"), { old: true });
        },
      });
      for (const side of ["sh", "engine"]) {
        const state = JSON.parse(readFileSync(join(result.runs[side].ws.state, "codebuddy.json"), "utf8"));
        assert.deepEqual(state.marketplaces, [{ name: "other", path: "/opt/other-marketplace" }], `${side}: foreign marketplace kept`);
        assert.deepEqual(state.plugins, ["other-plugin@other"], `${side}: foreign plugin kept`);
      }
    });

    test("agent: codebuddy when the CLI cannot register or install the plugin", async () => {
      await codebuddy([install("codebuddy"), UNINSTALL], {
        title: "install refused",
        fakes: {
          codebuddy: FAKES.codebuddy({ responses: [
            { prefix: ["plugin", "marketplace", "add"], exit: 1, stderr: "Error: cannot add marketplace\n" },
            { prefix: ["plugin", "install"], exit: 1, stderr: "Error: plugin not found\n" },
          ] }),
        },
      });
    });

    test("agent: codebuddy when the CLI cannot uninstall a plugin it still lists", async () => {
      await codebuddy([install("codebuddy"), UNINSTALL], {
        title: "uninstall refused",
        fakes: {
          codebuddy: FAKES.codebuddy({ responses: [
            { prefix: ["plugin", "uninstall"], exit: 1, stderr: "Error: busy\n" },
            { prefix: ["plugin", "list"], stdout: "  openviking-memory@openviking\n" },
          ] }),
        },
      });
    });

    test("agent: codebuddy when uninstall fails but the plugin is no longer listed", async () => {
      await codebuddy([install("codebuddy"), UNINSTALL], {
        title: "uninstall already gone",
        fakes: {
          codebuddy: FAKES.codebuddy({ responses: [
            { prefix: ["plugin", "uninstall"], exit: 1, stderr: "Plugin not installed\n" },
            { prefix: ["plugin", "list"], stdout: "No plugins installed\n" },
          ] }),
        },
      });
    });

    test("agent: codebuddy with a CLI that fails every command", async () => {
      await codebuddy([install("codebuddy"), UNINSTALL], {
        title: "broken cli",
        fakes: { codebuddy: { behavior: "fail", stderr: "codebuddy: broken\n" } },
      });
    });

    test("agent: codebuddy with no CLI on PATH", async () => {
      await codebuddy([install("codebuddy"), UNINSTALL], {
        title: "no cli",
        prepare: (home) => writeJsonFile(join(home, ".codebuddy", "settings.json"), { theme: "dark" }),
      });
    });

    // No --harness: ~/.codebuddy alone selects CodeBuddy (install.sh:637), plus the CLI step.
    test("agent: codebuddy detected from ~/.codebuddy without a CLI", async () => {
      await codebuddy([OFFLINE, UNINSTALL], {
        title: "detected",
        prepare: (home) => writeJsonFile(join(home, ".codebuddy", "settings.json"), { theme: "dark" }),
      });
    });
  });

  // Kimi Code beyond the plain round trip (install.sh install_kimicode,
  // :2974-3004 uninstall, :3698-3729 validate). install.sh never runs the kimi
  // CLI and has no version floor; it only detects it (install.sh:636), so a
  // broken CLI matters for detection alone.
  describe("agent: kimicode", () => {
    const UNINSTALL = ["--harness", "kimicode", "--uninstall", "--yes"];
    const kimi = (steps, more = {}) => both({ title: `kimicode ${more.title || ""}`.trim(), snapshotAfter: "each", ...more, steps });
    const registry = (home, dir = ".kimi-code") => join(home, dir, "plugins", "installed.json");

    test("agent: kimicode over a registry with foreign plugins, a stale managed copy and an old helper", async () => {
      const result = await kimi([{ args: install("kimicode") }, { args: install("kimicode") }, { args: UNINSTALL }], {
        title: "foreign entries",
        fakes: { kimi: true },
        prepare: (home) => {
          writeJsonFile(registry(home), {
            version: 1,
            extra: { keep: true },
            plugins: [
              { id: "other-plugin", root: "/opt/other", source: "local-path", enabled: true },
              { id: "openviking-memory", root: "/old/root", source: "local-path", enabled: true, installedAt: "2025-01-01T00:00:00.000Z", originalSource: "/gone" },
            ],
          });
          writeJsonFile(join(home, ".kimi-code", "plugins", "managed", "openviking-memory", "stale.json"), { stale: true });
          writeJsonFile(join(home, ".kimi-code", "plugins", "managed", "other-plugin", "keep.json"), { keep: true });
          mkdirSync(join(home, ".openviking", "agent-integrations", "kimicode", "lib", "install"), { recursive: true });
          writeFileSync(join(home, ".openviking", "agent-integrations", "kimicode", "lib", "install", "kimicode-plugin.mjs"), "// old helper\n");
        },
      });
      for (const side of ["sh", "engine"]) {
        const value = JSON.parse(readFileSync(registry(result.runs[side].home), "utf8"));
        assert.deepEqual(value.extra, { keep: true }, `${side}: foreign key kept`);
        assert.deepEqual(value.plugins.map((plugin) => plugin.id), ["other-plugin"], `${side}: foreign plugin kept`);
      }
    });

    test("agent: kimicode keeps a switched-off plugin off", async () => {
      await kimi([{ args: install("kimicode") }, { args: install("kimicode") }], {
        title: "switched off",
        prepare: (home) => writeJsonFile(registry(home), { version: 1, plugins: [{ id: "openviking-memory", root: "/old", enabled: false }] }),
      });
    });

    test("agent: kimicode with an invalid registry stops the install and the uninstall", async () => {
      await kimi([{ args: install("kimicode") }, { args: UNINSTALL }], {
        title: "invalid registry",
        prepare: (home) => {
          mkdirSync(join(home, ".kimi-code", "plugins"), { recursive: true });
          writeFileSync(registry(home), "{ not json\n");
        },
      });
    });

    test("agent: kimicode with an invalid registry and a managed copy runs the helper on uninstall", async () => {
      await kimi([{ args: UNINSTALL }], {
        title: "invalid registry, managed copy",
        prepare: (home) => {
          // install.sh lets an existing managed copy override "invalid" (install.sh:2991)
          // and leaves the registry to the helper; this stub helper shows it was asked.
          writeJsonFile(join(home, ".kimi-code", "plugins", "managed", "openviking-memory", "kimi.plugin.json"), { name: "openviking-memory" });
          mkdirSync(join(home, ".openviking", "agent-integrations", "kimicode", "lib", "install"), { recursive: true });
          writeFileSync(join(home, ".openviking", "agent-integrations", "kimicode", "lib", "install", "kimicode-plugin.mjs"), "process.exit(0);\n");
          writeFileSync(registry(home), "{ not json\n");
        },
      });
    });

    test("agent: kimicode installed but its uninstall helper is missing", async () => {
      await kimi([{ args: UNINSTALL }], {
        title: "helper missing",
        prepare: (home) => writeJsonFile(registry(home), { version: 1, plugins: [{ id: "openviking-memory", root: "/x" }] }),
      });
    });

    test("agent: kimicode honours KIMI_CODE_HOME", async () => {
      // cwd is the home on both sides, so a relative KIMI_CODE_HOME lands in it.
      await both({
        title: "kimicode home",
        prepare: (home) => writeJsonFile(registry(home, "kc"), { version: 1, plugins: [{ id: "other-plugin", root: "/opt/other" }] }),
        snapshotAfter: "each",
        steps: [install("kimicode"), install("kimicode"), UNINSTALL].map((args) => ({ args, env: { KIMI_CODE_HOME: "kc" } })),
      });
    });

    test("agent: kimicode detected from a kimi CLI that fails when run", async () => {
      await both({ title: "kimicode broken cli", fakes: { kimi: { behavior: "fail", stderr: "kimi: broken\n" } }, args: OFFLINE });
    });

    test("agent: kimicode detected from ~/.kimi-code with no CLI", async () => {
      await both({ title: "kimicode no cli", prepare: (home) => mkdirSync(join(home, ".kimi-code")), args: OFFLINE });
    });
  });

  // Antigravity beyond the fresh install above (install.sh install_antigravity,
  // its uninstall block and validation). install.sh never runs agy: it is only
  // a detection signal next to ~/.gemini/config, and no version is checked.
  describe("agent: antigravity", () => {
    const UNINSTALL = ["--harness", "antigravity", "--uninstall", "--yes"];
    const config = (home, ...parts) => join(home, ".gemini", "config", ...parts);
    const antigravity = (steps, scenario) => both({ fakes: { agy: true }, snapshotAfter: "each", ...scenario, title: `agent antigravity, ${scenario.title}`, steps: steps.map((args) => ({ args })) });

    test("agent: antigravity over an older OpenViking plugin, other plugins and the user's own config", async () => {
      await antigravity([install("antigravity"), install("antigravity"), UNINSTALL], {
        title: "existing config",
        prepare: (home) => {
          const old = config(home, "plugins", "openviking-memory");
          writeJsonFile(join(old, "plugin.json"), { name: "openviking-memory", version: "0.0.1" });
          writeJsonFile(join(old, "hooks.json"), {
            "openviking-memory": {
              SessionStart: [{ type: "command", command: "OPENVIKING_INTEGRATION_ID='openviking-memory' '/old/node' '/old/.openviking/agent-integrations/antigravity/scripts/hook.mjs' session-start antigravity # openviking-memory" }],
            },
          });
          mkdirSync(join(old, "scripts"), { recursive: true });
          writeFileSync(join(old, "scripts", "stale.mjs"), "old\n");
          writeJsonFile(config(home, "plugins", "other-plugin", "plugin.json"), { name: "other-plugin" });
          writeJsonFile(config(home, "plugins", "other-plugin", "hooks.json"), { "other-plugin": { Stop: [{ type: "command", command: "echo mine" }] } });
          writeJsonFile(config(home, "hooks.json"), { mine: { Stop: [{ type: "command", command: "echo bye" }] } });
          writeJsonFile(config(home, "mcp_config.json"), { mcpServers: { other: { command: "other-server" } } });
        },
      });
    });

    test("agent: antigravity keeps an OpenViking MCP server the user configured", async () => {
      await antigravity([install("antigravity"), install("antigravity"), UNINSTALL], {
        title: "user MCP server",
        prepare: (home) => {
          mkdirSync(config(home), { recursive: true });
          writeFileSync(config(home, "mcp_config.json"), "{\n  // mine\n  \"mcpServers\": { \"OpenViking-cloud\": { \"serverUrl\": \"http://127.0.0.1:1933/mcp\" } }\n}\n");
        },
      });
    });

    test("agent: antigravity leaves a plugin directory of the same name that it did not write", async () => {
      await antigravity([install("antigravity"), UNINSTALL], {
        title: "foreign plugin directory",
        prepare: (home) => {
          writeJsonFile(config(home, "plugins", "openviking-memory", "plugin.json"), { name: "someone-else" });
          writeFileSync(config(home, "plugins", "openviking-memory", "hooks.json"), "{\"mine\": {}}\n");
        },
      });
    });

    test("agent: antigravity detected from ~/.gemini/config with no agy on PATH", async () => {
      await antigravity([OFFLINE, UNINSTALL], {
        title: "no cli",
        fakes: {},
        prepare: (home) => mkdirSync(config(home), { recursive: true }),
      });
    });

    test("agent: antigravity detected from an agy CLI that fails when run", async () => {
      await antigravity([OFFLINE], {
        title: "broken cli",
        fakes: { agy: { behavior: "fail", stderr: "agy: broken\n" } },
      });
    });
  });

  // OpenCode beyond the fresh install above (install.sh install_opencode,
  // opencode_config_file, opencode_write_config, its validation and next
  // steps). install.sh only looks for `opencode` on PATH and never runs it, so
  // there is no version floor; --uninstall leaves OpenCode alone.
  describe("agent: opencode", () => {
    const UNINSTALL = ["--harness", "opencode", "--uninstall", "--yes"];
    const oc = (home, ...parts) => join(home, ".config", "opencode", ...parts);
    const opencode = (steps, scenario) => both({ fakes: { opencode: true }, snapshotAfter: "each", ...scenario, title: `agent opencode, ${scenario.title}`, steps: steps.map((args) => ({ args })) });

    test("agent: opencode over a foreign config, an older npm plugin entry and a stale plugin tree", async () => {
      await opencode([install("opencode"), install("opencode"), UNINSTALL], {
        title: "existing config",
        prepare: (home) => {
          writeJsonFile(oc(home, "opencode.json"), {
            $schema: "https://opencode.ai/config.json",
            theme: "dark",
            plugin: ["@openviking/opencode-plugin@0.1.0", "other-plugin"],
            mcp: {
              other: { type: "local", command: ["other-server"], enabled: true },
              openviking: { type: "remote", url: "http://127.0.0.1:1933/mcp" },
            },
          });
          mkdirSync(oc(home, "plugins", "openviking", "lib"), { recursive: true });
          writeFileSync(oc(home, "plugins", "openviking", "lib", "stale.mjs"), "old\n");
          writeFileSync(oc(home, "plugins", "openviking.js"), "// old wrapper\n");
          writeFileSync(oc(home, "plugins", "mine.js"), "export default {}\n");
        },
      });
    });

    test("agent: opencode edits opencode.jsonc when it lists plugins, keeping its comments", async () => {
      await opencode([install("opencode"), install("opencode")], {
        title: "jsonc with plugins",
        prepare: (home) => {
          writeJsonFile(oc(home, "opencode.json"), { theme: "dark" });
          writeFileSync(oc(home, "opencode.jsonc"), "{\n  // my plugins\n  \"plugin\": [\"other-plugin\"],\n}\n");
        },
      });
    });

    test("agent: opencode keeps an OpenViking MCP entry the user switched off", async () => {
      await opencode([install("opencode")], {
        title: "switched-off MCP entry",
        prepare: (home) => {
          mkdirSync(oc(home), { recursive: true });
          writeFileSync(oc(home, "opencode.jsonc"), "{\n  \"mcp\": { \"openviking\": { \"type\": \"local\", \"command\": [\"x\"], \"enabled\": false } }\n}\n");
        },
      });
    });

    test("agent: opencode with a malformed opencode.json", async () => {
      await opencode([install("opencode")], {
        title: "malformed config",
        prepare: (home) => {
          mkdirSync(oc(home), { recursive: true });
          writeFileSync(oc(home, "opencode.json"), "{ not json\n");
        },
      });
    });

    test("agent: opencode with no opencode CLI on PATH", async () => {
      await opencode([install("opencode"), UNINSTALL], { title: "no cli", fakes: {} });
    });

    test("agent: opencode detected from an opencode CLI that fails when run", async () => {
      await opencode([OFFLINE, install("opencode")], {
        title: "broken cli",
        fakes: { opencode: { behavior: "fail", stderr: "opencode: broken\n" } },
      });
    });
  });

  // pi beyond the fresh install above (install.sh install_pi, its validation
  // and next steps). install.sh checks only that `pi` and `npm` are on PATH and
  // that its own Node is >= 22.19 (the Node floor is unit-tested: both sides
  // run on the same Node here); --uninstall leaves pi alone.
  describe("agent: pi", () => {
    const UNINSTALL = ["--harness", "pi", "--uninstall", "--yes"];
    const ext = (home, ...parts) => join(home, ".pi", "agent", "extensions", ...parts);
    const pi = (steps, scenario) => both({ fakes: { pi: true }, snapshotAfter: "each", ...scenario, title: `agent pi, ${scenario.title}`, steps: steps.map((args) => ({ args })) });
    const seedOldInstall = (home) => {
      mkdirSync(ext(home, "openviking", "lib"), { recursive: true });
      writeFileSync(ext(home, "openviking", "index.ts"), "// old copy\n");
      writeFileSync(ext(home, "openviking", "lib", "stale.mjs"), "old\n");
    };

    test("agent: pi over an older copy, another extension and the user's pi settings", async () => {
      await pi([install("pi"), install("pi"), UNINSTALL], {
        title: "existing extensions",
        prepare: (home) => {
          seedOldInstall(home);
          // What an interrupted install.sh leaves behind.
          mkdirSync(ext(home, "openviking.tmp"), { recursive: true });
          writeFileSync(ext(home, "openviking.tmp", "index.ts"), "// half copied\n");
          mkdirSync(ext(home, "mine"), { recursive: true });
          writeFileSync(ext(home, "mine", "index.ts"), "export default () => {}\n");
          writeJsonFile(join(home, ".pi", "agent", "settings.json"), {
            theme: "dark", packages: ["npm:other-pi-package", join(home, ".pi", "agent", "extensions", "openviking")],
          });
        },
      });
    });

    test("agent: pi still listed as a package and a failing pi remove", async () => {
      await pi([install("pi")], {
        title: "stale package entry",
        fakes: {
          pi: {
            responses: [
              { prefix: ["remove"], exit: 1, stderr: "pi: no such package\n" },
              { argv: ["list"], stdout: "User packages:\n  ~/.pi/agent/extensions/openviking\n" },
            ],
          },
        },
      });
    });

    test("agent: pi with npm ci failing keeps the existing extension", async () => {
      await pi([install("pi")], { title: "npm ci fails", fakes: { pi: true, npm: { ciFails: true } }, prepare: seedOldInstall });
    });

    test("agent: pi with dependencies that do not load keeps the existing extension", async () => {
      await both({
        title: "agent pi, bridge import fails",
        fakes: { pi: true },
        prepare: seedOldInstall,
        snapshotAfter: "each",
        steps: [{ args: install("pi"), env: { OPENVIKING_FAKE_NPM_MODULES: null } }],
      });
    });

    test("agent: pi without npm", async () => {
      await pi([install("pi")], { title: "no npm", fakes: { pi: true, npm: false } });
    });

    test("agent: pi with no pi CLI on PATH", async () => {
      await pi([install("pi"), UNINSTALL], { title: "no cli", fakes: {} });
    });

    test("agent: pi detected from a pi CLI that fails when run", async () => {
      await pi([OFFLINE, install("pi")], {
        title: "broken cli",
        fakes: { pi: { behavior: "fail", stderr: "pi: broken\n" } },
      });
    });
  });

  // dsh beyond the fresh install above (install.sh have_npm_dsh :546-560,
  // select_dsh_profile :1402-1419, install_dsh :1448-1465, validation
  // :3819-3832). install.sh writes nothing for dsh but `dsh plugin add`, has
  // no dsh version floor and leaves dsh alone on --uninstall. Desktop is not
  // offered on Linux (install.sh:1629-1633).
  describe("agent: dsh", () => {
    const PKG = "@openviking/dsh-memory-plugin";
    const UNINSTALL = ["--harness", "dsh", "--uninstall", "--yes"];
    const dsh = (steps, scenario) => both({
      fakes: { dsh: true }, snapshotAfter: "each", ...scenario, title: `agent dsh, ${scenario.title}`,
      steps: steps.map((step) => (Array.isArray(step) ? { args: step } : step)),
    });

    test("agent: dsh over profiles that already hold other bundles and an older copy of ours", async () => {
      await dsh([install("dsh"), install("dsh"), UNINSTALL], {
        title: "existing profiles",
        fakes: {
          dsh: { responses: [{ prefix: ["--profile", "web", "--dump-config"], stdout: "plugins:\n  openviking-memory-runtime: {}\n" }] },
        },
        prepare: (home, side, ws) => {
          writeJsonFile(join(ws.state, "dsh.json"), { web: ["other-bundle", `${PKG}@1.0.0`], work: ["mine"] });
          writeJsonFile(join(home, ".dsh", "profiles", "web", "package.json"), {
            dependencies: { "other-bundle": "^2.0.0", [PKG]: "^1.0.0" },
            dsh: { profile: { bundles: ["other-bundle", PKG] } },
          });
        },
      });
    });

    test("agent: dsh into --dsh-profile, OPENVIKING_DSH_PROFILE and the profile of the dsh session it runs in", async () => {
      await dsh([
        install("dsh", ["--dsh-profile", "work"]),
        { args: install("dsh"), env: { OPENVIKING_DSH_PROFILE: "team" } },
        { args: install("dsh"), env: { DSH_SHELL: "1", DSH_PROFILE: "dev" } },
        // Outside a dsh session its profile variable means nothing.
        { args: install("dsh"), env: { DSH_SHELL: "", DSH_PROFILE: "dev" } },
        { args: install("dsh", ["--dsh-profile", "work"]), env: { DSH_SHELL: "1", DSH_PROFILE: "dev" } },
      ], { title: "profiles" });
    });

    test("agent: dsh --dsh-profile desktop means Desktop, which Linux does not offer", async () => {
      const { runs } = await dsh([install("dsh", ["--dsh-profile", "desktop"])], { title: "desktop profile" });
      assert.equal(runs.sh.status, 2);
    });

    test("agent: dsh whose plugin add fails, then a dsh that fails every command", async () => {
      await dsh([install("dsh")], {
        title: "plugin add fails",
        fakes: { dsh: { responses: [{ prefix: ["plugin", "--profile", "web", "add"], exit: 1, stderr: " ERR_PNPM_FETCH_404\n" }] } },
      });
      await dsh([OFFLINE, install("dsh"), UNINSTALL], {
        title: "broken cli",
        fakes: { dsh: { behavior: "fail", stderr: "dsh: broken\n" } },
      });
    });

    test("agent: dsh with no dsh CLI on PATH", async () => {
      const { runs } = await dsh([OFFLINE, install("dsh"), UNINSTALL], { title: "no cli", fakes: {} });
      assert.deepEqual(runs.sh.statuses, [0, 2, 2]);
    });

    // Desktop's "Manage dsh Command" links its own launcher onto PATH; that
    // dsh is not the npm CLI on any OS (install.sh:546-560).
    test("agent: dsh whose dsh on PATH is DeepSeek Harness Desktop's launcher", async () => {
      const { runs } = await dsh([OFFLINE, install("dsh"), install("dsh", ["--dsh-profile", "desktop"])], {
        title: "desktop launcher on path",
        fakes: {},
        prepare: (home, side, ws) => {
          const bin = join(ws.dir, "Apps", "DeepSeek Harness.app", "Contents", "Resources", "runtime", "cli", "bin");
          installFakeCli(bin, "dsh", FAKES.dsh());
          symlinkSync(join(bin, "dsh"), join(home, "bin", "dsh"));
        },
      });
      assert.deepEqual(runs.sh.statuses, [0, 2, 2]);
    });
  });

  test("core: --help text and flag list are equal", async () => {
    bundle ??= await stagedBundle();
    const out = {};
    for (const side of ["sh", "engine"]) {
      const ws = createWorkspace(side, { label: "help" });
      const run = await runSide(ws, bundle, ["--help"]);
      assert.equal(run.status, 0, `${side} --help exit ${run.status}\n${run.stderr}`);
      out[side] = normaliseOutput(run.stdout, replacementsFor(ws, bundle));
    }
    const flags = (text) => [...new Set(text.match(/(?<![\w-])--[a-z][a-z-]*/gu))].sort();
    assert.deepEqual(flags(out.engine), flags(out.sh), "the flags each --help lists");
    const diff = unifiedDiff(out.sh.split("\n"), out.engine.split("\n"), { from: "install.sh --help", to: "engine --help" });
    assert.equal(diff.length, 0, `\n${diff.join("\n")}`);
  });

  test("core: exit codes for bad arguments", async () => {
    const cases = [
      { args: ["--no-such-flag"], status: 2 },
      { args: ["--lang", "fr", "--yes"], status: 2 },
      { args: ["--harness", "no-such-agent", "--yes"], status: 2 },
      { args: ["--source", "elsewhere", "--yes"], status: 2 },
      { args: ["--dist", "gitlab", "--yes"], status: 2 },
      // DeepSeek Harness Desktop is offered on macOS and Windows only.
      { args: ["--harness", "dsh-desktop", "--yes"], status: 2 },
      // A Claude-format CLI that is not on PATH, and nothing else selected.
      { args: ["--harness", "claude", "--yes"], status: 2 },
    ];
    for (const { args, status } of cases) {
      const { runs } = await both({ title: `exit ${args.join(" ")}`, args });
      assert.equal(runs.sh.status, status, `install.sh ${args.join(" ")}\n${runs.sh.stderr}`);
    }
  });

  test("core: --yes with nothing detected installs the CLI only", async () => {
    await both({ title: "nothing detected", args: OFFLINE });
  });

  test("core: --yes with nothing detected and no npm", async () => {
    await both({ title: "nothing detected, no npm", fakes: { npm: false }, args: OFFLINE });
  });

  test("core: detection without --harness", async () => {
    await both({
      title: "detection",
      fakes: { claude: true, codex: true, opencode: true, kimi: true, agy: true },
      prepare: (home) => {
        mkdirSync(join(home, ".trae"), { recursive: true });
        mkdirSync(join(home, ".copilot"), { recursive: true });
        mkdirSync(join(home, ".cursor"), { recursive: true });
      },
      args: OFFLINE,
    });
  });

  test("core: TraeCode CLI found on PATH joins the Codex-format bins", async () => {
    await both({ title: "traecode detected", fakes: { codex: true, traecli: FAKES["trae-cli"]() }, args: OFFLINE });
  });

  test("core: credentials against a live server, existing ovcli.conf merged", async () => {
    await withMockOpenViking((req, res) => answerJson(res, { status: "ok", result: { status: "ok" } }), async (url) => {
      await both({
        title: "credentials",
        prepare: (home) => writeJsonFile(join(home, ".openviking", "ovcli.conf"), {
          url, api_key: "sk-old-0123456789", account: "acme", custom: { keep: true },
        }),
        steps: [
          // Same server, no key given: the saved key stays.
          { args: ["--harness", "cursor", "--lang", "en", "--url", url, "--yes"] },
          // Same server, a new key: rotated, backed up.
          { args: ["--harness", "cursor", "--lang", "en", "--url", url, "--api-key", "sk-new-9876543210", "--yes"] },
        ],
        snapshotAfter: "each",
      });
    });
  });

  test("core: a new URL with a key that belongs to another server is refused", async () => {
    await both({
      title: "url change refused (legacy key)",
      prepare: (home) => {
        writeJsonFile(join(home, ".openviking", "ovcli.conf"), { url: "http://127.0.0.1:1933", api_key: "sk-local-0123456789" });
        writeJsonFile(join(home, ".openviking", "ov.conf"), { server: { url: "http://127.0.0.1:1933", root_api_key: "root-0123456789" } });
      },
      args: ["--harness", "cursor", "--lang", "en", "--url", "http://127.0.0.1:9", "--yes"],
    });
  });

  test("core: a new URL with an environment key and no URL is refused", async () => {
    const { runs } = await both({
      title: "url change refused (env key)",
      args: ["--harness", "cursor", "--lang", "en", "--url", "http://127.0.0.1:9", "--yes"],
      env: { OPENVIKING_API_KEY: "sk-env-0123456789" },
    });
    assert.equal(runs.sh.status, 1);
  });

  // The OpenViking CLI beyond the plain run (install.sh choose_cli_prefix,
  // install_cli :3870-3928, cli_uninstall_command). install.sh has no npm or
  // ov version floor; every failure is a "Not done" line, never a stop.
  describe("agent: cli", () => {
    const cliInstall = (lang = "en") => ["--harness", "cli", "--lang", lang, "--url", "http://127.0.0.1:9", "--api-key", "", "--yes"];
    const cli = (scenario, steps = [{ args: cliInstall() }, { args: cliInstall("zh") }]) => both({ snapshotAfter: "each", steps, ...scenario, title: `agent cli, ${scenario.title}` });

    test("agent: cli in Chinese sets the CLI display language to zh-CN", async () => {
      await cli({ title: "zh" }, [{ args: cliInstall("zh") }, { args: cliInstall("zh") }, { args: ["--harness", "cli", "--uninstall", "--yes", "--lang", "zh"] }]);
    });

    test("agent: cli with an unwritable npm prefix installs into ~/.local with --prefix", async () => {
      await cli({
        title: "unwritable prefix",
        fakes: { npm: FAKES.npm({ responses: [{ argv: ["prefix", "-g"], stdout: "/usr\n" }] }) },
      }, [{ args: cliInstall() }, { args: cliInstall() }, { args: ["--harness", "cli", "--uninstall", "--yes"] }]);
    });

    test("agent: cli when npm prefix -g fails uses ~/.local", async () => {
      await cli({ title: "prefix fails", fakes: { npm: FAKES.npm({ responses: [{ argv: ["prefix", "-g"], exit: 1, stderr: "npm error\n" }] }) } });
    });

    test("agent: cli over an ov already on PATH and a saved display language", async () => {
      await cli({
        title: "other ov",
        fakes: { ov: true },
        prepare: (home) => {
          mkdirSync(join(home, ".openviking"), { recursive: true });
          writeFileSync(join(home, ".openviking", "ovcli.settings.conf"), "language = \"en\"\n");
        },
      });
    });

    test("agent: cli with no npm on PATH", async () => {
      await cli({ title: "no npm", fakes: { npm: false } });
    });

    test("agent: cli when npm cannot install the package", async () => {
      await cli({ title: "npm install fails", fakes: { npm: FAKES.npm({ installFails: true }) } });
    });

    test("agent: cli when the installed ov --version fails", async () => {
      await cli({ title: "ov fails", fakes: { npm: FAKES.npm({ ov: { behavior: "fail", stderr: "ov: broken\n" } }) } });
    });
  });

  test("core: several agents installed, re-run, then uninstalled together", async () => {
    const harness = "cursor,trae,trae-cn,zcode,copilot,kimicode,codebuddy,qoder,antigravity";
    await both({
      title: "combined",
      fakes: { kimi: true, codebuddy: true, qodercli: true, agy: true },
      prepare: (home) => {
        // Foreign entries the installers must keep.
        writeJsonFile(join(home, ".cursor", "hooks.json"), {
          version: 1, hooks: { sessionStart: [{ command: "echo mine" }] },
        });
        writeJsonFile(join(home, ".cursor", "mcp.json"), { mcpServers: { other: { command: "other-server" } } });
      },
      snapshotAfter: "each",
      steps: [
        { args: install(harness) },
        { args: install(harness) },
        { args: ["--harness", harness, "--uninstall", "--yes"] },
      ],
    });
  });

  test("core: malformed host JSON is left alone", async () => {
    await both({
      title: "malformed json",
      prepare: (home) => {
        mkdirSync(join(home, ".cursor"), { recursive: true });
        writeFileSync(join(home, ".cursor", "hooks.json"), "{ not json\n");
      },
      args: install("cursor"),
    });
  });

  test("core: a home with a space, an apostrophe and CJK", async () => {
    await both({
      title: "unusual home",
      homeName: "Jane O'Doe 张三",
      fakes: { claude: true, codebuddy: true },
      args: install("claude,cursor,codebuddy"),
    });
  });

  // Language: --lang, then OPENVIKING_LANG, then LC_ALL, then LANG (install.sh:421-436).
  // Every message of a multi-agent install, re-run and uninstall is compared in Chinese.
  test("core: language from the locale, in Chinese through install, re-run and uninstall", async () => {
    const harness = "cursor,zcode,kimicode,codebuddy,claude,cli";
    const zh = { LANG: "zh_CN.UTF-8" };
    await both({
      title: "lang from LANG",
      fakes: { kimi: true, codebuddy: true, claude: true },
      snapshotAfter: "each",
      steps: [
        { args: ["--harness", harness, "--url", "http://127.0.0.1:9", "--api-key", "", "--yes"], env: zh },
        { args: ["--harness", harness, "--url", "http://127.0.0.1:9", "--api-key", "", "--yes"], env: zh },
        { args: ["--harness", harness, "--uninstall", "--yes"], env: zh },
      ],
    });
  });

  test("core: OPENVIKING_LANG wins over LC_ALL, LC_ALL over LANG, --lang over all", async () => {
    const args = ["--harness", "cursor", "--url", "http://127.0.0.1:9", "--api-key", "", "--yes"];
    const runs = [
      { env: { OPENVIKING_LANG: "zh", LC_ALL: "en_US.UTF-8", LANG: "en_US.UTF-8" }, zh: true },
      { env: { LC_ALL: "zh_TW.UTF-8", LANG: "en_US.UTF-8" }, zh: true },
      { env: { LC_ALL: "C", LANG: "zh_HK.UTF-8" }, zh: false },
      { env: { OPENVIKING_LANG: "zh" }, extra: ["--lang", "en"], zh: false },
    ];
    for (const { env, extra = [], zh } of runs) {
      const { runs: result } = await both({ title: `lang ${JSON.stringify(env)} ${extra.join(" ")}`, args: [...args, ...extra], env });
      assert.equal(/[一-鿿]/u.test(result.sh.stdout), zh, `install.sh with ${JSON.stringify(env)}`);
    }
  });

  // No --yes and no terminal: install.sh is not interactive, prints the plan and goes ahead (install.sh:319-338).
  test("core: plan and confirmation text for a multi-agent run without --yes or a terminal", async () => {
    await both({
      title: "no --yes, no tty",
      fakes: { claude: true, codex: true, codebuddy: true, qodercli: true },
      args: ["--harness", "claude,codex,cursor,trae,codebuddy,qoder,copilot,cli", "--lang", "en", "--url", "http://127.0.0.1:9", "--api-key", ""],
    });
  });

  // The API key reaches ovcli.conf and the server check, never a command line.
  test("core: the API key never appears in a CLI call or in the output", async () => {
    const key = "sk-secret-0123456789abcdef";
    await withMockOpenViking((req, res) => answerJson(res, { status: "ok", result: { status: "ok" } }), async (url, requests) => {
      const { runs } = await both({
        title: "key not in argv",
        fakes: { claude: true, codex: true },
        args: ["--harness", "claude,codex,cursor,cli", "--lang", "en", "--url", url, "--api-key", key, "--yes"],
      });
      for (const side of ["sh", "engine"]) {
        assert.ok(!runs[side].calls.some((line) => line.includes(key)), `${side}: a CLI call carries the key`);
        assert.ok(!`${runs[side].stdout}${runs[side].stderr}`.includes(key), `${side}: the output shows the key`);
      }
      const auth = requests.filter((r) => r.headers.authorization);
      assert.ok(auth.length >= 2 && auth.every((r) => r.headers.authorization === `Bearer ${key}`), "both sides send the key as a header");
    });
  });

  test("core: install everything, then --uninstall with no --harness", async () => {
    const harness = "claude,codex,cursor,trae,trae-cn,zcode,copilot,kimicode,codebuddy,qoder,antigravity,opencode,pi,dsh,cli";
    await both({
      title: "uninstall everything",
      fakes: { claude: true, codex: true, kimi: true, codebuddy: true, qodercli: true, agy: true, opencode: true, pi: true, dsh: true },
      snapshotAfter: "each",
      steps: [
        { args: install(harness) },
        { args: ["--uninstall", "--yes", "--lang", "en"] },
      ],
    });
  });

  // Release resolution (install.sh resolve_release :2092-2138) against a local
  // install site, and the checksum it brings (fetch_archive :1941-1984).
  describe("core: release resolver", () => {
    const resolverRun = async (title, answer, { status, extraEnv = {} } = {}) => {
      bundle ??= await stagedBundle();
      return withMockOpenViking((req, res) => {
        const body = answer(new URL(req.url, "http://x").pathname);
        if (body === null) {
          res.writeHead(404);
          res.end();
          return;
        }
        res.writeHead(200, { "content-type": "application/json" });
        res.end(typeof body === "string" ? body : JSON.stringify(body));
      }, async (site, requests) => {
        const result = await both({
          title,
          fakes: { claude: true },
          args: install("claude,cursor"),
          env: { OPENVIKING_SKIP_VERSION_CHECK: null, OPENVIKING_INSTALL_SITE: site, ...extraEnv },
        });
        if (status !== undefined) assert.equal(result.runs.sh.status, status, result.runs.sh.stderr);
        // Both sides ask for the same names with the same User-Agent.
        const asked = requests.filter((r) => r.path.startsWith("/install/v1/"));
        assert.ok(asked.length > 0, "the install site was asked");
        for (const p of new Set(asked.map((r) => r.path))) {
          const agents = new Set(asked.filter((r) => r.path === p).map((r) => r.headers["user-agent"]));
          assert.equal(agents.size, 1, `${p}: ${[...agents].join(" | ")}`);
          assert.equal(asked.filter((r) => r.path === p).length % 2, 0, `${p} asked by one side only`);
        }
        return result;
      });
    };
    const zipUrl = () => `${bundle.base}/releases/latest/memory-plugin-marketplace.zip`;
    const zipSha = () => createHash("sha256").update(readFileSync(bundle.zip)).digest("hex");

    test("core: release resolver, a trusted answer with its checksum installs that release", async () => {
      await resolverRun("resolver trusted", () => ({ schema: 1, version: "20261204-abc", bundle_url: zipUrl(), sha256: zipSha().toUpperCase() }), { status: 0 });
    });

    test("core: release resolver, a checksum that does not match stops the run", async () => {
      await resolverRun("resolver checksum", () => ({ schema: 1, version: "20261204-abc", bundle_url: zipUrl(), sha256: "0".repeat(64) }), { status: 1 });
    });

    test("core: release resolver, untrusted answers are ignored and the latest release installs", async () => {
      const answers = {
        "/install/v1/claude.json": { schema: 1, version: "1.0.0", bundle_url: "https://elsewhere.example/x.zip", sha256: "1".repeat(64) },
        "/install/v1/cursor.json": { schema: 2, version: "2.0.0", bundle_url: zipUrl(), sha256: "2".repeat(64) },
      };
      await resolverRun("resolver untrusted", (p) => answers[p] ?? null, { status: 0 });
      await resolverRun("resolver whitespace url", () => ({ schema: 1, version: "3.0.0", bundle_url: `${zipUrl()} x`, sha256: "3".repeat(64) }), { status: 0 });
      await resolverRun("resolver not json", () => "<html>", { status: 0 });
    });

    test("core: release resolver, a version without a checksum is shown and the latest bundle installs", async () => {
      await resolverRun("resolver version only", () => ({ schema: 1, version: "20261204-def", bundle_url: zipUrl() }), { status: 0 });
    });
  });

  // Exit 1 for each way install.sh's bundle step can fail.
  test("core: exit 1 when the bundle cannot be fetched, unpacked or placed", async () => {
    bundle ??= await stagedBundle();
    const junkDir = mkdtempSync(join(tmpdir(), "openviking-junk-zip-"));
    try {
      mkdirSync(join(junkDir, "stage", "junk"), { recursive: true });
      writeFileSync(join(junkDir, "stage", "junk", "README"), "not a marketplace\n");
      writeZip(join(junkDir, "junk.zip"), join(junkDir, "stage"), "junk");
      const cases = [
        { title: "no unzip", hideSystemBins: ["unzip"] },
        {
          title: "download fails",
          env: { OPENVIKING_MARKETPLACE_ARCHIVE_URL: `file://${junkDir}/missing.zip` },
          // The transport's own diagnostic: curl's for install.sh, Node's for the engine.
          outputIgnore: [/^curl: \(\d+\) /u, /^xx {2}ENOENT: /u],
        },
        { title: "bad layout", env: { OPENVIKING_MARKETPLACE_ARCHIVE_URL: `file://${junkDir}/junk.zip` } },
        {
          title: "foreign bundle dir",
          prepare: (home) => writeJsonFile(join(home, ".openviking", "memory-plugin-marketplace", "mine.json"), { mine: true }),
        },
      ];
      for (const scenario of cases) {
        const { runs } = await both({ ...scenario, title: `bundle ${scenario.title}`, args: install("cursor") });
        assert.equal(runs.sh.status, 1, `install.sh, ${scenario.title}\n${runs.sh.stderr}`);
      }
    } finally {
      rmSync(junkDir, { recursive: true, force: true });
    }
  });

  // The harness itself: install.sh against install.sh must show no diff, or
  // the normalisation lets something run-specific through and every engine
  // diff above is suspect.
  test("core: install.sh against itself shows no diff", async () => {
    await both({
      title: "install.sh twice",
      impls: { engine: "sh" },
      fakes: { claude: true, codebuddy: true, kimi: true, opencode: true },
      snapshotAfter: "each",
      steps: [
        { args: install("claude,cursor,codebuddy,kimicode,opencode,cli") },
        { args: ["--harness", "cursor,codebuddy,kimicode", "--uninstall", "--yes"] },
      ],
    });
  });
});

// The fakes themselves, on whatever OS runs this file: on the Windows runner
// this is what proves the `.cmd` shims (both shapes) start and log intact argv.
describe("parity test helpers", () => {
  // Reads a win32 path out of a POSIX temp dir, for the shape checks on Linux.
  const posixView = (file) => (process.platform === "win32" ? file : file.replace(/\\/gu, "/"));
  const winResolve = (name, dir) => resolveCliLaunch(name, {
    platform: "win32",
    pathValue: dir,
    pathExt: ".COM;.EXE;.BAT;.CMD",
    comSpec: "C:\\Windows\\System32\\cmd.exe",
    execPath: "C:\\Program Files\\nodejs\\node.exe",
    pathExists: (file) => existsSync(posixView(file)),
    readText: (file) => readFileSync(posixView(file), "utf8"),
  });

  test("win32 shims: the plain one runs through cmd.exe, the npm one as node <entry>, never .ps1", () => {
    const dir = mkdtempSync(join(tmpdir(), "ov-fake-shape-"));
    try {
      installFakeCli(dir, "codex", { os: "win32", execPath: "C:\\Program Files\\nodejs\\node.exe" });
      const cmd = readFileSync(join(dir, "codex.cmd"), "utf8");
      assert.equal(cmd, '@"C:\\Program Files\\nodejs\\node.exe" "%~dp0.fake\\codex.mjs" %*\r\n');
      assert.equal(winResolve("codex", dir).kind, "cmd");

      installFakeCli(dir, "claude", { os: "win32", shim: "npm" });
      assert.ok(existsSync(join(dir, "claude.ps1")) && existsSync(join(dir, "claude")));
      const launch = winResolve("claude", dir);
      assert.equal(launch.kind, "node-entry");
      assert.match(launch.argsPrefix[0], /node_modules\\@openviking-test\\claude\\cli\.mjs$/u);
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });

  const shims = process.platform === "win32" ? ["cmd", "npm"] : ["cmd"];
  for (const shim of shims) {
    test(`a fake runs on this OS (${process.platform}, shim ${shim}), logs its argv and keeps state`, () => {
      const dir = mkdtempSync(join(tmpdir(), "ov-fake-run-"));
      try {
        const bin = join(dir, "bin");
        installFakeCli(bin, "claude", { shim });
        const env = {
          ...process.env,
          PATH: [bin, dirname(process.execPath), process.env.PATH].join(delimiter),
          OPENVIKING_FAKE_CLI_LOG: join(dir, "calls.jsonl"),
          OPENVIKING_FAKE_CLI_STATE: join(dir, "state"),
        };
        const resolveOptions = { pathValue: env.PATH };
        const source = join(dir, "market place", "Jane O'Doe 张三");
        mkdirSync(source, { recursive: true });
        const added = runCliSync("claude", ["plugin", "marketplace", "add", source], { env }, { resolveOptions });
        assert.equal(added.status, 0, added.stderr);
        const listed = runCliSync("claude", ["plugin", "marketplace", "list", "--json"], { env }, { resolveOptions });
        assert.deepEqual(JSON.parse(listed.stdout), [{ name: "openviking", path: source }]);
        const quoted = runCliSync("claude", ["plugin", "install", "x y", "", "a&b|c"], { env }, { resolveOptions });
        assert.equal(quoted.status, 0, quoted.stderr);
        assert.deepEqual(readCliLog(env.OPENVIKING_FAKE_CLI_LOG).map((call) => call.argv), [
          ["plugin", "marketplace", "add", source],
          ["plugin", "marketplace", "list", "--json"],
          ["plugin", "install", "x y", "", "a&b|c"],
        ]);
      } finally {
        rmSync(dir, { recursive: true, force: true });
      }
    });
  }

  test("calls compare per CLI in order, with repeated queries collapsed", () => {
    const calls = [
      { cli: "codex", argv: ["--version"] },
      { cli: "claude", argv: ["plugin", "list"] },
      { cli: "claude", argv: ["plugin", "install", "x"] },
      { cli: "claude", argv: ["plugin", "list"] },
      { cli: "codex", argv: ["--version"] },
      { cli: "claude", argv: ["plugin", "install", "x"] },
    ];
    assert.deepEqual(normaliseCalls(calls), [
      "claude plugin list",
      "claude plugin install x",
      "claude plugin install x",
      "codex --version",
    ]);
  });
});
