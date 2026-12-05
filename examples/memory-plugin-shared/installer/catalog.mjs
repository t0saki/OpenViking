/**
 * Everything the installer knows about the agents it installs into, as data.
 *
 * Values mirror examples/memory-plugin-shared/install.sh (cited by line at
 * 104af1ba9); the win32 values come from the host reports named beside them.
 * A catalog-check test compares the flags, harness ids and env vars here with
 * install.sh, so a change to one without the other fails.
 *
 * Path templates are expanded by platform.resolvePath(): `{home}`, `{ovHome}`,
 * `{appData}`, `{localAppData}` (the last two exist on win32 only), `$NAME`
 * for an env var, a list for "first that resolves", and an object keyed by
 * OS (`win32`, `darwin`, `linux`, `all`) for per-OS values.
 */

export const PLUGIN_NAME = "openviking-memory";
export const DEFAULT_MARKETPLACE_NAME = "openviking"; // install.sh:133
export const LEGACY_MARKETPLACE_NAME = "openviking-plugins-local"; // install.sh:144
export const DSH_PACKAGE = "@openviking/dsh-memory-plugin"; // install.sh:135
export const CLI_PACKAGE = "@openviking/cli"; // install.sh:136
export const ARCHIVE_MARKER = ".openviking-archive-source"; // install.sh:126
export const UNSET = "__OPENVIKING_UNSET__"; // install.sh:180
export const DEFAULT_DOWNLOAD_BASES = ["https://docs.openviking.net/dl", "https://docs.openviking.ai/dl"]; // install.sh:117
export const DEFAULT_INSTALL_SITE = "https://openviking.ai"; // install.sh:121
// Where the release process publishes the Windows launcher (build-plugin-downloads.sh).
export const WINDOWS_LAUNCHER_URL = "https://docs.openviking.ai/dl/memory-plugin-shared/install.ps1";
export const DEFAULT_SERVER_URL = "http://127.0.0.1:1933";
export const SERVICE_URLS = Object.freeze({ // install.sh:177-178
  volcengine: "https://api.vikingdb.cn-beijing.volces.com/openviking",
  byteplus: "https://api.vikingdb.ap-southeast-1.bytepluses.com/openviking",
});
// The skills a host without a plugin format reads from its skills directory (install.sh:2867).
export const HOST_SKILLS = Object.freeze([
  "openviking-memory", "openviking-skills", "ov-experience-memory", "openviking-rule-search", "ov-memory-doctor",
]);
export const BUNDLE_DIR = "memory-plugin-marketplace"; // install.sh:150

export const VERSION_FLOORS = Object.freeze({
  // install.sh:4317. Windows asks for 22: 20 is end of life, and the launcher installs a current LTS.
  node: { posix: "18.0.0", win32: "22.0.0" },
  // pi's own floor (install.sh:3567).
  piNode: "22.19.0",
  // First Claude Code release with the `archive` plugin source (install.sh:125).
  claudeArchiveSource: "2.1.224",
  // The Qoder CLI release the hook `args` form was verified on (agent-hook-plugin/hosts/qoder/DESIGN.md:5).
  // https://docs.qoder.com/cli/hooks documents the form; its changelog gives no first version.
  qoderHookArgs: "1.1.88",
});

/**
 * Command-line flags (install.sh:245-317), plus the Windows launcher's own.
 * `takes`: "value" (next argv entry) or "none". `key`: the options field.
 * `env`: env vars read when the flag is absent, first set wins.
 */
export const FLAGS = Object.freeze([
  { names: ["--harness"], takes: "value", key: "harness", env: ["OPENVIKING_HARNESS"] },
  { names: ["--claude-bin", "--claude-bins"], takes: "value", key: "claudeBins", env: ["OPENVIKING_CLAUDE_BINS", "OPENVIKING_CLAUDE_BIN"] },
  { names: ["--codex-bin", "--codex-bins"], takes: "value", key: "codexBins", env: ["OPENVIKING_CODEX_BINS", "OPENVIKING_CODEX_BIN"] },
  { names: ["--dsh-profile"], takes: "value", key: "dshProfile", env: ["OPENVIKING_DSH_PROFILE"] },
  { names: ["--dist"], takes: "value", key: "dist" },
  { names: ["--lang"], takes: "value", key: "lang", env: ["OPENVIKING_LANG"] },
  { names: ["--source"], takes: "value", key: "source" },
  { names: ["--url"], takes: "value", key: "url", env: ["OPENVIKING_URL"] },
  // An empty value is meaningful ("no key"); absence is UNSET.
  { names: ["--api-key"], takes: "value", key: "apiKey", env: ["OPENVIKING_API_KEY"], unset: UNSET },
  { names: ["--account"], takes: "value", key: "account", unset: UNSET },
  { names: ["--user"], takes: "value", key: "user", unset: UNSET },
  { names: ["--statusline"], takes: "none", key: "statusline", value: "yes" },
  { names: ["--no-statusline"], takes: "none", key: "statusline", value: "no" },
  { names: ["--uninstall"], takes: "none", key: "uninstall", value: true },
  { names: ["--yes", "-y"], takes: "none", key: "yes", value: true, env: ["OPENVIKING_YES"] },
  { names: ["--help", "-h"], takes: "none", key: "help", value: true },
  // Windows launcher only (install.ps1): install Node without asking.
  { names: ["--install-node"], takes: "none", key: "installNode", value: true, env: ["OPENVIKING_INSTALL_NODE"], launcherOnly: true },
]);

/**
 * Env vars the installer reads, beyond the flag equivalents above
 * (install.sh's usage, "Environment:"). `posix`: install.sh reads it too; `win32`: launcher/engine only.
 */
export const ENV_VARS = Object.freeze({
  OPENVIKING_HOME: { posix: true },
  OPENVIKING_CLI_CONFIG_FILE: { posix: true },
  OPENVIKING_DSH_DESKTOP_CLI: { posix: true },
  DSH_HOME: { posix: true },
  COPILOT_HOME: { posix: true },
  OPENVIKING_DOWNLOAD_BASE: { posix: true },
  OPENVIKING_TOS_BASE: { posix: true },
  OPENVIKING_MARKETPLACE_ARCHIVE_URL: { posix: true },
  OPENVIKING_CLAUDE_MARKETPLACE_URL: { posix: true },
  OPENVIKING_CODEX_TOS_GIT_URL: { posix: true },
  OPENVIKING_INSTALL_SITE: { posix: true },
  OPENVIKING_SKIP_VERSION_CHECK: { posix: true },
  OPENVIKING_INSTALLER_REEXEC: { posix: true },
  OPENVIKING_MARKETPLACE_NAME: { posix: true },
  CODEX_HOME: { posix: true },
  CODEX_CONFIG_FILE: { posix: true },
  CLAUDE_CONFIG_DIR: { posix: true },
  TRAE_HOME: { posix: true },
  TRAECLI_HOME: { posix: true },
  KIMI_CODE_HOME: { posix: true },
  QODER_CONFIG_DIR: { posix: true },
  QODERCN_CONFIG_DIR: { posix: true },
  // Windows launcher → engine: the argument list, how this run installed
  // Node.js (summary.mjs), the language the launcher spoke (i18n.mjs), and
  // the PATH a restarted agent gets (install.mjs checkPathNode).
  OPENVIKING_INSTALL_ARGV: { win32: true },
  OPENVIKING_NODE_SOURCE: { win32: true },
  OPENVIKING_LANG_DETECTED: { win32: true },
  OPENVIKING_AGENT_PATH: { win32: true },
});

/**
 * One entry per harness id install.sh accepts, in install order
 * (install.sh:4348-4380). Fields:
 *  - id, label: harness id and display name (install.sh:922-943; same in en and zh)
 *  - module: file under installer/hosts/ (without .mjs) that implements it
 *  - os: OSes it is offered on
 *  - menuOrder: row position in the harness picker (install.sh:1292-1348)
 *  - perBin: installed once per Claude-/Codex-format command
 *  - uninstall: "installer" when --uninstall removes it, else "printed"
 *  - bundle: needs the plugin bundle ("fallback": only when its remote source fails)
 *  - sharedRuntime: refreshes <ovHome>/agent-integrations/memory-plugin-shared
 *  - integrationDir: directory under <ovHome>/agent-integrations, or null
 *  - resolver: name asked at <site>/install/v1/<name>.json (install.sh:2092-2138)
 *  - detect: { commands, dirs, excludeSuffixes } — any hit means detected.
 *    `commands` are looked up on PATH (perBin harnesses use the selected bins
 *    instead); `dirs` is a per-OS list of path specs, each resolved with
 *    platform.resolvePath (a nested list = alternatives, first that resolves).
 *  - cli: { names, known } — how to run its CLI; `known` = install locations
 *    searched after PATH (templates, one `*` segment allowed)
 *  - paths: named config locations
 */
export const HARNESSES = Object.freeze([
  {
    id: "claude", label: "Claude Code", module: "claude", os: ["darwin", "linux", "win32"], menuOrder: 0,
    perBin: true, uninstall: "printed", bundle: "fallback", sharedRuntime: false, integrationDir: null, resolver: "claude",
    detect: { commands: ["claude"] },
    // The native installer's claude.exe (https://code.claude.com/docs/en/setup).
    cli: { names: ["claude"], known: { win32: ["{home}/.local/bin/claude.exe"] } },
    paths: {
      configDir: ["$CLAUDE_CONFIG_DIR", "{home}/.claude"],
      settings: ["$CLAUDE_CONFIG_DIR/settings.json", "{home}/.claude/settings.json"],
      knownMarketplaces: ["$CLAUDE_CONFIG_DIR/plugins/known_marketplaces.json", "{home}/.claude/plugins/known_marketplaces.json"],
      installedPlugins: ["$CLAUDE_CONFIG_DIR/plugins/installed_plugins.json", "{home}/.claude/plugins/installed_plugins.json"],
    },
  },
  {
    id: "codex", label: "Codex", module: "codex", os: ["darwin", "linux", "win32"], menuOrder: 1,
    perBin: true, uninstall: "printed", bundle: "fallback", sharedRuntime: false, integrationDir: null, resolver: "codex",
    detect: { commands: ["codex"] },
    // The Codex app bundles its own codex.exe per build.
    cli: { names: ["codex"], known: { win32: ["{localAppData}/OpenAI/Codex/bin/*/codex.exe"] } },
    paths: {
      home: ["$CODEX_HOME", "{home}/.codex"],
      config: ["$CODEX_CONFIG_FILE", "$CODEX_HOME/config.toml", "{home}/.codex/config.toml"],
      // Legacy TraeCode CLI hooks a Codex-format install migrates away from (install.sh:2577).
      traeHome: ["$TRAE_HOME", "{home}/.trae"],
      traeCliHome: ["$TRAECLI_HOME", "$TRAE_HOME/cli", "{home}/.trae/cli"],
    },
  },
  {
    id: "cursor", label: "Cursor", module: "cursor", os: ["darwin", "linux", "win32"], menuOrder: 6,
    perBin: false, uninstall: "installer", bundle: true, sharedRuntime: true, integrationDir: "cursor", resolver: "cursor",
    detect: {
      commands: ["cursor", "cursor-agent"],
      dirs: { darwin: ["/Applications/Cursor.app", "{home}/.cursor"], linux: ["{home}/.cursor"],
        // win32: the per-user install directory.
        win32: ["{localAppData}/Programs/cursor", "{home}/.cursor"] },
    },
    cli: { names: ["cursor-agent", "cursor"], known: {} },
    paths: {
      hooks: "{home}/.cursor/hooks.json",
      mcp: "{home}/.cursor/mcp.json",
      rules: "{home}/.cursor/rules",
      skills: "{home}/.cursor/skills",
      installedClaudePlugins: "{home}/.claude/plugins/installed_plugins.json",
    },
  },
  {
    id: "trae", label: "TRAE", module: "trae", os: ["darwin", "linux", "win32"], menuOrder: 7,
    perBin: false, uninstall: "installer", bundle: true, sharedRuntime: true, integrationDir: "trae", resolver: "trae",
    detect: {
      dirs: { darwin: ["/Applications/Trae.app", "/Applications/TRAE.app", "{home}/.trae"], linux: ["{home}/.trae"],
        // win32: the per-user install directories and the app data directory.
        win32: ["{localAppData}/Programs/Trae", "{localAppData}/Programs/TRAE", "{appData}/Trae", "{home}/.trae"] },
    },
    cli: { names: [], known: {} },
    paths: {
      hooks: "{home}/.trae/hooks.json",
      // install.sh:3075-3088; win32 uses the VS Code-style user directory under %APPDATA%.
      mcp: { darwin: "{home}/Library/Application Support/Trae/User/mcp.json", linux: "{home}/.trae/mcp.json", win32: "{appData}/Trae/User/mcp.json" },
      skills: "{home}/.trae/skills",
    },
  },
  {
    id: "trae-cn", label: "TRAE CN", module: "trae", os: ["darwin", "linux", "win32"], menuOrder: 8,
    perBin: false, uninstall: "installer", bundle: true, sharedRuntime: true, integrationDir: "trae-cn", resolver: "trae-cn",
    detect: {
      dirs: { darwin: ["/Applications/Trae CN.app", "/Applications/TRAE SOLO CN.app", "{home}/.trae-cn"], linux: ["{home}/.trae-cn"],
        win32: ["{localAppData}/Programs/Trae CN", "{appData}/Trae CN", "{home}/.trae-cn"] },
    },
    cli: { names: [], known: {} },
    paths: {
      hooks: "{home}/.trae-cn/hooks.json",
      mcp: { darwin: "{home}/Library/Application Support/Trae CN/User/mcp.json", linux: "{home}/.trae-cn/mcp.json", win32: "{appData}/Trae CN/User/mcp.json" },
      skills: "{home}/.trae-cn/skills",
    },
  },
  {
    id: "zcode", label: "ZCode", module: "zcode", os: ["darwin", "linux", "win32"], menuOrder: 9,
    perBin: false, uninstall: "installer", bundle: true, sharedRuntime: true, integrationDir: "zcode", resolver: "zcode",
    detect: { commands: ["zcode"], dirs: { all: ["{home}/.zcode"] } },
    cli: { names: ["zcode"], known: {} },
    paths: {
      hooks: "{home}/.zcode/hooks.json",
      mcp: "{home}/.zcode/mcp.json",
      config: "{home}/.zcode/cli/config.json",
      skills: "{home}/.zcode/skills",
    },
  },
  {
    id: "copilot", label: "GitHub Copilot", module: "copilot", os: ["darwin", "linux", "win32"], menuOrder: 14,
    perBin: false, uninstall: "installer", bundle: true, sharedRuntime: true, integrationDir: "copilot", resolver: "copilot",
    // Not `copilot` on PATH: the AWS Copilot CLI has the same name (install.sh:642).
    detect: { dirs: { all: [["$COPILOT_HOME", "{home}/.copilot"]] } },
    cli: { names: [], known: {} },
    paths: {
      home: ["$COPILOT_HOME", "{home}/.copilot"],
      hooks: ["$COPILOT_HOME/hooks/openviking-copilot.json", "{home}/.copilot/hooks/openviking-copilot.json"],
      mcp: ["$COPILOT_HOME/mcp-config.json", "{home}/.copilot/mcp-config.json"],
      skills: ["$COPILOT_HOME/skills", "{home}/.copilot/skills"],
    },
  },
  {
    id: "kimicode", label: "Kimi Code", module: "kimicode", os: ["darwin", "linux", "win32"], menuOrder: 10,
    perBin: false, uninstall: "installer", bundle: true, sharedRuntime: false, integrationDir: "kimicode", resolver: "kimicode",
    // Detection looks at ~/.kimi-code, not KIMI_CODE_HOME (install.sh:636).
    detect: { commands: ["kimi"], dirs: { all: ["{home}/.kimi-code"] } },
    cli: { names: ["kimi"], known: {} },
    paths: {
      home: ["$KIMI_CODE_HOME", "{home}/.kimi-code"],
      plugins: ["$KIMI_CODE_HOME/plugins", "{home}/.kimi-code/plugins"],
    },
  },
  {
    id: "codebuddy", label: "CodeBuddy Code", module: "codebuddy", os: ["darwin", "linux", "win32"], menuOrder: 11,
    perBin: false, uninstall: "installer", bundle: true, sharedRuntime: false, integrationDir: "codebuddy", resolver: "codebuddy",
    detect: { commands: ["codebuddy"], dirs: { all: ["{home}/.codebuddy"] } },
    // `codebuddy plugin marketplace add|install` (install.sh:4355).
    cli: { names: ["codebuddy"], known: {}, subcommand: "plugin" },
    paths: { home: "{home}/.codebuddy", plugins: "{home}/.codebuddy/plugins" },
  },
  {
    id: "qoder", label: "Qoder CLI", module: "qoder", os: ["darwin", "linux", "win32"], menuOrder: 12,
    perBin: false, uninstall: "installer", bundle: true, sharedRuntime: false, integrationDir: "qoder", resolver: "qoder",
    // Not ~/.qoder: the Qoder IDE creates it too (install.sh:639).
    detect: { commands: ["qodercli", "qoderclicn"] },
    // Every build on PATH gets the plugin (install.sh:582-587); the native exe is where
    // https://qoder.com/install.ps1 puts it.
    cli: { names: ["qodercli", "qoderclicn"], known: { win32: ["{home}/.qoder/bin/qodercli/qodercli.exe"] }, subcommand: "plugins" },
    paths: {
      // Per CLI (install.sh:589-595).
      homes: { qodercli: ["$QODER_CONFIG_DIR", "{home}/.qoder"], qoderclicn: ["$QODERCN_CONFIG_DIR", "{home}/.qoder-cn"] },
    },
  },
  {
    id: "antigravity", label: "Antigravity", module: "antigravity", os: ["darwin", "linux", "win32"], menuOrder: 13,
    perBin: false, uninstall: "installer", bundle: true, sharedRuntime: true, integrationDir: "antigravity", resolver: "antigravity",
    detect: { commands: ["agy"], dirs: { all: ["{home}/.gemini/config"] } },
    // agy's own installer location (https://antigravity.google/cli/install.ps1).
    cli: { names: ["agy"], known: { win32: ["{localAppData}/agy/bin/agy.exe"] } },
    paths: {
      config: "{home}/.gemini/config",
      plugin: "{home}/.gemini/config/plugins/openviking-memory",
      userMcp: "{home}/.gemini/config/mcp_config.json",
    },
  },
  {
    id: "opencode", label: "OpenCode", module: "opencode", os: ["darwin", "linux", "win32"], menuOrder: 2,
    perBin: false, uninstall: "printed", bundle: true, sharedRuntime: false, integrationDir: null, resolver: "opencode",
    detect: { commands: ["opencode"] },
    cli: { names: ["opencode"], known: {} },
    // install.sh:3506 and the doctor use ~/.config/opencode on every OS.
    paths: {
      configDir: "{home}/.config/opencode",
      plugin: "{home}/.config/opencode/plugins/openviking",
      wrapper: "{home}/.config/opencode/plugins/openviking.js",
      configJson: "{home}/.config/opencode/opencode.json",
      configJsonc: "{home}/.config/opencode/opencode.jsonc",
    },
  },
  {
    id: "pi", label: "pi", module: "pi", os: ["darwin", "linux", "win32"], menuOrder: 3,
    perBin: false, uninstall: "printed", bundle: true, sharedRuntime: false, integrationDir: null, resolver: "pi",
    detect: { commands: ["pi"] },
    cli: { names: ["pi"], known: {} },
    paths: { extension: "{home}/.pi/agent/extensions/openviking" },
  },
  {
    id: "dsh", label: "DeepSeek Harness", module: "dsh", os: ["darwin", "linux", "win32"], menuOrder: 4,
    perBin: false, uninstall: "printed", bundle: false, sharedRuntime: false, integrationDir: null, resolver: "dsh",
    // A dsh that is Desktop's own launcher is not the npm CLI (install.sh:546-560).
    detect: { commands: ["dsh"], excludeSuffixes: {
      darwin: [".app/Contents/Resources/runtime/cli/bin/dsh"],
      linux: [".app/Contents/Resources/runtime/cli/bin/dsh"],
      win32: ["\\resources\\runtime\\cli\\bin\\dsh.cmd"],
    } },
    cli: { names: ["dsh"], known: {} },
    paths: { home: ["$DSH_HOME", "{home}/.dsh"] },
    profiles: { default: "web", desktopAlias: "desktop" },
  },
  {
    // install.sh offers Desktop on macOS only (install.sh:815); the engine adds win32.
    id: "dsh-desktop", label: "DeepSeek Harness Desktop", module: "dsh", os: ["darwin", "win32"], menuOrder: 5,
    perBin: false, uninstall: "printed", bundle: false, sharedRuntime: false, integrationDir: null, resolver: "dsh",
    // Detected by its launcher (cli.known / cli.env) or an initialized Desktop profile (install.sh:633).
    detect: { dirs: { all: [["$DSH_HOME/profiles/desktop", "{home}/.dsh/profiles/desktop"]] } },
    cli: {
      names: [],
      env: "OPENVIKING_DSH_DESKTOP_CLI",
      known: {
        darwin: [
          "/Applications/DeepSeek Harness.app/Contents/Resources/runtime/cli/bin/dsh",
          "{home}/Applications/DeepSeek Harness.app/Contents/Resources/runtime/cli/bin/dsh",
        ],
        win32: ["{localAppData}/Programs/DeepSeek Harness/resources/runtime/cli/bin/dsh.cmd"],
      },
    },
    paths: { home: ["$DSH_HOME", "{home}/.dsh"], profile: ["$DSH_HOME/profiles/desktop", "{home}/.dsh/profiles/desktop"] },
    quitWaitSeconds: 20, // install.sh:173
  },
  {
    id: "cli", label: "CLI (ov)", module: "cli", os: ["darwin", "linux", "win32"], menuOrder: 15,
    perBin: false, uninstall: "printed", bundle: false, sharedRuntime: false, integrationDir: null, resolver: null,
    detect: {},
    cli: { names: ["npm"], known: {} },
    // @openviking/cli publishes no win32-arm64 build.
    archs: { win32: ["x64"] },
    paths: {
      // Hard-coded to HOME, not OPENVIKING_HOME (install.sh:140).
      settings: "{home}/.openviking/ovcli.settings.conf",
      // npm's own default prefix on Windows, which the Node.js MSI puts on the user PATH;
      // ~\.local is never on PATH there.
      fallbackPrefix: { win32: "{appData}/npm", all: "{home}/.local" },
    },
  },
]);

/**
 * Names accepted by --harness that map onto another harness.
 * trae-cli: TraeCode CLI 2.0 installs through the Codex plugin format with
 * the first of its command names found (install.sh:658-700).
 */
export const ALIASES = Object.freeze({
  "trae-cli": { harness: "codex", bins: ["trae-cli", "traecli", "traex"], defaultBin: "trae-cli", resolver: "trae-cli", label: "TraeCode CLI 2.0" },
});

/** Harness ids --uninstall removes, including the legacy TraeCode hooks (install.sh:38). */
export const UNINSTALL_IDS = Object.freeze([
  "cursor", "trae", "trae-cn", "trae-cli", "zcode", "kimicode", "codebuddy", "qoder", "antigravity", "copilot",
]);

/** Every id --harness accepts, in install.sh's usage order (install.sh:249). */
export const ACCEPTED_HARNESS_IDS = Object.freeze([
  "claude", "codex", "cursor", "trae", "trae-cn", "trae-cli", "zcode", "kimicode", "codebuddy", "qoder",
  "antigravity", "copilot", "opencode", "pi", "dsh", "dsh-desktop", "cli",
]);

/** Install order: HARNESSES is listed in it. */
export const INSTALL_ORDER = Object.freeze(HARNESSES.map((h) => h.id));

/** Picker row order (install.sh:1292-1348). */
export const MENU_ORDER = Object.freeze([...HARNESSES].sort((a, b) => a.menuOrder - b.menuOrder).map((h) => h.id));

const BY_ID = new Map(HARNESSES.map((h) => [h.id, h]));

/** The catalog entry for a harness id, or null. Aliases are not resolved here. */
export function harness(id) {
  return BY_ID.get(id) || null;
}

/** The flag spec for an argv token, or null. */
export function flagFor(token) {
  return FLAGS.find((flag) => flag.names.includes(token)) || null;
}
