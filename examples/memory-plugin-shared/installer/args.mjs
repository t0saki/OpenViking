/**
 * Command-line parsing, with install.sh's rules (install.sh:245-317).
 *
 * Arguments come from argv, then from OPENVIKING_INSTALL_ARGV: the Windows
 * launcher passes the user's arguments there as a JSON array, because
 * PowerShell 5.1 drops empty strings and strips embedded quotes from a native
 * command line (build-spec §2.2). Flags win over their environment
 * equivalents.
 */

import { FLAGS, UNSET, flagFor } from "./catalog.mjs";
import { InstallerExit } from "./errors.mjs";
import { INSTALLER_VERSION } from "./version.mjs";

// Env equivalents install.sh itself reads (install.sh:156-158). The others in
// catalog FLAGS exist for a plain `irm | iex` run on Windows, where no flag
// can be passed; install.sh gives OPENVIKING_URL and OPENVIKING_API_KEY a
// different meaning (a key the agents read, install.sh:761-762), so they
// stand in for flags on win32 only.
const POSIX_FLAG_ENV = new Set([
  "OPENVIKING_CLAUDE_BINS", "OPENVIKING_CLAUDE_BIN", "OPENVIKING_CODEX_BINS", "OPENVIKING_CODEX_BIN",
  "OPENVIKING_DSH_PROFILE",
]);

/** The defaults before any flag: what install.sh's variables start as (install.sh:153-186). */
export function defaultOptions() {
  return {
    harness: "",
    claudeBins: "",
    codexBins: "",
    dshProfile: "",
    dist: "",
    lang: "",
    source: "",
    url: "",
    apiKey: UNSET,
    account: UNSET,
    user: UNSET,
    statusline: "",
    uninstall: false,
    yes: false,
    help: false,
    installNode: false,
  };
}

/**
 * The argument list the engine was started with: argv after the script,
 * then the launcher's JSON list.
 *
 * @param {string[]} argv          process.argv.slice(2)
 * @param {string|undefined} json  OPENVIKING_INSTALL_ARGV
 */
export function collectArgv(argv, json) {
  if (json === undefined || json === "") return [...argv];
  let extra;
  try {
    extra = JSON.parse(json);
  } catch {
    throw new InstallerExit(2, "OPENVIKING_INSTALL_ARGV is not a JSON array of strings.");
  }
  if (!Array.isArray(extra) || extra.some((item) => typeof item !== "string")) {
    throw new InstallerExit(2, "OPENVIKING_INSTALL_ARGV is not a JSON array of strings.");
  }
  return [...argv, ...extra];
}

/**
 * Parse arguments the way install.sh's while/case loop does: left to right,
 * `--help` prints usage at once, an unknown argument stops with exit 2.
 *
 * @param {string[]} argv
 * @param {{getEnv: (name: string) => string|undefined, isWindows: boolean}} platform
 * @returns {{options: object, given: Set<string>}} `given`: option keys set by a flag
 */
export function parseArgs(argv, platform) {
  const options = defaultOptions();
  const given = new Set();
  for (let i = 0; i < argv.length; i += 1) {
    const token = argv[i];
    const flag = flagFor(token);
    if (!flag) {
      throw new InstallerExit(2, `Unknown argument: ${token}`, { usage: true });
    }
    if (flag.takes === "value") {
      // install.sh reads "${2:-}" (and "${2-}" for the key): a missing value is empty.
      options[flag.key] = i + 1 < argv.length ? argv[i + 1] : "";
      i += 1;
    } else {
      options[flag.key] = flag.value;
    }
    given.add(flag.key);
    if (flag.key === "help") return { options, given };
  }
  applyEnv(options, given, platform);
  return { options, given };
}

function applyEnv(options, given, platform) {
  for (const flag of FLAGS) {
    if (given.has(flag.key) || !flag.env || flag.key === "lang") continue;
    for (const name of flag.env) {
      if (!platform.isWindows && !POSIX_FLAG_ENV.has(name)) continue;
      const value = platform.getEnv(name);
      if (value === undefined || value === "") continue;
      if (flag.takes === "none") {
        // OPENVIKING_YES=1 / OPENVIKING_INSTALL_NODE=1; 0 means no.
        if (value !== "0") options[flag.key] = flag.value;
      } else {
        options[flag.key] = value;
      }
      break;
    }
  }
}

/** Split a comma-separated list: trimmed, empty items dropped (install.sh:468-477). */
export function splitCsv(value) {
  return String(value ?? "").split(",").map((item) => item.trim()).filter(Boolean);
}

/** Split a harness list: trimmed and lower-cased (install.sh:459-466). */
export function splitHarnesses(value) {
  return splitCsv(value).map((item) => item.toLowerCase());
}

/** Append items not already present, keeping order (install.sh:485-496). */
export function appendUnique(list, extra) {
  const out = [];
  for (const item of [...list, ...extra]) {
    if (item && !out.includes(item)) out.push(item);
  }
  return out;
}

/** The usage text: install.sh's (install.sh:245-293), with the Windows launcher's form on win32. */
export function usage({ isWindows = false } = {}) {
  const name = isWindows ? "install.ps1" : "install.sh";
  const lines = [
    `Usage: ${name} [options]`,
    "",
    "Options:",
    "  --harness LIST     Comma-separated harnesses: claude, codex, cursor, trae, trae-cn, trae-cli, zcode, kimicode, codebuddy, qoder, antigravity, copilot, opencode, pi, dsh, dsh-desktop, cli.",
    "                     Use trae-cli for TraeCode CLI 2.0 (installed through its Codex-compatible plugin format).",
    isWindows
      ? "                     dsh is the dsh CLI from npm; dsh-desktop is DeepSeek Harness Desktop."
      : "                     dsh is the dsh CLI from npm; dsh-desktop is DeepSeek Harness Desktop (macOS only).",
    "                     cli is the OpenViking CLI (ov), installed from npm. Without --harness: the detected ones and cli.",
    "  --claude-bin LIST  Comma-separated Claude-format CLI commands (default: claude).",
    "  --codex-bin LIST   Comma-separated Codex-format CLI commands (default: codex).",
    "  --dsh-profile NAME DeepSeek Harness profile to install into (default: web). desktop selects dsh-desktop instead.",
    "  --lang LANG        en | zh (default: asked first, with the system locale preselected;",
    "                     with --yes or no terminal, the system locale).",
    "  --source MODE      Advanced: archive (the OpenViking release) | dev (this checkout's plugins).",
    "                     Default: dev when run from a repository checkout, archive otherwise.",
    "  --dist CHANNEL     Ignored; kept so older commands keep working.",
    "  --url URL          OpenViking server base URL.",
    "  --api-key KEY      OpenViking API key. Pass '' for unauthenticated local mode.",
    "  --account ID       Optional OpenViking account.",
    "  --user ID          Optional OpenViking user.",
    "  --statusline       Register the Claude Code statusline without asking.",
    "  --no-statusline    Skip the statusline prompt.",
    "  --uninstall        Remove the Cursor, TRAE, TRAE CN, ZCode, Kimi Code, CodeBuddy Code, Qoder CLI, Antigravity and GitHub Copilot integrations,",
    "                     plus any legacy TraeCode CLI hook config. Claude Code, Codex, OpenCode,",
    "                     pi, dsh and dsh-desktop are removed with the commands the install prints at the end.",
    "  --yes, -y          Ask nothing: use defaults and install without asking for confirmation.",
  ];
  if (isWindows) {
    lines.push("  --install-node     Install Node.js without asking when it is missing or too old.");
  }
  lines.push(
    "",
    "Environment:",
    "  OPENVIKING_HOME                       Installer home (default: ~/.openviking).",
    "  OPENVIKING_CLI_CONFIG_FILE            Connection file to write (default: ovcli.conf in OPENVIKING_HOME).",
    "  OPENVIKING_LANG                       Same as --lang.",
    "  OPENVIKING_CLAUDE_BINS                Same as --claude-bin.",
    "  OPENVIKING_CODEX_BINS                 Same as --codex-bin.",
    "  OPENVIKING_DSH_PROFILE                Same as --dsh-profile.",
  );
  if (isWindows) {
    lines.push(
      "  OPENVIKING_HARNESS                    Same as --harness.",
      "  OPENVIKING_URL                        Same as --url.",
      "  OPENVIKING_API_KEY                    Same as --api-key.",
      "  OPENVIKING_YES                        1: same as --yes.",
      "  OPENVIKING_INSTALL_NODE               1: same as --install-node.",
      "  OPENVIKING_DSH_DESKTOP_CLI            The dsh command inside DeepSeek Harness Desktop to use for dsh-desktop.",
    );
  } else {
    lines.push(
      "  OPENVIKING_DSH_DESKTOP_CLI            The dsh command inside DeepSeek Harness.app to use for dsh-desktop",
      "                                        (default: found under /Applications, ~/Applications or on PATH).",
    );
  }
  lines.push(
    "  DSH_HOME                              DeepSeek Harness home holding Desktop's profile (default: ~/.dsh).",
    "  COPILOT_HOME                          GitHub Copilot home for copilot (default: ~/.copilot).",
    "  OPENVIKING_DOWNLOAD_BASE              Download locations, separated by spaces; the first to answer is used",
    "                                        (default: https://docs.openviking.net/dl https://docs.openviking.ai/dl).",
    "                                        OPENVIKING_TOS_BASE is read as well.",
    "  OPENVIKING_MARKETPLACE_ARCHIVE_URL    Plugin bundle to install instead of the release's; not checksum-verified.",
    "  OPENVIKING_CLAUDE_MARKETPLACE_URL     Claude Code URL marketplace to register.",
    "  OPENVIKING_CODEX_TOS_GIT_URL          Codex git marketplace to register.",
    "  OPENVIKING_INSTALL_SITE               Site the version check asks which release to install (default: https://openviking.ai).",
    "  OPENVIKING_SKIP_VERSION_CHECK         Any value but 0 skips the version check; the latest release is installed.",
    "  OPENVIKING_INSTALLER_REEXEC           0 runs this copy even when it is not a release build.",
  );
  // install.sh stamps its version into the script and prints none; install.ps1
  // users have no script to read, so the Windows help names the engine's.
  if (isWindows) lines.push("", `Installer version: ${INSTALLER_VERSION}`);
  return `${lines.join("\n")}\n`;
}
