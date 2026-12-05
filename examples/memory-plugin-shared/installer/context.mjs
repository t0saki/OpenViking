/**
 * The object every installer step receives: file helpers, CLI runner,
 * messages, and the plan / not-done / next-step records.
 *
 * Plan mode is how "nothing is written before confirm" holds: until
 * `ctx.confirm()` is called, every helper that would change the machine
 * throws WriteBeforeConfirmError, and a CLI may run only when the caller
 * marks the call `readOnly` (a `--version` or `marketplace list`). Host
 * modules never check the mode themselves.
 *
 * File helpers write atomically (unique temp name, rename, short win32
 * retry), as UTF-8 without a BOM, and never overwrite a JSON file they could
 * not parse.
 */

import { spawn } from "node:child_process";
import fs from "node:fs";

import { launchArgv, resolveCliLaunch } from "../../agent-hook-plugin/lib/cli-launch.mjs";
import { readJson as readJsonStrict } from "../lib/install/host-json-config.mjs";
import { stripJsonc } from "../lib/install/jsonc-edit.mjs";
import { copyTree, retryTransient, writeFileAtomic } from "./platform.mjs";

/** The UI a context gets when none is given: nobody is asked, defaults win. */
function nonInteractiveUi(t) {
  return Object.freeze({
    interactive: false,
    raw: false,
    t,
    printAsk: () => {},
    ask: async () => "",
    readLine: async () => "",
    menu: async (title, def) => def,
    checklist: async () => {},
    restore: () => {},
    color: () => "",
  });
}

export class WriteBeforeConfirmError extends Error {
  constructor(action, target) {
    super(`Refusing to ${action} ${target} before the plan is confirmed`);
    this.name = "WriteBeforeConfirmError";
    this.code = "OV_WRITE_BEFORE_CONFIRM";
  }
}

/** A Windows directory another process holds open (an agent that is running). */
export class BusyDirectoryError extends Error {
  constructor(dir, cause) {
    super(`${dir} is in use: ${cause?.message || cause}`);
    this.name = "BusyDirectoryError";
    this.code = "OV_BUSY_DIRECTORY";
    this.dir = dir;
    this.cause = cause;
  }
}

export function busyOr(platform, error, dir) {
  return platform.isTransientFsError(error) ? new BusyDirectoryError(dir, error) : error;
}

const COLORS = { info: "\u001b[0;32m", warn: "\u001b[1;33m", error: "\u001b[0;31m", ask: "\u001b[0;36m", bold: "\u001b[1m", reset: "\u001b[0m" };
// The prefixes install.sh prints (install.sh:194-200).
const PREFIX = { info: "==>", warn: "!! ", error: "xx ", ask: "?? " };

function pad2(n) { return String(n).padStart(2, "0"); }

/** `YYYYmmdd-HHMMSS` in local time, as `date +%Y%m%d-%H%M%S` prints it. */
export function localStamp(date) {
  return `${date.getFullYear()}${pad2(date.getMonth() + 1)}${pad2(date.getDate())}-${pad2(date.getHours())}${pad2(date.getMinutes())}${pad2(date.getSeconds())}`;
}

/**
 * @typedef {object} PlanEntry
 * @property {string|null} harness  catalog id, or null for a shared step
 * @property {string} label         localized heading of the entry ("Cursor", "Shared hook runtime")
 * @property {string[]} [paths]     files/dirs it will change (absolute; printed shortened)
 * @property {string[]} [commands]  CLI commands it will run, as display strings
 * @property {string} [note]        one localized line
 *
 * @typedef {object} NextStep
 * @property {string} harness       catalog id (or public alias id such as "trae-cli")
 * @property {string} title         display name, e.g. "Claude Code" or "codex-internal (Codex-format)"
 * @property {string|null} next     what the user does now (restart, /reload-plugins, ...)
 * @property {string|null} updates  how updates arrive
 * @property {string|null} verify   how to check it works
 * @property {string|null} uninstall how to remove it
 *
 * @typedef {object} CliResult
 * @property {number|null} status
 * @property {string} stdout
 * @property {string} stderr
 * @property {Error|null} error     spawn error (ENOENT when the CLI is missing)
 * @property {string[]} argv        [name, ...args] as the step asked
 * @property {object} launch        resolveCliLaunch() result
 */

/**
 * Create a step context.
 *
 * @param {object} options
 * @param {ReturnType<import("./platform.mjs").createPlatform>} options.platform
 * @param {"en"|"zh"} [options.lang]
 * @param {object} [options.options]   parsed flags (args.mjs), read-only
 * @param {object} [options.bundle]    { mode: "archive"|"dev", root: string|null, plannedRoot: string, ensure: () => Promise<string> }
 * @param {object} [options.state]     run-wide values steps share (connection, release, download base, ...)
 * @param {{stdout: {write: Function}, stderr: {write: Function}, color?: boolean}} [options.io]
 * @param {() => Date} [options.now]
 * @param {typeof fs} [options.fsImpl]
 * @param {Function} [options.spawnImpl]  child_process.spawn stand-in
 * @param {(name: string) => string[]} [options.knownLocations]  extra CLI paths per name (catalog cli.known, expanded)
 * @param {ReturnType<import("./tui.mjs").createUi>} [options.ui]  questions; default: a non-interactive UI (every menu answers its default)
 */
export function createContext({
  platform,
  lang = "en",
  options = {},
  bundle = null,
  state = {},
  io = { stdout: process.stdout, stderr: process.stderr, color: Boolean(process.stdout.isTTY) },
  now = () => new Date(),
  fsImpl = fs,
  spawnImpl = spawn,
  knownLocations = () => [],
  ui = null,
} = {}) {
  if (!platform) throw new Error("createContext needs a platform");
  let confirmed = false;
  const records = { plan: [], notDone: [], nextSteps: [], calls: [] };
  const trace = Boolean(platform.getEnv("OPENVIKING_INSTALL_TRACE"));

  /**
   * win32: end a timed-out CLI with everything it started. kill() ends only
   * the direct child (TerminateProcess), and a .cmd wrapper's cmd.exe or an
   * npm shim's node would leave the real CLI running and holding the pipes.
   * The tree is ended from its root, so the root must still be alive.
   */
  const killTree = (pid) => {
    const systemRoot = platform.getEnv("SystemRoot") || platform.getEnv("windir") || "C:\\Windows";
    const result = platform.spawnSync(platform.path.join(systemRoot, "System32", "taskkill.exe"), ["/PID", String(pid), "/T", "/F"], {
      stdio: "ignore",
      windowsHide: true,
    });
    return result?.status === 0;
  };

  const guard = (action, target) => {
    if (!confirmed) throw new WriteBeforeConfirmError(action, target);
  };
  const t = (en, zh) => (lang === "zh" ? zh : en);

  function print(kind, message) {
    const stream = kind === "error" ? io.stderr : io.stdout;
    const color = io.color ? COLORS[kind] : "";
    const reset = io.color ? COLORS.reset : "";
    stream.write(`${color}${PREFIX[kind]}${reset} ${message}\n`);
  }

  function readText(file) {
    try {
      const text = fsImpl.readFileSync(file, "utf8");
      // A BOM some Windows editors add is not part of the content.
      return text.charCodeAt(0) === 0xfeff ? text.slice(1) : text;
    } catch (error) {
      if (error.code === "ENOENT") return null;
      throw error;
    }
  }

  function backup(file, { style = "plain" } = {}) {
    guard("back up", file);
    if (!fsImpl.existsSync(file)) return null;
    const date = now();
    const suffix = style === "epoch" ? `.bak.${Math.floor(date.getTime() / 1000)}`
      : style === "stamp" ? `.bak.${localStamp(date)}`
        : ".bak";
    const target = `${file}${suffix}`;
    fsImpl.copyFileSync(file, target);
    return target;
  }

  function writeText(file, text, { mode, backup: backupStyle = false } = {}) {
    guard("write", file);
    const previous = readText(file);
    if (previous === text) return false;
    if (previous !== null && backupStyle) backup(file, { style: backupStyle });
    writeFileAtomic(platform, file, text, { mode, fsImpl });
    return true;
  }

  const ctx = {
    platform,
    lang,
    options: Object.freeze({ ...options }),
    bundle,
    state,
    records,
    /** Whether the plan was confirmed and the context may write. */
    get confirmed() { return confirmed; },
    /** Called once by install.mjs after the user confirms; unlocks writes. */
    confirm() { confirmed = true; },

    t,
    /**
     * Questions (tui.mjs): `ui.menu(title, default, options, {quit})` → index,
     * `ui.ask(question, {hidden})` → string|null. Not interactive (--yes, no
     * terminal): menus return their default and `ask` returns "".
     */
    ui: ui || nonInteractiveUi(t),
    /** Whether a person can be asked (install.sh INTERACTIVE). */
    get interactive() { return Boolean(ui?.interactive); },
    /**
     * A single-choice menu (install.sh tui_menu); returns the chosen index.
     * Not interactive: `defaultIndex`. `quit`: the index `q` picks.
     */
    menu(title, choices, { defaultIndex = 0, quit } = {}) {
      return ctx.ui.menu(title, defaultIndex, choices, { quit });
    },
    /** One line of input (install.sh read_tty); `hidden` for a secret. "" when not interactive, null at end of input. */
    ask(question, { hidden = false } = {}) {
      return ctx.ui.ask(question, { hidden });
    },
    info: (message) => print("info", message),
    warn: (message) => print("warn", message),
    error: (message) => print("error", message),
    /** Raw text on stdout / stderr, for a CLI's own output passed through as install.sh prints it. */
    stdout: (text) => io.stdout.write(text),
    stderr: (text) => io.stderr.write(text),
    heading: (message) => io.stdout.write(`\n${io.color ? COLORS.bold : ""}${message}${io.color ? COLORS.reset : ""}\n`),

    /** Add a plan entry (plan phase). @param {PlanEntry} entry */
    plan(entry) { records.plan.push({ harness: null, paths: [], commands: [], ...entry }); },
    /** Warn now and list the message again under "Not done" at the end (install.sh:197). */
    notDone(message) { print("warn", message); records.notDone.push(message); },
    /** Record a next-steps block. @param {NextStep} step */
    nextStep(step) { records.nextSteps.push({ next: null, updates: null, verify: null, uninstall: null, ...step }); },

    /** OpenViking home paths. */
    paths: Object.freeze({
      home: platform.home,
      ovHome: platform.ovHome,
      ovcliConf: platform.getEnv("OPENVIKING_CLI_CONFIG_FILE") || platform.path.join(platform.ovHome, "ovcli.conf"),
      agentIntegrations: platform.path.join(platform.ovHome, "agent-integrations"),
      sharedRuntime: platform.path.join(platform.ovHome, "agent-integrations", "memory-plugin-shared"),
      bundleDir: platform.path.join(platform.ovHome, "memory-plugin-marketplace"),
      integration: (name) => platform.path.join(platform.ovHome, "agent-integrations", name),
    }),

    // ---- reading (allowed in plan mode) ----
    exists: (file) => fsImpl.existsSync(file),
    readText,
    /** Top-level object; {} when absent or empty; throws on malformed (never overwrite what could not be parsed). */
    readJson: (file) => readJsonStrict(file),
    /** { text, value } of a JSONC file; text null and value {} when absent; throws on malformed. */
    readJsonc(file) {
      const text = readText(file);
      if (text === null || !text.trim()) return { text, value: {} };
      try {
        return { text, value: JSON.parse(stripJsonc(text)) };
      } catch (error) {
        throw new Error(`Cannot safely update ${file}: ${error.message}`);
      }
    },

    // ---- writing (after confirm only) ----
    backup,
    writeText,
    /** JSON with two-space indent and a newline; returns whether the file changed. */
    writeJson(file, value, opts = {}) {
      return writeText(file, `${JSON.stringify(value, null, 2)}\n`, opts);
    },
    /** Read-modify-write of a JSON object; `edit` returns the new value or mutates in place. */
    editJson(file, edit, opts = {}) {
      const current = readJsonStrict(file);
      const next = edit(current) ?? current;
      return ctx.writeJson(file, next, opts);
    },
    /** Read-modify-write of a text file (TOML, JSONC, rules); `edit(text|null)` returns the new text. */
    editText(file, edit, opts = {}) {
      return writeText(file, edit(readText(file)), opts);
    },
    mkdir(dir) { guard("create", dir); fsImpl.mkdirSync(dir, { recursive: true }); },
    remove(target) {
      guard("remove", target);
      retryTransient(platform, () => fsImpl.rmSync(target, { recursive: true, force: true }));
    },
    /** Copy a tree; `filter(src)` false skips an entry (node_modules, .git, ...). */
    copyDir(src, dest, { filter } = {}) {
      guard("copy into", dest);
      copyTree(platform, src, dest, { force: true, filter: filter || (() => true) });
    },
    /**
     * Put `staged` in place of `dest` (both on one volume).
     *
     * The old tree is renamed to `aside` first instead of deleted: Windows
     * refuses to rename a directory while a process holds a file in it or has
     * it as its working directory, and that refusal happens before anything
     * changed, whereas a recursive delete would stop half way. A refusal that
     * outlasts the short retry is a BusyDirectoryError (win32 only; elsewhere
     * the error is thrown as is). A host passes an `aside` outside its plugin
     * discovery directory so a leftover is never loaded.
     *
     * @returns {string|null} the aside path when `keepAside` and an old tree existed
     */
    swapDir(staged, dest, { aside = `${dest}.previous.${process.pid}`, keepAside = false } = {}) {
      guard("replace", dest);
      fsImpl.rmSync(aside, { recursive: true, force: true });
      let moved = false;
      try {
        retryTransient(platform, () => fsImpl.renameSync(dest, aside));
        moved = true;
      } catch (error) {
        if (error.code !== "ENOENT") throw busyOr(platform, error, dest);
      }
      try {
        fsImpl.mkdirSync(platform.path.dirname(dest), { recursive: true });
        retryTransient(platform, () => fsImpl.renameSync(staged, dest));
      } catch (error) {
        if (moved) fsImpl.renameSync(aside, dest);
        throw busyOr(platform, error, dest);
      }
      if (!moved) return null;
      if (keepAside) return aside;
      try { fsImpl.rmSync(aside, { recursive: true, force: true }); } catch {}
      return null;
    },
    /** Restrict a credentials file to the current user (chmod 600 / best-effort icacls). */
    restrictToUser(file) { guard("restrict", file); return platform.restrictToUser(file); },

    // ---- CLIs ----
    /** The launch an agent CLI would use (exe, npm JS entry, cmd wrapper, or missing). */
    resolveCli(name) {
      return resolveCliLaunch(name, {
        platform: platform.os,
        pathValue: platform.getEnv("PATH") || "",
        pathExt: platform.getEnv("PATHEXT") || undefined,
        execPath: platform.execPath,
        comSpec: platform.getEnv("ComSpec") || undefined,
        extraPaths: knownLocations(name),
        pathExists: (file) => platform.probe.exists(file),
      });
    },
    /** Whether the CLI can be started (PATH, then known install locations). */
    hasCli(name) {
      if (platform.isWindows) return ctx.resolveCli(name).kind !== "missing";
      return Boolean(platform.which(name)) || knownLocations(name).some((file) => platform.probe.isExecutable(file));
    },

    /**
     * Run an agent CLI through cli-launch (no shell, no interpolated string).
     * Secrets go in `env` or `input`, never in `args`.
     *
     * @param {string} name   command name or absolute path
     * @param {string[]} args
     * `echo` also passes the child's output through to this run's stdout and
     * stderr as it arrives, the way install.sh leaves a CLI's own progress and
     * success lines unredirected (npm install, claude plugin install).
     *
     * @param {{env?: object, cwd?: string, input?: string, timeoutMs?: number, readOnly?: boolean, echo?: boolean}} [opts]
     * @returns {Promise<CliResult>}
     */
    runCli(name, args = [], { env, cwd, input, timeoutMs = 120_000, readOnly = false, echo = false } = {}) {
      if (!readOnly) guard("run", `${name} ${args.join(" ")}`);
      let launch = ctx.resolveCli(name);
      // POSIX: start a known install location when the name is not on PATH.
      if (launch.kind === "posix" && !platform.which(name)) {
        const known = knownLocations(name).find((file) => platform.probe.isExecutable(file));
        if (known) launch = { ...launch, command: known };
      }
      const argv = launchArgv(launch, args);
      const record = { name, argv: [name, ...args], launch: launch.kind, cwd: cwd || null, status: null };
      records.calls.push(record);
      if (trace) io.stderr.write(`${JSON.stringify({ trace: "cli", ...record })}\n`);
      return new Promise((resolve) => {
        let stdout = "";
        let stderr = "";
        let settled = false;
        let child;
        const done = (status, error = null) => {
          if (settled) return;
          settled = true;
          record.status = status;
          resolve({ status, stdout, stderr, error, argv: record.argv, launch });
        };
        try {
          child = spawnImpl(argv.command, argv.args, {
            cwd,
            env: { ...platform.env, ...env },
            stdio: ["pipe", "pipe", "pipe"],
            windowsHide: true,
            windowsVerbatimArguments: argv.windowsVerbatimArguments,
            shell: false,
          });
        } catch (error) {
          done(null, error);
          return;
        }
        let timedOut = false;
        const timer = setTimeout(() => {
          timedOut = true;
          try {
            if (!(platform.isWindows && child.pid && killTree(child.pid))) child.kill();
          } catch {}
        }, timeoutMs);
        // Decode as a stream: a CJK character split across two chunks stays whole.
        child.stdout?.setEncoding?.("utf8");
        child.stderr?.setEncoding?.("utf8");
        child.stdout?.on("data", (chunk) => {
          stdout += chunk;
          if (echo) io.stdout.write(chunk);
        });
        child.stderr?.on("data", (chunk) => {
          stderr += chunk;
          if (echo) io.stderr.write(chunk);
        });
        child.on("error", (error) => { clearTimeout(timer); done(null, error); });
        child.on("close", (code) => { clearTimeout(timer); done(code); });
        // A descendant taskkill missed may still hold the pipes, which would
        // keep 'close' from ever firing: after a timeout, 'exit' is enough.
        child.on("exit", (code) => {
          if (!timedOut) return;
          setTimeout(() => {
            child.stdout?.destroy?.();
            child.stderr?.destroy?.();
            done(code);
          }, 2000);
        });
        child.stdin?.on("error", () => {});
        child.stdin?.end(input ?? "");
      });
    },
    /** Run a Node script with the installer's own Node. Same options as runCli. */
    runNode(script, args = [], opts = {}) {
      return ctx.runCli(platform.execPath, [script, ...args], opts);
    },
  };
  return ctx;
}
