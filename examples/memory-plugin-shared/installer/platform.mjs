/**
 * The machine the installer runs on, as one injected object.
 *
 * Nothing under installer/ reads process.platform, process.env or os.homedir()
 * directly: it reads them from here, so a Linux test can hand a module a
 * win32 platform (with a Windows home, env and a fake file probe) and exercise
 * the Windows branch without a Windows machine.
 *
 * Two kinds of path live side by side. Paths the installer opens are built
 * with `platform.path` (the target OS flavour). Paths it writes into a host's
 * config are passed through `platform.configPath()`, which uses forward
 * slashes on win32: every host we target accepts them, and they survive the
 * JSON escaping and the shells (cmd, PowerShell, Git Bash) a registration may
 * pass through. Tests that write real files therefore run with the platform of
 * the machine they run on; win32 branches are exercised through pure
 * functions and plan mode (see contracts.md).
 */

import { spawnSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";

const DEFAULT_PATHEXT = ".COM;.EXE;.BAT;.CMD";
// Errors Windows raises while another process (an editor, the agent, an
// antivirus scan) briefly holds a file we are replacing.
const WIN32_BUSY_CODES = new Set(["EPERM", "EACCES", "EBUSY"]);

/** The default file probe, over the real file system. */
export const realProbe = Object.freeze({
  exists: (file) => fs.existsSync(file),
  isFile: (file) => {
    try { return fs.statSync(file).isFile(); } catch { return false; }
  },
  isDirectory: (file) => {
    try { return fs.statSync(file).isDirectory(); } catch { return false; }
  },
  isExecutable: (file) => {
    try {
      if (!fs.statSync(file).isFile()) return false;
      fs.accessSync(file, fs.constants.X_OK);
      return true;
    } catch { return false; }
  },
  readdir: (dir) => {
    try { return fs.readdirSync(dir); } catch { return []; }
  },
  isSymlink: (file) => {
    try { return fs.lstatSync(file).isSymbolicLink(); } catch { return false; }
  },
  realpath: (file) => {
    try { return fs.realpathSync(file); } catch { return file; }
  },
  mtimeMs: (file) => {
    try { return fs.statSync(file).mtimeMs; } catch { return 0; }
  },
});

/**
 * A probe over a fixed set of paths, for tests. `files` and `dirs` are
 * absolute paths in the target flavour; every file counts as executable.
 * Lookups are case-insensitive when `caseInsensitive` is set (win32).
 * `mtimes` maps a path to its modification time (default 0); `links` maps a
 * path to what realpath returns for it.
 */
export function memoryProbe({ files = [], dirs = [], caseInsensitive = false, pathFlavour = path.posix, mtimes = {}, links = {} } = {}) {
  const key = (p) => {
    const normal = pathFlavour.normalize(p);
    return caseInsensitive ? normal.toLowerCase() : normal;
  };
  const fileSet = new Set(files.map(key));
  const dirSet = new Set(dirs.map(key));
  for (const file of files) {
    let dir = pathFlavour.dirname(file);
    while (dir && dir !== pathFlavour.dirname(dir)) {
      dirSet.add(key(dir));
      dir = pathFlavour.dirname(dir);
    }
  }
  const children = (dir) => {
    const prefix = key(dir).replace(/[\\/]+$/u, "") + pathFlavour.sep;
    const names = new Set();
    for (const entry of [...fileSet, ...dirSet]) {
      if (!entry.startsWith(prefix)) continue;
      const rest = entry.slice(prefix.length);
      if (rest) names.add(rest.split(pathFlavour.sep)[0]);
    }
    return [...names];
  };
  // readdir answers with the original casing where one is known.
  const original = new Map([...files, ...dirs].map((p) => [key(p), pathFlavour.normalize(p)]));
  return Object.freeze({
    exists: (p) => fileSet.has(key(p)) || dirSet.has(key(p)),
    isFile: (p) => fileSet.has(key(p)),
    isDirectory: (p) => dirSet.has(key(p)),
    isExecutable: (p) => fileSet.has(key(p)),
    readdir: (dir) => children(dir).map((name) => {
      const full = original.get(key(pathFlavour.join(dir, name)));
      return full ? pathFlavour.basename(full) : name;
    }),
    isSymlink: (p) => Object.keys(links).some((link) => key(link) === key(p)),
    realpath: (p) => {
      const hit = Object.keys(links).find((link) => key(link) === key(p));
      return hit === undefined ? p : links[hit];
    },
    mtimeMs: (p) => {
      const hit = Object.keys(mtimes).find((file) => key(file) === key(p));
      return hit === undefined ? 0 : mtimes[hit];
    },
  });
}

// fnm puts a per-shell link to the active Node under this directory and
// removes it when that shell ends (https://github.com/Schniz/fnm, `fnm env`).
const FNM_MULTISHELL = /[\\/]fnm_multishells[\\/]/iu;

function stripQuotes(value) {
  const entry = String(value || "").trim();
  return entry.length >= 2 && entry.startsWith('"') && entry.endsWith('"') ? entry.slice(1, -1) : entry;
}

/**
 * Build the platform object.
 *
 * @param {object} [options]
 * @param {"win32"|"darwin"|"linux"} [options.os] target OS (default: the running one)
 * @param {Record<string,string|undefined>} [options.env] environment (default: process.env, copied)
 * @param {string} [options.home] user home; default USERPROFILE on win32 (never HOME there), HOME elsewhere
 * @param {string} [options.arch] process.arch value
 * @param {string} [options.execPath] the node binary
 * @param {string} [options.tmpdir] temp directory
 * @param {object} [options.probe] file probe (realProbe or memoryProbe)
 * @param {Function} [options.spawnSync] child_process.spawnSync stand-in
 */
export function createPlatform({
  os: target = process.platform,
  env = process.env,
  home,
  arch = process.arch,
  execPath = process.execPath,
  tmpdir,
  probe = realProbe,
  spawnSync: spawnSyncImpl = spawnSync,
} = {}) {
  const isWindows = target === "win32";
  const flavour = isWindows ? path.win32 : path.posix;
  const environment = Object.freeze({ ...env });
  const getEnv = (name) => {
    if (!isWindows) return environment[name];
    // Windows environment names are case-insensitive.
    const hit = Object.keys(environment).find((key) => key.toUpperCase() === name.toUpperCase());
    return hit === undefined ? undefined : environment[hit];
  };
  const nonEmpty = (name) => {
    const value = getEnv(name);
    return value === undefined || value === "" ? undefined : value;
  };

  const userHome = home
    || (isWindows
      ? nonEmpty("USERPROFILE")
        || (nonEmpty("HOMEDRIVE") && nonEmpty("HOMEPATH") ? `${getEnv("HOMEDRIVE")}${getEnv("HOMEPATH")}` : undefined)
      : nonEmpty("HOME"))
    || os.homedir();

  /** `~`, `~/x` and (win32) `~\x` expanded against the user home. */
  function expandHome(value) {
    const text = String(value ?? "");
    if (text === "~") return userHome;
    if (text.startsWith("~/") || (isWindows && text.startsWith("~\\"))) {
      return flavour.join(userHome, text.slice(2));
    }
    return text;
  }

  const appData = isWindows ? nonEmpty("APPDATA") || flavour.join(userHome, "AppData", "Roaming") : null;
  const localAppData = isWindows ? nonEmpty("LOCALAPPDATA") || flavour.join(userHome, "AppData", "Local") : null;
  const ovHome = nonEmpty("OPENVIKING_HOME") ? flavour.resolve(expandHome(getEnv("OPENVIKING_HOME"))) : flavour.join(userHome, ".openviking");

  const tokens = { home: userHome, ovHome, appData, localAppData };

  /**
   * Expand one path template from the catalog. `{home}`, `{ovHome}`,
   * `{appData}`, `{localAppData}` are replaced; a leading `$NAME` is the env
   * var NAME, optionally followed by `/more/segments` (unset or empty → null).
   * A token that has no value on this OS makes the template null. Segments
   * are separated by `/`.
   */
  function expandTemplate(template) {
    const text = String(template);
    const envMatch = /^\$([A-Za-z_][A-Za-z0-9_]*)(\/.*)?$/u.exec(text);
    if (envMatch) {
      const value = nonEmpty(envMatch[1]);
      if (value === undefined) return null;
      const rest = (envMatch[2] || "").split("/").filter(Boolean);
      return flavour.normalize(flavour.join(expandHome(value), ...rest));
    }
    let missing = false;
    const replaced = text.replace(/\{(home|ovHome|appData|localAppData)\}/gu, (_, name) => {
      if (!tokens[name]) missing = true;
      return tokens[name] || "";
    });
    if (missing) return null;
    return flavour.normalize(replaced.split("/").join(flavour.sep) || flavour.sep);
  }

  /**
   * Resolve a catalog path spec: a template, a list of alternatives (first
   * non-null wins), or an object keyed by OS with an optional `all`.
   */
  function resolvePath(spec) {
    if (spec === null || spec === undefined) return null;
    if (Array.isArray(spec)) {
      for (const alternative of spec) {
        const value = resolvePath(alternative);
        if (value) return value;
      }
      return null;
    }
    if (typeof spec === "object") return resolvePath(spec[target] ?? spec.all);
    return expandTemplate(spec);
  }

  /** Every concrete path a list of templates names, expanding one `*` segment. */
  function expandLocations(spec) {
    const list = Array.isArray(spec) ? spec : typeof spec === "object" && spec ? [spec[target] ?? spec.all].flat() : [spec];
    const out = [];
    for (const template of list.filter(Boolean)) {
      const resolved = expandTemplate(template);
      if (!resolved) continue;
      const parts = resolved.split(flavour.sep);
      const star = parts.indexOf("*");
      if (star === -1) { out.push(resolved); continue; }
      const parent = parts.slice(0, star).join(flavour.sep) || flavour.sep;
      // Newest first. Codex app build directories are hashes, not versions
      // (helper.md), so the directory's modification time decides; names
      // compare numerically only to break a tie.
      const mtime = (name) => probe.mtimeMs?.(flavour.join(parent, name)) || 0;
      const names = probe.readdir(parent)
        .sort((a, b) => mtime(b) - mtime(a) || b.localeCompare(a, undefined, { numeric: true }));
      for (const name of names) {
        out.push([...parts.slice(0, star), name, ...parts.slice(star + 1)].join(flavour.sep));
      }
    }
    return out;
  }

  const pathEntries = () => String(getEnv("PATH") ?? "").split(isWindows ? ";" : ":").map(stripQuotes).filter(Boolean);
  const pathExts = () => (nonEmpty("PATHEXT") || DEFAULT_PATHEXT).split(";").map((ext) => ext.trim().toLowerCase()).filter(Boolean);

  /**
   * Every match for a command on PATH, in PATH order.
   *
   * win32: a name without an extension is tried with each PATHEXT extension,
   * never bare (npm drops an extensionless POSIX shim beside its `.cmd`) and
   * never `.ps1` (execution policy may block it, and PATHEXT does not list
   * it). A name with an extension is taken as is.
   */
  function whichAll(name, { pathValue } = {}) {
    if (!name) return [];
    const entries = pathValue === undefined ? pathEntries() : String(pathValue).split(isWindows ? ";" : ":").map(stripQuotes).filter(Boolean);
    if (flavour.isAbsolute(name) || name.includes("/") || (isWindows && name.includes("\\"))) {
      const candidate = flavour.resolve(name);
      if (isWindows) {
        if (flavour.extname(candidate)) return probe.isFile(candidate) ? [candidate] : [];
        return pathExts().map((ext) => candidate + ext).filter((file) => probe.isFile(file));
      }
      return probe.isExecutable(candidate) ? [candidate] : [];
    }
    const out = [];
    for (const dir of entries) {
      if (isWindows) {
        const hasExt = flavour.extname(name) !== "";
        const names = hasExt ? [name] : pathExts().map((ext) => name + ext);
        for (const candidate of names) {
          if (candidate.toLowerCase().endsWith(".ps1")) continue;
          const file = flavour.join(dir, candidate);
          if (probe.isFile(file)) out.push(file);
        }
      } else {
        const file = flavour.join(dir, name);
        if (probe.isExecutable(file)) out.push(file);
      }
    }
    return out;
  }

  /** The first match for a command on PATH, or null. */
  function which(name, options) {
    return whichAll(name, options)[0] || null;
  }

  /** Forward slashes on win32 (for paths written into host configs); unchanged elsewhere. */
  function configPath(value) {
    return isWindows ? String(value).replace(/\\/gu, "/") : String(value);
  }

  /** The path as the user should read it: home shortened to `~`. */
  function shortPath(value) {
    const text = String(value);
    const same = isWindows
      ? text.toLowerCase() === userHome.toLowerCase()
      : text === userHome;
    if (same) return "~";
    const prefix = userHome.replace(/[\\/]+$/u, "") + flavour.sep;
    const starts = isWindows ? text.toLowerCase().startsWith(prefix.toLowerCase()) : text.startsWith(prefix);
    return starts ? `~${flavour.sep}${text.slice(prefix.length)}` : text;
  }

  /**
   * Whether two paths name the same file as this OS compares them. win32:
   * case-insensitive, separators unified, the `\\?\` prefix Codex's
   * canonicalize adds stripped (host-codex.md §4).
   */
  function samePath(a, b) {
    if (!a || !b) return false;
    const norm = (p) => {
      let text = String(p);
      if (isWindows) text = text.replace(/^\\\\\?\\/u, "").replace(/\//gu, "\\");
      text = flavour.normalize(text).replace(/[\\/]+$/u, "");
      return isWindows ? text.toLowerCase() : text;
    };
    return norm(a) === norm(b);
  }

  /** Where `npm install -g --prefix P` puts executables. */
  function npmBinDir(prefix) {
    // npm on Windows links executables into the prefix itself
    // (https://docs.npmjs.com/cli/v11/configuring-npm/folders).
    return isWindows ? prefix : flavour.join(prefix, "bin");
  }

  /**
   * The command that unpacks a zip into an existing directory.
   * win32: the tar.exe that ships with Windows 10+, by full path so a Git
   * Bash or MSYS tar earlier on PATH is never picked.
   */
  function extractZipCommand(zipFile, destDir) {
    if (isWindows) {
      const systemRoot = nonEmpty("SystemRoot") || nonEmpty("windir") || "C:\\Windows";
      return { command: flavour.join(systemRoot, "System32", "tar.exe"), args: ["-xf", zipFile, "-C", destDir] };
    }
    return { command: "unzip", args: ["-q", zipFile, "-d", destDir] };
  }

  /**
   * Restrict a credentials file to the current user. POSIX: chmod 600.
   * win32: best-effort icacls (the profile ACL already keeps others out);
   * a failure is not an error. Returns whether the restriction applied.
   */
  function restrictToUser(file) {
    if (!isWindows) {
      try { fs.chmodSync(file, 0o600); return true; } catch { return false; }
    }
    const user = nonEmpty("USERNAME");
    if (!user) return false;
    try {
      const result = spawnSyncImpl("icacls", [file, "/inheritance:r", "/grant:r", `${user}:F`], {
        stdio: "ignore",
        windowsHide: true,
      });
      return result.status === 0;
    } catch {
      return false;
    }
  }

  /**
   * The node that hook commands and MCP entries name: the one on PATH, as
   * install.sh's `command -v node` (install.sh:4317), which stays valid when a
   * package manager upgrades Node where execPath (the resolved binary) may not.
   * win32: only a node.exe (exec-form hosts cannot start a node.cmd shim
   * without a shell), and an fnm per-shell link is followed to the real binary,
   * since the link disappears with the shell that ran the installer.
   */
  function resolveNodeBin() {
    if (!isWindows) return which("node") || execPath;
    const onPath = which("node");
    const candidate = onPath && flavour.extname(onPath).toLowerCase() === ".exe" ? onPath : execPath;
    return FNM_MULTISHELL.test(candidate) ? probe.realpath(candidate) : candidate;
  }

  /** Whether an fs error is a transient lock worth retrying on this OS. */
  function isTransientFsError(error) {
    return isWindows && WIN32_BUSY_CODES.has(error?.code);
  }

  return Object.freeze({
    os: target,
    isWindows,
    arch,
    env: environment,
    getEnv,
    path: flavour,
    sep: flavour.sep,
    pathDelimiter: isWindows ? ";" : ":",
    home: userHome,
    ovHome,
    appData,
    localAppData,
    execPath,
    nodeBin: resolveNodeBin(),
    tmpdir: tmpdir || os.tmpdir(),
    probe,
    // For the few short read-only probes the engine runs itself (macOS locale).
    spawnSync: spawnSyncImpl,
    expandHome,
    expandTemplate,
    resolvePath,
    expandLocations,
    pathEntries,
    pathExts,
    which,
    whichAll,
    configPath,
    shortPath,
    samePath,
    npmBinDir,
    extractZipCommand,
    restrictToUser,
    isTransientFsError,
  });
}

/** The platform of the running process. Only install.mjs calls this. */
export function currentPlatform(overrides = {}) {
  return createPlatform(overrides);
}

function sleepSync(ms) {
  Atomics.wait(new Int32Array(new SharedArrayBuffer(4)), 0, 0, ms);
}

/**
 * Write a file atomically: a unique temp name beside it, then rename. On
 * win32 the rename is retried for about a second when another process holds
 * the target (EPERM/EACCES/EBUSY). Text is written as UTF-8 without a BOM.
 *
 * @param {ReturnType<typeof createPlatform>} platform
 * @param {string} file
 * @param {string|Buffer} data
 * @param {{mode?: number, fsImpl?: typeof fs}} [options]
 */
export function writeFileAtomic(platform, file, data, { mode = 0o644, fsImpl = fs } = {}) {
  fsImpl.mkdirSync(platform.path.dirname(file), { recursive: true });
  const tmp = `${file}.${process.pid}.${Math.random().toString(36).slice(2, 10)}.tmp`;
  // No mode bits on win32: chmod there only toggles read-only.
  fsImpl.writeFileSync(tmp, data, platform.isWindows ? undefined : { mode });
  retryTransient(platform, () => fsImpl.renameSync(tmp, file), () => {
    try { fsImpl.rmSync(tmp, { force: true }); } catch {}
  });
}

/**
 * Run a file operation, retrying a transient win32 lock for about a second.
 * `cleanup` runs once when the operation finally fails.
 */
export function retryTransient(platform, operation, cleanup = () => {}) {
  const deadline = Date.now() + 1000;
  for (let attempt = 0; ; attempt += 1) {
    try {
      return operation();
    } catch (error) {
      if (!platform.isTransientFsError(error) || Date.now() >= deadline) {
        cleanup();
        throw error;
      }
      sleepSync(Math.min(50 * (attempt + 1), 200));
    }
  }
}
