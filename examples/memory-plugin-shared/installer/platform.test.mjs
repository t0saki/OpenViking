import assert from "node:assert/strict";
import { chmodSync, lstatSync, mkdirSync, mkdtempSync, readFileSync, readdirSync, rmSync, statSync, symlinkSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, win32 } from "node:path";
import test from "node:test";

import { createPlatform, retryTransient, writeFileAtomic } from "./platform.mjs";
import { memoryProbe } from "../testing/memory-probe.mjs";

const WIN_HOME = "C:\\Users\\Jane O'Doe 张三";

function win(env = {}, files = [], dirs = []) {
  return createPlatform({
    os: "win32",
    env: { USERPROFILE: WIN_HOME, HOME: "/c/Users/wrong", PATH: "", ...env },
    probe: memoryProbe({ files, dirs, caseInsensitive: true, pathFlavour: win32 }),
  });
}

test("win32 home is USERPROFILE, never HOME", () => {
  const p = win();
  assert.equal(p.home, WIN_HOME);
  assert.equal(p.ovHome, `${WIN_HOME}\\.openviking`);
  assert.equal(p.appData, `${WIN_HOME}\\AppData\\Roaming`);
  assert.equal(p.localAppData, `${WIN_HOME}\\AppData\\Local`);
  assert.equal(win({ APPDATA: "D:\\Roam" }).appData, "D:\\Roam");
});

test("posix home is HOME and OPENVIKING_HOME wins with ~ expanded", () => {
  const p = createPlatform({ os: "linux", env: { HOME: "/home/jane", OPENVIKING_HOME: "~/ov" } });
  assert.equal(p.home, "/home/jane");
  assert.equal(p.ovHome, "/home/jane/ov");
  assert.equal(p.appData, null);
  assert.equal(win({ OPENVIKING_HOME: "~\\ov" }).ovHome, `${WIN_HOME}\\ov`);
});

test("win32 env names are case-insensitive", () => {
  const p = createPlatform({ os: "win32", env: { UserProfile: WIN_HOME, Path: "C:\\bin" } });
  assert.equal(p.home, WIN_HOME);
  assert.deepEqual(p.pathEntries(), ["C:\\bin"]);
});

test("catalog templates resolve per OS, env first", () => {
  const p = win({ COPILOT_HOME: "D:\\cop" });
  assert.equal(p.resolvePath(["$COPILOT_HOME", "{home}/.copilot"]), "D:\\cop");
  assert.equal(p.resolvePath(["$COPILOT_HOME/hooks/x.json", "{home}/.copilot/hooks/x.json"]), "D:\\cop\\hooks\\x.json");
  assert.equal(win().resolvePath(["$COPILOT_HOME", "{home}/.copilot"]), `${WIN_HOME}\\.copilot`);
  assert.equal(p.resolvePath({ darwin: "{home}/Library/x", win32: "{appData}/Trae/User/mcp.json" }),
    `${WIN_HOME}\\AppData\\Roaming\\Trae\\User\\mcp.json`);
  const linux = createPlatform({ os: "linux", env: { HOME: "/home/j" } });
  assert.equal(linux.resolvePath("{appData}/x"), null, "a win32-only token has no value on linux");
  assert.equal(linux.resolvePath({ win32: "{home}/x" }), null);
  assert.equal(linux.resolvePath({ all: "{home}/x" }), "/home/j/x");
});

test("expandLocations expands one * segment, newest name first", () => {
  const base = `${WIN_HOME}\\AppData\\Local\\OpenAI\\Codex\\bin`;
  const p = win({}, [`${base}\\26.1\\codex.exe`, `${base}\\26.2\\codex.exe`]);
  assert.deepEqual(p.expandLocations({ win32: ["{localAppData}/OpenAI/Codex/bin/*/codex.exe"] }), [
    `${base}\\26.2\\codex.exe`,
    `${base}\\26.1\\codex.exe`,
  ]);
});

test("expandLocations picks the newest build directory by time, then by numeric name", () => {
  const base = `${WIN_HOME}\\AppData\\Local\\OpenAI\\Codex\\bin`;
  const files = ["26.999.0", "26.1203.1", "a1b2c3", "ffee00"].map((name) => `${base}\\${name}\\codex.exe`);
  const at = (mtimes) => createPlatform({
    os: "win32",
    env: { USERPROFILE: WIN_HOME, PATH: "" },
    probe: memoryProbe({ files, caseInsensitive: true, pathFlavour: win32, mtimes }),
  }).expandLocations({ win32: ["{localAppData}/OpenAI/Codex/bin/*/codex.exe"] });
  // Hash-named builds: the most recently written one first.
  assert.equal(at({ [`${base}\\a1b2c3`]: 2000, [`${base}\\ffee00`]: 1000 })[0], `${base}\\a1b2c3\\codex.exe`);
  // Same time: version-like names compare as numbers, not text.
  const tie = at({}).filter((file) => /\\26\./u.test(file));
  assert.deepEqual(tie, [`${base}\\26.1203.1\\codex.exe`, `${base}\\26.999.0\\codex.exe`]);
});

test("win32 nodeBin is a node.exe that outlives the installer's shell", () => {
  const nodeAt = (dir, { links = {}, execPath = "C:\\Program Files\\nodejs\\node.exe", ext = "exe" } = {}) => createPlatform({
    os: "win32",
    env: { USERPROFILE: WIN_HOME, PATH: dir, PATHEXT: ".COM;.EXE;.BAT;.CMD" },
    execPath,
    probe: memoryProbe({ files: [`${dir}\\node.${ext}`], caseInsensitive: true, pathFlavour: win32, links }),
  }).nodeBin;
  assert.equal(nodeAt("D:\\Tools\\node"), "D:\\Tools\\node\\node.exe");
  // An npm `node` package's node.cmd cannot be started by an exec-form host.
  assert.equal(nodeAt(`${WIN_HOME}\\AppData\\Roaming\\npm`, { ext: "cmd" }), "C:\\Program Files\\nodejs\\node.exe");
  // fnm's per-shell link is followed to the version it points at.
  const shell = `${WIN_HOME}\\AppData\\Local\\fnm_multishells\\1234_5678`;
  const real = `${WIN_HOME}\\AppData\\Roaming\\fnm\\node-versions\\v22.11.0\\installation\\node.exe`;
  assert.equal(nodeAt(shell, { links: { [`${shell}\\node.exe`]: real } }), real);
  // fnm's default alias, when it is that same binary, outlives the version it points at today.
  const fnmAt = (aliasTarget, env = {}) => {
    const base = env.FNM_DIR || `${WIN_HOME}\\AppData\\Roaming\\fnm`;
    const alias = `${base}\\aliases\\default\\node.exe`;
    return createPlatform({
      os: "win32",
      env: { USERPROFILE: WIN_HOME, PATH: shell, PATHEXT: ".EXE", ...env },
      probe: memoryProbe({
        files: [`${shell}\\node.exe`, ...(aliasTarget ? [alias] : [])], caseInsensitive: true, pathFlavour: win32,
        links: { [`${shell}\\node.exe`]: real, ...(aliasTarget ? { [alias]: aliasTarget } : {}) },
      }),
    }).nodeBin;
  };
  assert.equal(fnmAt(real), `${WIN_HOME}\\AppData\\Roaming\\fnm\\aliases\\default\\node.exe`);
  assert.equal(fnmAt(real, { FNM_DIR: "D:\\fnm" }), "D:\\fnm\\aliases\\default\\node.exe");
  assert.equal(fnmAt(real.replace("v22.11.0", "v24.1.0")), real, "the default is another version: the shell's own");
  assert.equal(fnmAt(null), real, "no default alias");
  // POSIX keeps `command -v node`.
  const posix = createPlatform({ os: "linux", env: { HOME: "/h", PATH: "/opt/n/bin" }, execPath: "/x/node", probe: memoryProbe({ files: ["/opt/n/bin/node"] }) });
  assert.equal(posix.nodeBin, "/opt/n/bin/node");
});

test("win32 which uses PATHEXT, skips extensionless shims and .ps1", () => {
  const npm = "C:\\Users\\j\\AppData\\Roaming\\npm";
  const p = win({ PATH: `"${npm}";C:\\Windows`, PATHEXT: ".COM;.EXE;.BAT;.CMD" }, [
    `${npm}\\codex`, `${npm}\\codex.ps1`, `${npm}\\codex.cmd`, "C:\\Windows\\node.exe",
  ]);
  assert.equal(p.which("codex"), `${npm}\\codex.cmd`);
  assert.equal(p.which("node"), "C:\\Windows\\node.exe");
  assert.equal(p.which("missing"), null);
  assert.equal(p.which("C:\\Windows\\node"), "C:\\Windows\\node.exe");
});

test("posix which needs an executable file", () => {
  const p = createPlatform({ os: "linux", env: { HOME: "/h", PATH: "/a:/b" }, probe: memoryProbe({ files: ["/b/claude"] }) });
  assert.equal(p.which("claude"), "/b/claude");
  assert.deepEqual(p.whichAll("claude"), ["/b/claude"]);
});

test("config paths use forward slashes on win32 only", () => {
  assert.equal(win().configPath(`${WIN_HOME}\\.openviking\\x.mjs`), "C:/Users/Jane O'Doe 张三/.openviking/x.mjs");
  assert.equal(createPlatform({ os: "linux", env: { HOME: "/h" } }).configPath("/h/a\\b"), "/h/a\\b");
});

test("shortPath and samePath follow the OS rules", () => {
  const p = win();
  assert.equal(p.shortPath(`${WIN_HOME}\\.cursor\\hooks.json`), "~\\.cursor\\hooks.json");
  assert.equal(p.shortPath(`c:\\users\\jane o'doe 张三\\.cursor`), "~\\.cursor");
  assert.equal(p.shortPath("D:\\x"), "D:\\x");
  assert.ok(p.samePath("\\\\?\\C:\\Users\\X\\.openviking\\m", "c:/users/x/.openviking/m/"));
  // Rust's canonicalize gives \\?\UNC\ for a file on a share.
  assert.ok(p.samePath("\\\\?\\UNC\\srv\\home\\.openviking\\m", "\\\\srv\\home\\.openviking\\m"));
  assert.ok(p.samePath("\\\\.\\UNC\\srv\\home\\m", "//SRV/home/m"));
  assert.ok(!p.samePath("\\\\?\\UNC\\srv\\home\\m", "C:\\srv\\home\\m"));
  const linux = createPlatform({ os: "linux", env: { HOME: "/home/j" } });
  assert.equal(linux.shortPath("/home/j/.cursor"), "~/.cursor");
  assert.ok(!linux.samePath("/a/B", "/a/b"));
});

test("npm bin dir and zip extraction per OS", () => {
  const p = win({ SystemRoot: "C:\\Windows" });
  assert.equal(p.npmBinDir("C:\\npm"), "C:\\npm");
  // tar.exe gets no non-ASCII path: it runs in the directory, the zip named relative to it.
  assert.deepEqual(p.extractZipCommand("C:\\Users\\张三\\w\\a.zip", "C:\\Users\\张三\\w\\out"),
    { command: "C:\\Windows\\System32\\tar.exe", args: ["-xf", "..\\a.zip"], cwd: "C:\\Users\\张三\\w\\out" });
  const linux = createPlatform({ os: "linux", env: { HOME: "/h" } });
  assert.equal(linux.npmBinDir("/usr/local"), "/usr/local/bin");
  assert.deepEqual(linux.extractZipCommand("a.zip", "/o"), { command: "unzip", args: ["-q", "a.zip", "-d", "/o"] });
});

test("restrictToUser grants the user's SID through System32 icacls on win32 and never throws", () => {
  const calls = [];
  const p = createPlatform({ os: "win32", env: { USERPROFILE: WIN_HOME, USERNAME: "jane" },
    spawnSync: (cmd, args) => {
      calls.push([cmd, ...args]);
      return cmd.endsWith("whoami.exe") ? { status: 0, stdout: '"corp\\jane","S-1-5-21-1-2-3-1001"\r\n' } : { status: 0 };
    } });
  assert.equal(p.restrictToUser("C:\\x\\ovcli.conf"), true);
  assert.deepEqual(calls, [
    ["C:\\Windows\\System32\\whoami.exe", "/user", "/fo", "csv", "/nh"],
    ["C:\\Windows\\System32\\icacls.exe", "C:\\x\\ovcli.conf", "/inheritance:r", "/grant:r", "*S-1-5-21-1-2-3-1001:F"],
  ]);
  // No SID: icacls never runs, so inheritance is never removed.
  const noSid = [];
  const lost = createPlatform({ os: "win32", env: { USERPROFILE: WIN_HOME, SystemRoot: "D:\\Win" },
    spawnSync: (cmd, args) => { noSid.push([cmd, ...args]); return { status: 1, stdout: "" }; } });
  assert.equal(lost.restrictToUser("C:\\x"), false);
  assert.deepEqual(noSid.map(([cmd]) => cmd), ["D:\\Win\\System32\\whoami.exe"]);
  const failing = createPlatform({ os: "win32", env: { USERPROFILE: WIN_HOME, USERNAME: "jane" },
    spawnSync: () => { throw new Error("no whoami"); } });
  assert.equal(failing.restrictToUser("C:\\x"), false);
});

// Dotfile managers link ~/.claude/settings.json or ~/.codex/config.toml into
// a repo, on Windows as on POSIX: the write goes to the target, the link stays.
test("writeFileAtomic keeps a symlinked file a link", (t) => {
  const dir = mkdtempSync(join(tmpdir(), "ov-platform-"));
  try {
    const p = createPlatform();
    const real = join(dir, "dot", "config.toml");
    mkdirSync(join(dir, "dot"));
    writeFileSync(real, "old\n");
    const link = join(dir, "config.toml");
    try {
      symlinkSync(real, link, "file");
    } catch (error) {
      if (process.platform === "win32" && error?.code === "EPERM") {
        t.skip("file symlinks need Developer Mode or admin on Windows");
        return;
      }
      throw error;
    }
    writeFileAtomic(p, link, "new\n");
    assert.ok(lstatSync(link).isSymbolicLink());
    assert.equal(readFileSync(real, "utf8"), "new\n");
    assert.equal(readFileSync(link, "utf8"), "new\n");
    assert.deepEqual(readdirSync(join(dir, "dot")), ["config.toml"]);
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test("writeFileAtomic keeps a symlinked file's mode",
  { skip: process.platform === "win32" && "Windows keeps no POSIX mode bits (chmod only toggles read-only)" }, () => {
  const dir = mkdtempSync(join(tmpdir(), "ov-platform-"));
  try {
    const p = createPlatform();
    const real = join(dir, "dot", "config.toml");
    mkdirSync(join(dir, "dot"));
    writeFileSync(real, "old\n", { mode: 0o600 });
    chmodSync(real, 0o600);
    const link = join(dir, "config.toml");
    symlinkSync(real, link);
    writeFileAtomic(p, link, "new\n");
    assert.equal(statSync(real).mode & 0o777, 0o600);
    // An explicit mode still wins.
    writeFileAtomic(p, real, "x\n", { mode: 0o640 });
    assert.equal(statSync(real).mode & 0o777, 0o640);
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test("writeFileAtomic writes without BOM, leaves no temp file", () => {
  const dir = mkdtempSync(join(tmpdir(), "ov-platform-"));
  try {
    const p = createPlatform();
    const file = join(dir, "sub", "a.json");
    writeFileAtomic(p, file, "{\"k\":\"值\"}\n");
    writeFileAtomic(p, file, "{\"k\":\"值2\"}\n");
    const bytes = readFileSync(file);
    assert.notEqual(bytes[0], 0xef);
    assert.equal(bytes.toString("utf8"), "{\"k\":\"值2\"}\n");
    assert.deepEqual(readdirSync(join(dir, "sub")), ["a.json"]);
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test("retryTransient retries EBUSY on win32 only", () => {
  const busy = () => Object.assign(new Error("busy"), { code: "EBUSY" });
  let tries = 0;
  assert.equal(retryTransient(win(), () => { tries += 1; if (tries < 3) throw busy(); return "ok"; }), "ok");
  assert.equal(tries, 3);
  tries = 0;
  assert.throws(() => retryTransient(createPlatform({ os: "linux", env: { HOME: "/h" } }), () => { tries += 1; throw busy(); }), /busy/);
  assert.equal(tries, 1);
});
