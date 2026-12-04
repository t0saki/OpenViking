import assert from "node:assert/strict";
import { mkdtempSync, readFileSync, readdirSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, win32 } from "node:path";
import test from "node:test";

import { createPlatform, memoryProbe, retryTransient, writeFileAtomic } from "./platform.mjs";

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
  const linux = createPlatform({ os: "linux", env: { HOME: "/home/j" } });
  assert.equal(linux.shortPath("/home/j/.cursor"), "~/.cursor");
  assert.ok(!linux.samePath("/a/B", "/a/b"));
});

test("npm bin dir and zip extraction per OS", () => {
  const p = win({ SystemRoot: "C:\\Windows" });
  assert.equal(p.npmBinDir("C:\\npm"), "C:\\npm");
  assert.deepEqual(p.extractZipCommand("a.zip", "D:\\out"), { command: "C:\\Windows\\System32\\tar.exe", args: ["-xf", "a.zip", "-C", "D:\\out"] });
  const linux = createPlatform({ os: "linux", env: { HOME: "/h" } });
  assert.equal(linux.npmBinDir("/usr/local"), "/usr/local/bin");
  assert.deepEqual(linux.extractZipCommand("a.zip", "/o"), { command: "unzip", args: ["-q", "a.zip", "-d", "/o"] });
});

test("restrictToUser runs icacls on win32 and never throws", () => {
  const calls = [];
  const p = createPlatform({ os: "win32", env: { USERPROFILE: WIN_HOME, USERNAME: "jane" },
    spawnSync: (cmd, args) => { calls.push([cmd, ...args]); return { status: 0 }; } });
  assert.equal(p.restrictToUser("C:\\x\\ovcli.conf"), true);
  assert.deepEqual(calls, [["icacls", "C:\\x\\ovcli.conf", "/inheritance:r", "/grant:r", "jane:F"]]);
  const failing = createPlatform({ os: "win32", env: { USERPROFILE: WIN_HOME, USERNAME: "jane" },
    spawnSync: () => { throw new Error("no icacls"); } });
  assert.equal(failing.restrictToUser("C:\\x"), false);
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
