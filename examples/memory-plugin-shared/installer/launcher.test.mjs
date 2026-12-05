/**
 * The Windows launcher (install.ps1) and the installer.zip it downloads.
 *
 * Runs everywhere:
 *   - installer.zip: contents, stamped version, marker, same bytes on every
 *     build, and the import closure (every module the engine imports ships).
 *   - install.ps1 as text: ASCII only, the engine's value flags.
 * Runs where a PowerShell is found (`pwsh` on PATH, OPENVIKING_TEST_PWSH, and
 * on Windows also Windows PowerShell 5.1):
 *   - the parser accepts it with none of the syntax 5.1 lacks; under
 *     powershell.exe the 5.1 parser itself checks it;
 *   - its argument, JSON, command-line and language functions, run alone;
 *   - the whole launcher against a local download site and a stub engine:
 *     -File, the scriptblock form with flags and `irm | iex`, exit codes,
 *     arguments arriving intact, the download race, a missing Node.js.
 * Windows only: installing Node.js from a zip site, and a real install and
 * uninstall through the real engine.
 */

import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { createHash } from "node:crypto";
import {
  existsSync, mkdirSync, mkdtempSync, readFileSync, readdirSync, rmSync, statSync, symlinkSync, writeFileSync,
} from "node:fs";
import { createServer } from "node:http";
import { tmpdir } from "node:os";
import path from "node:path";
import test from "node:test";
import { fileURLToPath, pathToFileURL } from "node:url";
import zlib from "node:zlib";

import { FLAGS, VERSION_FLOORS } from "./catalog.mjs";
import { ENGINE_MARKER, ENTRY, ZIP_TOP_DIR, engineRoot, listEngineFiles, markerContent } from "./layout.mjs";
import { zipBytes } from "../testing/zip.mjs";

const HERE = path.dirname(fileURLToPath(import.meta.url));
const SHARED = path.resolve(HERE, "..");
const REPO = path.resolve(SHARED, "..", "..");
const LAUNCHER = path.join(SHARED, "install.ps1");
const BUILD_ZIP = path.join(REPO, ".github", "scripts", "build-installer-zip.mjs");
const IS_WINDOWS = process.platform === "win32";
// A profile name with a space, an apostrophe and CJK, as the spec asks.
const PROFILE_NAME = "Jane O'Doe 张三";

const zipTool = await import(pathToFileURL(BUILD_ZIP).href);

// ---------------------------------------------------------------------------
// helpers

function tempDir(prefix) {
  return mkdtempSync(path.join(tmpdir(), prefix));
}

function onPath(name) {
  const exts = IS_WINDOWS ? [".exe"] : [""];
  for (const dir of String(process.env.PATH || process.env.Path || "").split(path.delimiter)) {
    if (!dir) continue;
    for (const ext of exts) {
      const file = path.join(dir, name + ext);
      try { if (statSync(file).isFile()) return file; } catch {}
    }
  }
  return null;
}

/** The PowerShells to run under: pwsh 7 when present; on Windows also 5.1. */
function shells() {
  const out = [];
  const pwsh = process.env.OPENVIKING_TEST_PWSH || onPath("pwsh");
  if (pwsh) out.push({ name: "pwsh", file: pwsh });
  if (IS_WINDOWS) {
    const root = process.env.SystemRoot || "C:\\Windows";
    const winps = path.join(root, "System32", "WindowsPowerShell", "v1.0", "powershell.exe");
    if (existsSync(winps)) out.push({ name: "powershell-5.1", file: winps });
  }
  return out;
}
const SHELLS = shells();
const NO_SHELL = SHELLS.length === 0 ? "no PowerShell found (install pwsh or set OPENVIKING_TEST_PWSH)" : false;

/** An env copy with names set case-insensitively, as Windows treats them. */
function envWith(base, changes) {
  const out = { ...base };
  for (const [name, value] of Object.entries(changes)) {
    for (const key of Object.keys(out)) {
      if (key.toLowerCase() === name.toLowerCase()) delete out[key];
    }
    if (value !== undefined && value !== null) out[name] = value;
  }
  return out;
}

/** The test's own env with nothing an install reads from the developer's machine. */
function cleanEnv() {
  const out = {};
  for (const [key, value] of Object.entries(process.env)) {
    if (/^(OPENVIKING_|NODE_USE_ENV_PROXY$|HTTPS?_PROXY$|NO_PROXY$|NODE_OPTIONS$)/iu.test(key)) continue;
    out[key] = value;
  }
  return out;
}

// Async: the download site these runs fetch from lives in this process.
function run(file, args, { env, cwd, timeoutMs = 120_000 } = {}) {
  return new Promise((resolve) => {
    const child = spawn(file, args, { env, cwd, stdio: ["ignore", "pipe", "pipe"], windowsHide: true });
    let stdout = "";
    let stderr = "";
    child.stdout.on("data", (chunk) => { stdout += chunk; });
    child.stderr.on("data", (chunk) => { stderr += chunk; });
    const timer = setTimeout(() => child.kill(), timeoutMs);
    child.on("error", (error) => { clearTimeout(timer); resolve({ code: null, stdout, stderr: `${stderr}${error}` }); });
    child.on("close", (code) => { clearTimeout(timer); resolve({ code, stdout, stderr }); });
  });
}

function psQuote(text) {
  return `'${String(text).replace(/'/gu, "''")}'`;
}

/**
 * Serve `routes` ({path: body | () => body}); with `files`, other paths under
 * `/dl/` are read from that directory, laid out like the download site.
 */
async function withServer(routes, fn, { files } = {}) {
  const server = createServer((req, res) => {
    const pathname = new URL(req.url, "http://x").pathname;
    let body = routes[pathname];
    if (body === undefined && files && pathname.startsWith("/dl/")) {
      const file = path.join(files, ...decodeURIComponent(pathname.slice(4)).split("/"));
      if (path.relative(files, file).startsWith("..")) body = undefined;
      else if (existsSync(file) && statSync(file).isFile()) body = readFileSync(file);
    }
    if (body === undefined) {
      res.writeHead(404).end();
      return;
    }
    res.writeHead(200, { "Content-Type": "application/octet-stream" });
    res.end(typeof body === "function" ? body() : body);
  });
  await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
  try {
    return await fn(`http://127.0.0.1:${server.address().port}`);
  } finally {
    await new Promise((resolve) => server.close(resolve));
  }
}

/** Entries of a zip this suite or build-installer-zip.mjs wrote: {name, data, mode}. */
function readZip(bytes) {
  const endAt = bytes.lastIndexOf(Buffer.from([0x50, 0x4b, 0x05, 0x06]));
  assert.ok(endAt >= 0, "end of central directory");
  const count = bytes.readUInt16LE(endAt + 10);
  let at = bytes.readUInt32LE(endAt + 16);
  const out = [];
  for (let i = 0; i < count; i += 1) {
    assert.equal(bytes.readUInt32LE(at), 0x02014b50);
    const method = bytes.readUInt16LE(at + 10);
    const crc = bytes.readUInt32LE(at + 16);
    const packedSize = bytes.readUInt32LE(at + 20);
    const nameLength = bytes.readUInt16LE(at + 28);
    const extraLength = bytes.readUInt16LE(at + 30);
    const commentLength = bytes.readUInt16LE(at + 32);
    const mode = bytes.readUInt32LE(at + 38) >>> 16;
    const localAt = bytes.readUInt32LE(at + 42);
    const name = bytes.subarray(at + 46, at + 46 + nameLength).toString("utf8");
    const dataAt = localAt + 30 + bytes.readUInt16LE(localAt + 26) + bytes.readUInt16LE(localAt + 28);
    const packed = bytes.subarray(dataAt, dataAt + packedSize);
    const data = method === 8 ? zlib.inflateRawSync(packed) : Buffer.from(packed);
    assert.equal(zlib.crc32(data), crc, `crc of ${name}`);
    out.push({ name, data, mode });
    at += 46 + nameLength + extraLength + commentLength;
  }
  return out;
}

function unpackZip(bytes, dest) {
  for (const entry of readZip(bytes)) {
    const target = path.join(dest, ...entry.name.split("/"));
    if (entry.name.endsWith("/")) mkdirSync(target, { recursive: true });
    else {
      mkdirSync(path.dirname(target), { recursive: true });
      writeFileSync(target, entry.data);
    }
  }
}

/** A zip of {name: text|Buffer} with the directories each name needs. */
function zipOf(files) {
  const dirs = new Set();
  for (const name of Object.keys(files)) {
    const parts = name.split("/");
    for (let i = 1; i < parts.length; i += 1) dirs.add(`${parts.slice(0, i).join("/")}/`);
  }
  const entries = [...[...dirs].map((name) => ({ name, data: Buffer.alloc(0), mode: 0o40755 })),
    ...Object.entries(files).map(([name, data]) => ({ name, data: Buffer.from(data), mode: 0o100644 }))];
  return zipBytes(entries.sort((a, b) => (a.name < b.name ? -1 : 1)));
}

// ---------------------------------------------------------------------------
// installer.zip

test("installer.zip holds the engine files, the marker and the stamped version", async () => {
  const tmp = tempDir("ov-installer-zip-");
  try {
    const out = path.join(tmp, "installer.zip");
    const names = await zipTool.buildInstallerZip(out, "20261204-0123456789");
    const entries = readZip(readFileSync(out));
    assert.deepEqual(entries.map((entry) => entry.name), names);

    const files = entries.filter((entry) => !entry.name.endsWith("/"));
    const expected = [`${ZIP_TOP_DIR}/${ENGINE_MARKER}`, ...listEngineFiles().map((rel) => `${ZIP_TOP_DIR}/${rel}`)].sort();
    assert.deepEqual(files.map((entry) => entry.name).sort(), expected);
    assert.ok(files.every((entry) => !/\.test\.mjs$|\/fixtures\/|\/node_modules\//u.test(entry.name)), "no tests or fixtures");
    // Directories come before what they hold, so any unzip can create them in order.
    const seen = new Set();
    for (const entry of entries) {
      const parent = entry.name.replace(/[^/]+\/?$/u, "");
      if (parent) assert.ok(seen.has(parent), `${parent} before ${entry.name}`);
      seen.add(entry.name);
    }

    const byName = new Map(files.map((entry) => [entry.name, entry.data.toString("utf8")]));
    assert.equal(byName.get(`${ZIP_TOP_DIR}/${ENGINE_MARKER}`), markerContent("20261204-0123456789"));
    assert.deepEqual(JSON.parse(byName.get(`${ZIP_TOP_DIR}/${ENGINE_MARKER}`)), {
      schema: 1, name: "openviking-installer", version: "20261204-0123456789", entry: ENTRY,
    });
    const version = byName.get(`${ZIP_TOP_DIR}/memory-plugin-shared/installer/version.mjs`);
    assert.match(version, /^export const INSTALLER_VERSION = "20261204-0123456789";$/mu);
    assert.doesNotMatch(version, /"dev"/u);
    // Everything else is the repository's bytes.
    for (const rel of listEngineFiles()) {
      if (rel === "memory-plugin-shared/installer/version.mjs") continue;
      assert.equal(byName.get(`${ZIP_TOP_DIR}/${rel}`), readFileSync(path.join(engineRoot(), ...rel.split("/")), "utf8"), rel);
    }
    for (const entry of entries) {
      assert.equal(entry.mode, entry.name.endsWith("/") ? 0o40755 : 0o100644, entry.name);
    }

    const again = path.join(tmp, "again.zip");
    await zipTool.buildInstallerZip(again, "20261204-0123456789");
    assert.ok(readFileSync(again).equals(readFileSync(out)), "the same files give the same bytes");

    const unzip = onPath("unzip");
    if (unzip) {
      const tested = await run(unzip, ["-tq", out]);
      assert.equal(tested.code, 0, tested.stdout + tested.stderr);
    }
  } finally {
    rmSync(tmp, { recursive: true, force: true });
  }
});

test("the version stamp refuses odd versions and an unexpected version.mjs", () => {
  const line = 'export const INSTALLER_VERSION = "dev";';
  assert.equal(zipTool.stampVersion(`// x\n${line}\n`, "1.2.3+b_4-x"), '// x\nexport const INSTALLER_VERSION = "1.2.3+b_4-x";\n');
  for (const bad of ["", "1 2", 'a"b', "a;b", "a/b", "v1\n"]) {
    assert.throws(() => zipTool.stampVersion(`${line}\n`, bad), /Refusing to stamp/u, JSON.stringify(bad));
  }
  assert.throws(() => zipTool.stampVersion("export const INSTALLER_VERSION = \"1\";\n", "2"), /found 0/u);
  assert.throws(() => zipTool.stampVersion(`${line}\n${line}\n`, "2"), /found 2/u);
  // The repository copy is the one line the stamp expects.
  assert.doesNotThrow(() => zipTool.stampVersion(readFileSync(path.join(HERE, "version.mjs"), "utf8"), "2"));
});

// A module the engine imports from outside ENGINE_FILES would be missing from
// installer.zip.
test("every module and file the engine loads from beside itself ships in installer.zip", () => {
  const root = engineRoot();
  const shipped = new Set(listEngineFiles(root));
  const specifiers = /(?:\bfrom\s*|\bimport\s*\(\s*|\bimport\s+)(["'])(\.{1,2}\/[^"']+)\1/gu;
  // Files read beside a module: new URL("../x/", import.meta.url).
  const urls = /new URL\(\s*(["'])(\.{1,2}\/[^"']*)\1\s*,\s*import\.meta\.url\s*\)/gu;
  const problems = [];
  for (const rel of shipped) {
    if (!rel.endsWith(".mjs") && !rel.endsWith(".js")) continue;
    const text = readFileSync(path.join(root, ...rel.split("/")), "utf8");
    for (const [pattern, verb] of [[specifiers, "imports"], [urls, "reads"]]) {
      for (const match of text.matchAll(pattern)) {
        const target = path.posix.normalize(path.posix.join(path.posix.dirname(rel), match[2]));
        const full = path.join(root, ...target.split("/"));
        // Specifiers inside generated code (a launcher a host writes) name files
        // that exist only on the user's machine; those are not engine imports.
        if (!existsSync(full)) continue;
        const ok = statSync(full).isDirectory()
          ? [...shipped].some((file) => file.startsWith(`${target.replace(/\/$/u, "")}/`))
            && listDir(full).every((file) => shipped.has(`${target.replace(/\/$/u, "")}/${file}`) || /\.test\.mjs$|(^|\/)(fixtures|node_modules)\//u.test(file))
          : shipped.has(target);
        if (!ok) problems.push(`${rel} ${verb} ${target}`);
      }
    }
  }
  assert.deepEqual(problems, [], "extend ENGINE_FILES in installer/layout.mjs, or read the file from the plugin bundle");
});

function listDir(dir, prefix = "") {
  const out = [];
  for (const entry of readdirSync(dir, { withFileTypes: true })) {
    const rel = `${prefix}${entry.name}`;
    if (entry.isDirectory()) out.push(...listDir(path.join(dir, entry.name), `${rel}/`));
    else out.push(rel);
  }
  return out;
}

test("an unpacked installer.zip loads its entry module outside the repository", async () => {
  const tmp = tempDir("ov-installer-unpacked-");
  try {
    const zip = path.join(tmp, "installer.zip");
    await zipTool.buildInstallerZip(zip, "20261204-0123456789");
    unpackZip(readFileSync(zip), path.join(tmp, "x"));
    const entry = path.join(tmp, "x", ZIP_TOP_DIR, ...ENTRY.split("/"));
    const loaded = await run(process.execPath, [
      "--input-type=module", "-e",
      `const m = await import(${JSON.stringify(pathToFileURL(entry).href)}); if (typeof m.main !== "function") process.exit(3);`,
    ], { cwd: tmp });
    assert.equal(loaded.code, 0, loaded.stderr);
  } finally {
    rmSync(tmp, { recursive: true, force: true });
  }
});

// ---------------------------------------------------------------------------
// install.ps1 as text

test("install.ps1 is ASCII without a BOM", () => {
  const bytes = readFileSync(LAUNCHER);
  const offending = [];
  bytes.toString("latin1").split("\n").forEach((line, i) => {
    if (/[^\t\r\x20-\x7e]/u.test(line)) offending.push(i + 1);
  });
  assert.deepEqual(offending, [], "Windows PowerShell 5.1 misreads UTF-8 served without a charset");
});

test("install.ps1 asks for the Node.js the catalog names for Windows", () => {
  const floor = readFileSync(LAUNCHER, "utf8").match(/\$NodeFloor = \[version\]'([^']+)'/u)?.[1];
  assert.equal(floor, VERSION_FLOORS.node.win32);
  assert.match(readFileSync(LAUNCHER, "utf8"), new RegExp(`Node\\.js ${floor.split(".")[0]} or newer`, "u"));
});

// [Console]::Error encodes in the console code page, so Chinese would print as '?'
// where the display language is Chinese and the system locale is not.
test("install.ps1 writes its errors through the PowerShell host", () => {
  const text = readFileSync(LAUNCHER, "utf8");
  assert.doesNotMatch(text, /\[Console\]::(Error|Out)\./u);
  assert.match(text, /function Write-Err \{[^}]*\$Host\.UI\.WriteErrorLine\(/u);
});

test("install.ps1 knows which engine flags take a value", () => {
  const text = readFileSync(LAUNCHER, "utf8");
  const block = text.match(/\$ValueFlags = @\(([^)]*)\)/u);
  assert.ok(block, "$ValueFlags list");
  const listed = [...block[1].matchAll(/'([^']+)'/gu)].map((m) => m[1]).sort();
  const catalog = FLAGS.filter((flag) => flag.takes === "value").flatMap((flag) => flag.names).sort();
  assert.deepEqual(listed, catalog);
});

// ---------------------------------------------------------------------------
// install.ps1 under PowerShell

// Loads the launcher's functions and top-level settings without running it,
// then runs the test's snippet. Results come back as one JSON line.
function harness(snippet) {
  return `
param([string]$Launcher)
$ErrorActionPreference = 'Stop'
$tokens = $null; $errors = $null
$ast = [System.Management.Automation.Language.Parser]::ParseFile($Launcher, [ref]$tokens, [ref]$errors)
$inner = $ast.Find({ param($a) $a -is [System.Management.Automation.Language.ScriptBlockExpressionAst] }, $true)
foreach ($statement in $inner.ScriptBlock.EndBlock.Statements) {
  if (($statement -is [System.Management.Automation.Language.FunctionDefinitionAst]) -or
      ($statement -is [System.Management.Automation.Language.AssignmentStatementAst])) {
    . ([scriptblock]::Create($statement.Extent.Text))
  }
}
$ErrorActionPreference = 'Stop'
${snippet}
`;
}

async function runHarness(shell, snippet) {
  const tmp = tempDir("ov-ps-harness-");
  try {
    const script = path.join(tmp, "harness.ps1");
    // A BOM so Windows PowerShell 5.1 reads the snippet's non-ASCII as UTF-8.
    writeFileSync(script, `\ufeff${harness(snippet)}`, "utf8");
    const result = await run(shell.file, fileArgs(shell, [LAUNCHER], script));
    assert.equal(result.code, 0, `${shell.name}: ${result.stdout}\n${result.stderr}`);
    const line = result.stdout.trim().split(/\r?\n/u).pop();
    return JSON.parse(line);
  } finally {
    rmSync(tmp, { recursive: true, force: true });
  }
}

for (const shell of SHELLS.length ? SHELLS : [{ name: "PowerShell" }]) {
  const skip = NO_SHELL;

  test(`${shell.name}: install.ps1 parses, with no syntax Windows PowerShell 5.1 lacks`, { skip }, async () => {
    // Under 5.1 the parser itself rejects &&, ||, ?:, ?? and ?. ; under 7 the AST shows them.
    const out = await runHarness(shell, `
$found = @()
if ($PSVersionTable.PSVersion.Major -ge 7) {
  $found = @($ast.FindAll({ param($a)
    ($a -is [System.Management.Automation.Language.PipelineChainAst]) -or
    ($a -is [System.Management.Automation.Language.TernaryExpressionAst]) -or
    (($a -is [System.Management.Automation.Language.BinaryExpressionAst]) -and ($a.Operator -eq 'QuestionQuestion')) -or
    (($a -is [System.Management.Automation.Language.AssignmentStatementAst]) -and ($a.Operator -eq 'QuestionQuestionEquals')) -or
    (($a -is [System.Management.Automation.Language.MemberExpressionAst]) -and $a.NullConditional)
  }, $true) | ForEach-Object { $_.Extent.Text })
}
$exits = @($ast.FindAll({ param($a) ($a -is [System.Management.Automation.Language.ExitStatementAst]) }, $true) | ForEach-Object { $_.Extent.Text })
$joinPath = @($ast.FindAll({ param($a) ($a -is [System.Management.Automation.Language.CommandAst]) -and ($a.GetCommandName() -eq 'Join-Path') }, $true) | ForEach-Object { $_.Extent.Text })
$last = $ast.EndBlock.Statements[$ast.EndBlock.Statements.Count - 1].Extent.Text
ConvertTo-Json -Compress -InputObject @{ errors = @($errors | ForEach-Object { $_.ToString() }); found = $found; exits = $exits; joinPath = $joinPath; last = $last; version = $PSVersionTable.PSVersion.ToString() }
`);
    assert.deepEqual(out.errors, [], `parse errors under ${out.version}`);
    assert.deepEqual(out.found, []);
    // One exit, guarded so that an \`irm | iex\` window stays open.
    assert.deepEqual(out.exits, ["exit $OpenVikingInstallCode"]);
    assert.deepEqual(out.joinPath, []);
    assert.equal(out.last, "return");
  });

  test(`${shell.name}: arguments become a JSON list the engine reads back intact`, { skip }, async () => {
    const out = await runHarness(shell, `
$list = ConvertTo-LauncherArgs @('--yes', '--harness', @('claude', 'codex'), '--api-key', '', 5, $null, '--url', 'https://h/p?a=1&b="q"')
$one = ConvertTo-LauncherArgs @(,@('a', 'b'))
$none = ConvertTo-LauncherArgs $null
# As Invoke-Main builds it, in base64: piped stdout is in the console code page on Windows, which cannot carry the CJK.
function Json($a) { [Convert]::ToBase64String([Text.Encoding]::UTF8.GetBytes((ConvertTo-Json -InputObject ([string[]]$a) -Compress))) }
$tricky = @('', 'a"b', 'c\\d', 'e\\', '\u00e9\u5f20\u4e09', ([string][char]0xD83D + [char]0xDE00), "line1\`nline2", "tab\`t", '{"k":[1]}')
ConvertTo-Json -Compress -InputObject @{
  list = $list; listType = $list.GetType().Name; one = $one; none = @($none).Count; noneType = $none.GetType().Name
  json = (Json $list); tricky = (Json $tricky); empty = (Json @())
}
`);
    assert.deepEqual(out.list, ["--yes", "--harness", "claude,codex", "--api-key", "", "5", "", "--url", 'https://h/p?a=1&b="q"']);
    assert.equal(out.listType, "String[]");
    assert.deepEqual(out.one, ["a,b"]);
    assert.equal(out.none, 0);
    assert.equal(out.noneType, "String[]");
    const json = (text) => JSON.parse(Buffer.from(text, "base64").toString("utf8"));
    assert.deepEqual(json(out.json), out.list);
    assert.deepEqual(json(out.tricky), ["", 'a"b', "c\\d", "e\\", "é张三", "😀", "line1\nline2", "tab\t", '{"k":[1]}']);
    assert.deepEqual(json(out.empty), []);
  });

  test(`${shell.name}: native arguments are quoted the way Windows programs split them`, { skip }, async () => {
    const values = ["plain", "", "with space", 'a"b', "trail\\", "trail space\\", 'q\\"x', "C:\\Program Files\\nodejs\\", "\\\\server\\share", "tab\tx", "张三 O'Doe"];
    const out = await runHarness(shell, `
$values = ConvertFrom-Json -InputObject '${JSON.stringify(values).replace(/'/gu, "''")}'
$quoted = @($values | ForEach-Object { ConvertTo-CommandLineArg $_ })
# In base64: piped stdout is in the console code page on Windows, which cannot carry the CJK.
'{"line":"' + [Convert]::ToBase64String([Text.Encoding]::UTF8.GetBytes(($quoted -join ' '))) + '"}'
`);
    assert.deepEqual(splitWindowsCommandLine(Buffer.from(out.line, "base64").toString("utf8")), values);
  });

  test(`${shell.name}: the launcher's own options and language`, { skip }, async () => {
    const out = await runHarness(shell, `
function Opt($list, $yes, $node) { $o = Get-LauncherOptions $list $yes $node; return @{ lang = $o.Lang; yes = $o.Yes; installNode = $o.InstallNode; help = $o.Help } }
ConvertTo-Json -Compress -Depth 4 -InputObject @{
  plain = (Opt @('--yes', '--install-node', '--lang', 'zh') '' '')
  short = (Opt @('-y') '' '')
  valueNotFlag = (Opt @('--api-key', '-y', '--url', '--install-node') '' '')
  dangling = (Opt @('--lang') '' '')
  envOn = (Opt @() '1' 'yes')
  envOff = (Opt @() '0' '0')
  caseMatters = (Opt @('--YES') '' '')
  help = (Opt @('--help') '' '')
  helpShort = (Opt @('-h', '--install-node') '' '')
  helpAsValue = (Opt @('--api-key', '-h') '' '')
  lang = @(
    (Resolve-LauncherLang 'zh' 'en' 'en-US'), (Resolve-LauncherLang 'en' 'zh_CN' 'zh-CN'), (Resolve-LauncherLang '' 'zh_CN.UTF-8' 'en-US'),
    (Resolve-LauncherLang '' '' 'zh-Hans-CN'), (Resolve-LauncherLang '' '' 'en-GB'), (Resolve-LauncherLang '' 'fr' 'zh-CN'), (Resolve-LauncherLang '' '' '')
  )
}
`);
    assert.deepEqual(out.plain, { lang: "zh", yes: true, installNode: true, help: false });
    assert.deepEqual(out.short, { lang: "", yes: true, installNode: false, help: false });
    assert.deepEqual(out.valueNotFlag, { lang: "", yes: false, installNode: false, help: false });
    assert.deepEqual(out.dangling, { lang: "", yes: false, installNode: false, help: false });
    assert.deepEqual(out.envOn, { lang: "", yes: true, installNode: true, help: false });
    assert.deepEqual(out.envOff, { lang: "", yes: false, installNode: false, help: false });
    assert.deepEqual(out.caseMatters, { lang: "", yes: false, installNode: false, help: false });
    assert.deepEqual(out.help, { lang: "", yes: false, installNode: false, help: true });
    assert.deepEqual(out.helpShort, { lang: "", yes: false, installNode: true, help: true });
    assert.deepEqual(out.helpAsValue, { lang: "", yes: false, installNode: false, help: false });
    assert.deepEqual(out.lang, ["zh", "en", "zh", "zh", "en", "en", "en"]);
  });

  test(`${shell.name}: the Node.js LTS is picked from index.json in the shape either PowerShell parses it into`, { skip }, async () => {
    const index = JSON.stringify([
      { version: "v99.0.0", lts: false, files: ["win-x64-zip"] },
      { version: "v24.1.0", lts: "Krypton", files: ["linux-x64"] },
      { version: "v22.9.0", lts: "Jod", files: ["win-x64-zip", "win-arm64-zip"] },
    ]);
    const one = JSON.stringify([{ version: "v22.9.0", lts: "Jod", files: ["win-arm64-zip"] }]);
    const out = await runHarness(shell, `
$index = '${index}'
$one = '${one}'
$native = @((Select-NodeRelease $index 'x64'), (Select-NodeRelease $index 'arm64'), (Select-NodeRelease $one 'arm64'), (Select-NodeRelease $one 'x64'))
# Windows PowerShell 5.1 emits a top-level array as one object; 7 has -NoEnumerate for that shape.
$whole = $native
if ($PSVersionTable.PSVersion.Major -ge 7) {
  function ConvertFrom-Json { param([string]$InputObject) Microsoft.PowerShell.Utility\\ConvertFrom-Json -InputObject $InputObject -NoEnumerate }
  $whole = @((Select-NodeRelease $index 'x64'), (Select-NodeRelease $index 'arm64'), (Select-NodeRelease $one 'arm64'), (Select-NodeRelease $one 'x64'))
}
ConvertTo-Json -Compress -InputObject @{ native = $native; whole = $whole }
`);
    const expected = ["v22.9.0", "v22.9.0", "v22.9.0", null];
    assert.deepEqual(out.native, expected);
    assert.deepEqual(out.whole, expected);
  });

  test(`${shell.name}: winget's Node.js is looked for in the native Program Files`, { skip }, async () => {
    // A 32-bit PowerShell on 64-bit Windows: ProgramFiles names the (x86) folder, ProgramW6432 the native one.
    const out = await runHarness(shell, `
function PfDir($w6432, $pf) { $env:ProgramW6432 = $w6432; $env:ProgramFiles = $pf; return (Get-ProgramFilesNodeDir) }
ConvertTo-Json -Compress -InputObject @{
  wow64 = (PfDir 'pf-native' 'pf-x86'); x86os = (PfDir '' 'pf-x86'); none = (PfDir '' '')
}
`);
    const sep = IS_WINDOWS ? "\\" : "/";
    assert.deepEqual(out, { wow64: `pf-native${sep}nodejs`, x86os: `pf-x86${sep}nodejs`, none: `C:\\Program Files${sep}nodejs` });
  });

  test(`${shell.name}: the system proxy's bypass list reaches NO_PROXY in the form Node.js and curl read`, { skip }, async () => {
    const out = await runHarness(shell, `
ConvertTo-Json -Compress -InputObject @{
  none = (ConvertTo-NoProxy '')
  list = (ConvertTo-NoProxy '*.corp.example; intranet;<local>;10.*;192.168.1.5;localhost;*.corp.example')
}
`);
    assert.deepEqual(out, {
      none: "localhost,127.0.0.1,::1",
      list: "localhost,127.0.0.1,::1,.corp.example,intranet,192.168.1.5",
    });
  });

  test(`${shell.name}: every message has an English and a Chinese side with the same placeholders`, { skip }, async () => {
    const out = await runHarness(shell, `
$pairs = @($ast.FindAll({ param($a) ($a -is [System.Management.Automation.Language.CommandAst]) -and ($a.GetCommandName() -eq 'T') }, $true) | ForEach-Object {
  $e = $_.CommandElements
  $OvLang = 'zh'; $zh = T $e[1].Value $e[2].Value
  $OvLang = 'en'; $en = T $e[1].Value $e[2].Value
  @{ en = $en; zh = $zh; enRaw = $e[1].GetType().Name; zhRaw = $e[2].GetType().Name }
})
# Through a file so the CJK reaches the test as UTF-8 under any console code page.
$file = [IO.Path]::Combine([IO.Path]::GetTempPath(), 'ov-launcher-messages-' + [guid]::NewGuid().ToString('N') + '.json')
[IO.File]::WriteAllText($file, (ConvertTo-Json -Compress -Depth 4 -InputObject $pairs), (New-Object System.Text.UTF8Encoding $false))
ConvertTo-Json -Compress -InputObject @{ file = $file; count = $pairs.Count }
`);
    const pairs = JSON.parse(readFileSync(out.file, "utf8"));
    rmSync(out.file, { force: true });
    assert.ok(pairs.length >= 15, `found ${pairs.length} messages`);
    for (const pair of pairs) {
      assert.equal(pair.enRaw, "StringConstantExpressionAst");
      assert.equal(pair.zhRaw, "StringConstantExpressionAst");
      assert.match(pair.zh, /\p{Script=Han}/u, pair.en);
      assert.doesNotMatch(pair.zh, /\\u/u, pair.en);
      const placeholders = (text) => [...text.matchAll(/\{\d\}/gu)].map((m) => m[0]).sort();
      assert.deepEqual(placeholders(pair.zh), placeholders(pair.en), pair.en);
      assert.doesNotMatch(pair.en, /memory/iu, "the product noun is context");
    }
  });
}

/** How the C runtime (and Node.js) split a Windows command line into argv. */
function splitWindowsCommandLine(line) {
  const out = [];
  let i = 0;
  while (i < line.length) {
    while (line[i] === " " || line[i] === "\t") i += 1;
    if (i >= line.length) break;
    let arg = "";
    let quoted = false;
    for (; i < line.length; i += 1) {
      const ch = line[i];
      if (ch === "\\") {
        let n = 0;
        while (line[i] === "\\") { n += 1; i += 1; }
        if (line[i] === '"') {
          arg += "\\".repeat(Math.floor(n / 2));
          if (n % 2 === 1) arg += '"';
          else quoted = !quoted;
        } else {
          arg += "\\".repeat(n);
          i -= 1;
        }
      } else if (ch === '"') {
        quoted = !quoted;
      } else if (!quoted && (ch === " " || ch === "\t")) {
        break;
      } else {
        arg += ch;
      }
    }
    out.push(arg);
  }
  return out;
}

// ---------------------------------------------------------------------------
// the whole launcher, against a local download site and a stub engine

// Records what the launcher handed it and exits with STUB_EXIT.
const STUB_ENGINE = `import fs from "node:fs";
const pick = (names) => Object.fromEntries(names.map((n) => [n, process.env[n] ?? null]));
fs.writeFileSync(process.env.STUB_OUT, JSON.stringify({
  argv: process.argv.slice(1),
  json: process.env.OPENVIKING_INSTALL_ARGV ?? null,
  env: pick(["OPENVIKING_DOWNLOAD_BASE", "OPENVIKING_INSTALLER_REEXEC", "OPENVIKING_NODE_SOURCE", "NODE_USE_ENV_PROXY", "HTTPS_PROXY", "PATH"]),
  execPath: process.execPath,
}));
process.exit(Number(process.env.STUB_EXIT || 0));
`;

function stubZip({ name = "openviking-installer" } = {}) {
  return zipOf({
    [`${ZIP_TOP_DIR}/${ENGINE_MARKER}`]: `${JSON.stringify({ schema: 1, name, version: "test", entry: ENTRY })}\n`,
    [`${ZIP_TOP_DIR}/${ENTRY}`]: STUB_ENGINE,
  });
}

/**
 * A temp profile whose path has a space, an apostrophe and CJK, a bin dir
 * with node.exe (a link to this Node on POSIX, where nothing else is named
 * so), and the env a launcher run gets.
 */
function sandbox({ withNode = true } = {}) {
  const root = tempDir("ov-launcher-");
  const home = path.join(root, PROFILE_NAME);
  const bin = path.join(root, "bin");
  const localAppData = path.join(home, "AppData", "Local");
  mkdirSync(bin, { recursive: true });
  mkdirSync(localAppData, { recursive: true });
  mkdirSync(path.join(home, "AppData", "Roaming"), { recursive: true });
  const out = path.join(root, "stub-out.json");
  let pathValue;
  if (IS_WINDOWS) {
    const sys = process.env.SystemRoot || "C:\\Windows";
    const system = [path.join(sys, "System32"), sys, path.join(sys, "System32", "WindowsPowerShell", "v1.0")];
    pathValue = [bin, ...(withNode ? [path.dirname(process.execPath)] : []), ...system].join(";");
  } else {
    if (withNode) symlinkSync(process.execPath, path.join(bin, "node.exe"));
    pathValue = [bin, "/usr/bin", "/bin"].join(":");
  }
  const env = envWith(cleanEnv(), {
    USERPROFILE: home,
    HOME: home,
    LOCALAPPDATA: localAppData,
    APPDATA: path.join(home, "AppData", "Roaming"),
    PATH: pathValue,
    STUB_OUT: out,
    // POSIX: an empty SystemRoot has no tar.exe, so the launcher takes its Expand-Archive path.
    ...(IS_WINDOWS ? {} : { SystemRoot: path.join(root, "no-windows") }),
  });
  return { root, home, bin, env, out, cleanup: () => rmSync(root, { recursive: true, force: true }) };
}

// -ExecutionPolicy Bypass: a runner's policy may refuse an unsigned file (pwsh on Linux ignores it).
function fileArgs(shell, args, script = LAUNCHER) {
  return ["-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-File", script, ...args];
}

function commandArgs(command) {
  return ["-NoProfile", "-NonInteractive", "-Command", command];
}

const readStub = (box) => JSON.parse(readFileSync(box.out, "utf8"));

for (const shell of SHELLS.length ? SHELLS : [{ name: "PowerShell" }]) {
  const skip = NO_SHELL;

  test(`${shell.name}: -File passes every argument through and returns the engine's exit code`, { skip }, async () => {
    const box = sandbox();
    try {
      await withServer({ "/dl/memory-plugin-shared/installer.zip": stubZip() }, async (site) => {
        const env = envWith(box.env, { OPENVIKING_DOWNLOAD_BASE: `${site}/dl`, STUB_EXIT: "7" });
        const url = "https://h.example/p?a=1&b=2";
        const result = await run(shell.file, fileArgs(shell, [
          "--yes", "--harness", "claude,codex", "--api-key", "", "--url", url, "--lang", "zh", "--account", "张三 O'Doe",
        ]), { env });
        assert.equal(result.code, 7, result.stdout + result.stderr);
        const stub = readStub(box);
        assert.deepEqual(stub.argv.slice(1), ["--dist", "tos"]);
        assert.ok(stub.argv[0].endsWith(path.join(ZIP_TOP_DIR, ...ENTRY.split("/"))), stub.argv[0]);
        assert.deepEqual(JSON.parse(stub.json), [
          "--yes", "--harness", "claude,codex", "--api-key", "", "--url", url, "--lang", "zh", "--account", "张三 O'Doe",
        ]);
        assert.equal(stub.env.OPENVIKING_DOWNLOAD_BASE, `${site}/dl`);
        assert.equal(stub.env.OPENVIKING_INSTALLER_REEXEC, "0");
        assert.equal(stub.env.OPENVIKING_NODE_SOURCE, null, "Node.js was already there");
        // The temp directory is gone.
        assert.ok(!existsSync(path.dirname(path.dirname(path.dirname(path.dirname(stub.argv[0]))))), "temp dir removed");
      });
    } finally {
      box.cleanup();
    }
  });

  test(`${shell.name}: the scriptblock form keeps arrays, empty values and quotes`, { skip }, async () => {
    const box = sandbox();
    try {
      await withServer({ "/dl/memory-plugin-shared/installer.zip": stubZip() }, async (site) => {
        const env = envWith(box.env, { OPENVIKING_DOWNLOAD_BASE: `${site}/dl/`, STUB_EXIT: "0" });
        const command = `& ([scriptblock]::Create((Get-Content -Raw -LiteralPath ${psQuote(LAUNCHER)}))) `
          + `--yes --harness claude,codex --api-key '' --url 'https://h.example/a b?q="x"' -y; exit $LASTEXITCODE`;
        const result = await run(shell.file, commandArgs(command), { env });
        assert.equal(result.code, 0, result.stdout + result.stderr);
        const stub = readStub(box);
        assert.deepEqual(JSON.parse(stub.json), [
          "--yes", "--harness", "claude,codex", "--api-key", "", "--url", 'https://h.example/a b?q="x"', "-y",
        ]);
        assert.equal(stub.env.OPENVIKING_DOWNLOAD_BASE, `${site}/dl`, "trailing slash trimmed");
      });
    } finally {
      box.cleanup();
    }
  });

  test(`${shell.name}: irm | iex runs from a web server, leaves the session as it was and sets $LASTEXITCODE`, { skip }, async () => {
    const box = sandbox();
    try {
      const routes = {
        "/dl/memory-plugin-shared/installer.zip": stubZip(),
        "/install.ps1": readFileSync(LAUNCHER),
      };
      await withServer(routes, async (site) => {
        const env = envWith(box.env, { OPENVIKING_DOWNLOAD_BASE: `${site}/dl`, OPENVIKING_YES: "1", STUB_EXIT: "5" });
        const command = [
          "$before = @(Get-Variable).Count",
          "$pathBefore = $env:PATH",
          `irm ${site}/install.ps1 | iex`,
          "$code = $LASTEXITCODE",
          "if ($env:PATH -ne $pathBefore) { $code = 'PATH changed' }",
          "$leaked = @(Get-Variable -Name 'OpenViking*' -ErrorAction SilentlyContinue).Count + @(Get-Command -Name 'Invoke-Main' -ErrorAction SilentlyContinue).Count",
          "$argvLeft = [string]$env:OPENVIKING_INSTALL_ARGV",
          "Write-Output \"code=$code leaked=$leaked argv=[$argvLeft] alive=yes\"",
          "exit 0",
        ].join("; ");
        const result = await run(shell.file, commandArgs(command), { env });
        assert.equal(result.code, 0, result.stdout + result.stderr);
        assert.match(result.stdout, /code=5 leaked=0 argv=\[\] alive=yes/u, "no exit: the session kept running");
        const stub = readStub(box);
        assert.deepEqual(JSON.parse(stub.json), []);

        // The form the header gives for cmd and CI hands the code to the process.
        const ci = await run(shell.file, commandArgs(`irm ${site}/install.ps1 | iex; exit $LASTEXITCODE`), { env });
        assert.equal(ci.code, 5, ci.stdout + ci.stderr);
      });
    } finally {
      box.cleanup();
    }
  });

  test(`${shell.name}: the first download that holds the installer wins; others are reported`, { skip }, async () => {
    const box = sandbox();
    try {
      const routes = {
        "/bad/memory-plugin-shared/installer.zip": stubZip({ name: "something-else" }),
        "/good/memory-plugin-shared/installer.zip": stubZip(),
      };
      await withServer(routes, async (site) => {
        const env = envWith(box.env, {
          OPENVIKING_DOWNLOAD_BASE: `http://127.0.0.1:1/dl ${site}/missing  ${site}/bad ${site}/good`,
          STUB_EXIT: "0",
        });
        const result = await run(shell.file, fileArgs(shell, ["--yes", "--lang", "en"]), { env });
        assert.equal(result.code, 0, result.stdout + result.stderr);
        assert.equal(readStub(box).env.OPENVIKING_DOWNLOAD_BASE, `${site}/good`);
      });
    } finally {
      box.cleanup();
    }
  });

  test(`${shell.name}: no download holding the installer is exit 1 naming every location`, { skip }, async () => {
    const box = sandbox();
    try {
      await withServer({ "/bad/memory-plugin-shared/installer.zip": stubZip({ name: "x" }) }, async (site) => {
        const env = envWith(box.env, { OPENVIKING_DOWNLOAD_BASE: `${site}/bad ${site}/missing`, OPENVIKING_LANG: "en" });
        const result = await run(shell.file, fileArgs(shell, ["--yes"]), { env });
        assert.equal(result.code, 1, result.stdout + result.stderr);
        assert.match(result.stderr, /is not the OpenViking installer/u);
        assert.match(result.stderr, new RegExp(`Could not download the installer from: ${site}/bad ${site}/missing`, "u"));
        assert.ok(!existsSync(box.out), "the engine never ran");
      });
    } finally {
      box.cleanup();
    }
  });

  test(`${shell.name}: without Node.js and without --install-node it explains both ways and returns 1`, { skip }, async () => {
    const box = sandbox({ withNode: false });
    try {
      const env = envWith(box.env, { OPENVIKING_DOWNLOAD_BASE: "http://127.0.0.1:1/dl" });
      const result = await run(shell.file, fileArgs(shell, ["--yes", "--lang", "en"]), { env });
      assert.equal(result.code, 1, result.stdout + result.stderr);
      assert.match(result.stderr, /OpenViking needs Node\.js 22 or newer\./u);
      assert.match(result.stdout, /winget install OpenJS\.NodeJS\.LTS/u);
      assert.match(result.stdout, /--install-node/u);
      assert.ok(!existsSync(path.join(box.home, "AppData", "Local", "OpenViking")), "nothing installed");

      const zh = await run(shell.file, fileArgs(shell, ["--yes", "--lang", "zh"]), { env });
      assert.equal(zh.code, 1);
      assert.match(zh.stdout, /--install-node/u);

      // --help is answered, as install.sh answers it before looking for Node.js.
      for (const args of [["--help", "--lang", "en"], ["-h", "--yes", "--lang", "en"]]) {
        const help = await run(shell.file, fileArgs(shell, args), { env });
        assert.equal(help.code, 0, help.stdout + help.stderr);
        assert.match(help.stdout, /The full option list comes from the installer/u);
        assert.match(help.stdout, /OPENVIKING_INSTALL_NODE/u);
        assert.match(help.stdout, /--install-node/u);
      }
      assert.ok(!existsSync(path.join(box.home, "AppData", "Local", "OpenViking")), "nothing installed");
    } finally {
      box.cleanup();
    }
  });
}

/**
 * A node.exe in `dir` that answers every call with v18.20.0. POSIX: a shell
 * script. Windows: a real console program, built by Windows PowerShell 5.1's
 * Add-Type as the workflow builds its bash.exe tripwire (pwsh 7 cannot build
 * an exe), so PowerShell's Get-Command and its native call treat it as they
 * treat a real old Node.
 */
async function oldNodeExe(dir) {
  const file = path.join(dir, "node.exe");
  if (!IS_WINDOWS) {
    writeFileSync(file, "#!/bin/sh\necho v18.20.0\n", { mode: 0o755 });
    return;
  }
  await buildExe(file, "public static class OldNode { public static int Main(string[] args) { System.Console.WriteLine(\"v18.20.0\"); return 0; } }");
  const answer = await run(file, ["--version"]);
  assert.equal(answer.stdout.trim(), "v18.20.0", answer.stdout + answer.stderr);
}

/** A console program at `file` compiled from C# `source` by Windows PowerShell 5.1's Add-Type. */
async function buildExe(file, source) {
  const winps = SHELLS.find((s) => s.name === "powershell-5.1");
  assert.ok(winps, "Windows PowerShell 5.1 builds the stand-in programs");
  // 5.1 with the module path it computes itself, not pwsh 7's.
  const env = Object.fromEntries(Object.entries(process.env).filter(([name]) => name.toLowerCase() !== "psmodulepath"));
  const built = await run(winps.file, commandArgs("$ErrorActionPreference = 'Stop'; Add-Type -TypeDefinition $env:OV_SOURCE -OutputAssembly $env:OV_OUT -OutputType ConsoleApplication"),
    { env: { ...env, OV_SOURCE: source, OV_OUT: file } });
  assert.equal(built.code, 0, built.stdout + built.stderr);
}

for (const shell of SHELLS.length ? SHELLS : [{ name: "PowerShell" }]) {
  // A node.exe that says v18 comes first on PATH: the engine must still see the
  // one the launcher chose first, since it writes hook commands for PATH's node.
  test(`${shell.name}: the engine runs with the chosen Node.js first on PATH`, { skip: NO_SHELL }, async () => {
    const box = sandbox();
    const old = path.join(box.root, "old-node");
    try {
      mkdirSync(old);
      await oldNodeExe(old);
      // POSIX: the sandbox links this node as bin/node.exe; Windows: its own directory is on PATH.
      const chosen = IS_WINDOWS ? path.dirname(process.execPath) : box.bin;
      await withServer({ "/dl/memory-plugin-shared/installer.zip": stubZip() }, async (site) => {
        const env = envWith(box.env, { OPENVIKING_DOWNLOAD_BASE: `${site}/dl`, STUB_EXIT: "0", PATH: `${old}${path.delimiter}${box.env.PATH}` });
        const result = await run(shell.file, fileArgs(shell, ["--yes"]), { env });
        assert.equal(result.code, 0, result.stdout + result.stderr);
        // Windows compares PATH entries without case.
        const fold = (p) => (IS_WINDOWS ? p.replace(/[\\/]+$/u, "").toLowerCase() : p);
        const entries = readStub(box).env.PATH.split(path.delimiter).map(fold);
        assert.equal(entries[0], fold(chosen), entries.join(path.delimiter));
        // The rest is the PATH as it was (pwsh puts its own directory first), old node and all.
        assert.ok(entries.indexOf(fold(old)) > 0 && entries.indexOf(fold(old)) < entries.lastIndexOf(fold(chosen)), entries.join(path.delimiter));
      });
    } finally {
      box.cleanup();
    }
  });
}

// ---------------------------------------------------------------------------
// Windows only: a Node.js install from a zip site, and a real install

const WINDOWS_ONLY = IS_WINDOWS ? NO_SHELL : "Windows only";

// winget as install.ps1 meets it: logs its argv (OV_WINGET_LOG), exits with
// OV_WINGET_EXIT, and on success copies OV_WINGET_NODE to where the Node.js
// MSI installs, %ProgramW6432%\nodejs\node.exe. C# 5, for 5.1's compiler.
const FAKE_WINGET = `using System; using System.IO;
public static class FakeWinget {
  public static int Main(string[] args) {
    File.AppendAllText(Environment.GetEnvironmentVariable("OV_WINGET_LOG"), String.Join("\\n", args) + "\\n");
    int code = Int32.Parse(Environment.GetEnvironmentVariable("OV_WINGET_EXIT") ?? "0");
    if (code != 0) return code;
    string dir = Path.Combine(Environment.GetEnvironmentVariable("ProgramW6432"), "nodejs");
    Directory.CreateDirectory(dir);
    File.Copy(Environment.GetEnvironmentVariable("OV_WINGET_NODE"), Path.Combine(dir, "node.exe"), true);
    return 0;
  }
}
`;

// A Node.js download site in nodejs.org's layout whose zip holds this very node.exe.
function nodeSite({ corrupt = false } = {}) {
  const arch = process.arch === "arm64" ? "arm64" : "x64";
  const version = "v98.1.0";
  const name = `node-${version}-win-${arch}`;
  // The checksum case never runs it, so a few bytes stand in for node.exe there.
  const zip = zipOf({ [`${name}/node.exe`]: corrupt ? "not node" : readFileSync(process.execPath) });
  const sum = createHashHex(corrupt ? Buffer.from("other") : zip);
  return {
    name,
    routes: {
      "/node/index.json": JSON.stringify([
        { version: "v99.0.0", lts: false, files: [`win-${arch}-zip`] },
        { version, lts: "Test", files: ["linux-x64", `win-${arch}-zip`] },
      ]),
      [`/node/${version}/SHASUMS256.txt`]: `${"0".repeat(64)}  node-${version}.tar.gz\n${sum}  ${name}.zip\n`,
      [`/node/${version}/${name}.zip`]: zip,
    },
  };
}

function createHashHex(data) {
  return createHash("sha256").update(data).digest("hex");
}

// The user PATH in HKCU, saved and put back with its value kind: the zip path writes it.
async function withUserPathRestored(shell, dir, fn) {
  const saved = await readUserPath(shell, dir);
  try {
    return await fn();
  } finally {
    const type = saved.kind === "String" ? "String" : "ExpandString";
    const restored = await run(shell.file, commandArgs(`Set-ItemProperty -Type ${type} -LiteralPath '${USER_ENV_KEY}' -Name Path -Value $env:OV_VALUE`),
      { env: { ...process.env, OV_VALUE: saved.value } });
    assert.equal(restored.code, 0, restored.stdout + restored.stderr);
  }
}

const USER_ENV_KEY = "registry::HKEY_CURRENT_USER\\Environment";
const SEED_ENTRY = "%USERPROFILE%\\ov-seed-bin";

/**
 * The user PATH as HKCU stores it (unexpanded) and its value kind, read
 * through a UTF-8 file: a redirected PowerShell writes stdout in the OEM code
 * page, which would lose the CJK of the sandbox profile.
 */
async function readUserPath(shell, dir) {
  const out = path.join(dir, "user-path.json");
  const script = `$k = Get-Item -LiteralPath '${USER_ENV_KEY}'; `
    + "$v = [string]$k.GetValue('Path', '', 'DoNotExpandEnvironmentNames'); $kind = [string]$k.GetValueKind('Path'); "
    + "[IO.File]::WriteAllText($env:OV_OUT, (ConvertTo-Json -InputObject @{ value = $v; kind = $kind } -Compress), (New-Object Text.UTF8Encoding($false)))";
  const result = await run(shell.file, commandArgs(script), { env: { ...process.env, OV_OUT: out } });
  assert.equal(result.code, 0, result.stdout + result.stderr);
  const read = JSON.parse(readFileSync(out, "utf8").replace(/^\uFEFF/u, ""));
  rmSync(out);
  return { value: read.value, entries: read.value.split(";").filter(Boolean), kind: read.kind };
}

/** Put an entry naming a variable in front of the user PATH, kept unexpanded (REG_EXPAND_SZ). */
async function seedUserPath(shell) {
  const script = `$k = '${USER_ENV_KEY}'; $v = [string]((Get-Item -LiteralPath $k).GetValue('Path', '', 'DoNotExpandEnvironmentNames')); `
    + "Set-ItemProperty -Type ExpandString -LiteralPath $k -Name Path -Value ($env:OV_SEED + ';' + $v)";
  const result = await run(shell.file, commandArgs(script), { env: { ...process.env, OV_SEED: SEED_ENTRY } });
  assert.equal(result.code, 0, result.stdout + result.stderr);
}

const sameDir = (a, b) => a.replace(/[\\/]+$/u, "").toLowerCase() === b.replace(/[\\/]+$/u, "").toLowerCase();

for (const shell of SHELLS.length ? SHELLS : [{ name: "PowerShell" }]) {
  test(`${shell.name}: with --install-node it installs Node.js from the zip site and runs the engine with it`, { skip: WINDOWS_ONLY }, async () => {
    const box = sandbox({ withNode: false });
    const site = nodeSite();
    try {
      await withUserPathRestored(shell, box.root, () => withServer({ ...site.routes, "/dl/memory-plugin-shared/installer.zip": stubZip() }, async (base) => {
        await seedUserPath(shell);
        const env = envWith(box.env, {
          OPENVIKING_DOWNLOAD_BASE: `${base}/dl`, OPENVIKING_NODE_DIST: `${base}/node`, OPENVIKING_NODE_SOURCE: "zip", STUB_EXIT: "0",
        });
        const result = await run(shell.file, fileArgs(shell, ["--yes", "--install-node", "--lang", "en"]), { env });
        assert.equal(result.code, 0, result.stdout + result.stderr);
        const installed = path.join(box.home, "AppData", "Local", "OpenViking", "node", "node.exe");
        assert.ok(existsSync(installed), "node.exe in %LOCALAPPDATA%\\OpenViking\\node");
        const stub = readStub(box);
        assert.equal(stub.execPath.toLowerCase(), installed.toLowerCase());
        assert.equal(stub.env.OPENVIKING_NODE_SOURCE, "zip");
        assert.deepEqual(JSON.parse(stub.json), ["--yes", "--install-node", "--lang", "en"]);
        assert.match(result.stdout, /v98\.1\.0/u);

        // Every bare `node` a registration names resolves through this entry in
        // windows and agents started later: first in the user PATH, which stays
        // REG_EXPAND_SZ with the entries naming variables left unexpanded.
        const userPath = await readUserPath(shell, box.root);
        assert.equal(userPath.kind, "ExpandString");
        assert.ok(sameDir(userPath.entries[0], path.dirname(installed)), userPath.entries.join(";"));
        assert.equal(userPath.entries[1], SEED_ENTRY, userPath.entries.join(";"));

        // The next run finds it there, PATH or not, and leaves the user PATH alone.
        rmSync(box.out);
        const again = await run(shell.file, fileArgs(shell, ["--yes"]), { env: envWith(env, { OPENVIKING_NODE_DIST: "http://127.0.0.1:1/node" }) });
        assert.equal(again.code, 0, again.stdout + again.stderr);
        assert.equal(readStub(box).env.OPENVIKING_NODE_SOURCE, null);
        assert.deepEqual((await readUserPath(shell, box.root)).entries, userPath.entries);
      }));
    } finally {
      box.cleanup();
    }
  });

  // An elevated session (the default for this choice; the runner is one)
  // installs Node.js with winget. A stand-in winget.exe first on PATH logs its
  // argv and puts node.exe where the MSI would, under a ProgramW6432 of our own.
  test(`${shell.name}: an elevated --install-node uses winget, and the zip when winget fails`, { skip: WINDOWS_ONLY }, async () => {
    const box = sandbox({ withNode: false });
    const site = nodeSite();
    const programFiles = path.join(box.root, "Program Files");
    const wingetLog = path.join(box.root, "winget.log");
    try {
      await buildExe(path.join(box.bin, "winget.exe"), FAKE_WINGET);
      const elevated = await run(shell.file, commandArgs(
        "([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)"));
      const isElevated = elevated.stdout.trim() === "True";
      // GitHub's Windows runners are elevated, so CI proves the default choice, not only the named one.
      if (process.env.GITHUB_ACTIONS === "true") assert.ok(isElevated, `the runner is not elevated: ${elevated.stdout}${elevated.stderr}`);
      await withUserPathRestored(shell, box.root, () => withServer({ ...site.routes, "/dl/memory-plugin-shared/installer.zip": stubZip() }, async (base) => {
        const env = envWith(box.env, {
          OPENVIKING_DOWNLOAD_BASE: `${base}/dl`, OPENVIKING_NODE_DIST: `${base}/node`, STUB_EXIT: "0",
          // Not elevated (a developer's machine): ask for winget by name.
          OPENVIKING_NODE_SOURCE: isElevated ? undefined : "winget",
          ProgramW6432: programFiles, OV_WINGET_LOG: wingetLog, OV_WINGET_NODE: process.execPath, OV_WINGET_EXIT: "0",
        });
        const result = await run(shell.file, fileArgs(shell, ["--yes", "--install-node", "--lang", "en"]), { env });
        assert.equal(result.code, 0, result.stdout + result.stderr);
        assert.deepEqual(readFileSync(wingetLog, "utf8").split(/\r?\n/u).filter(Boolean),
          ["install", "--id", "OpenJS.NodeJS.LTS", "--exact", "--source", "winget", "--silent", "--accept-source-agreements", "--accept-package-agreements"]);
        const wingetNode = path.join(programFiles, "nodejs", "node.exe");
        const stub = readStub(box);
        assert.equal(stub.execPath.toLowerCase(), wingetNode.toLowerCase());
        assert.equal(stub.env.OPENVIKING_NODE_SOURCE, "winget");
        // The MSI puts npm's global bin in the user PATH, which this session
        // does not see: the installer looks for `ov` there.
        const entries = stub.env.PATH.split(";").filter(Boolean);
        assert.ok(entries.some((entry) => sameDir(entry, path.join(box.home, "AppData", "Roaming", "npm"))), entries.join(";"));
        assert.ok(!existsSync(path.join(box.home, "AppData", "Local", "OpenViking", "node")), "no zip install beside winget's");

        // winget exits non-zero: a warning, then the zip.
        rmSync(box.out);
        rmSync(path.join(programFiles, "nodejs"), { recursive: true, force: true });
        const fallback = await run(shell.file, fileArgs(shell, ["--yes", "--install-node", "--lang", "en"]), { env: envWith(env, { OV_WINGET_EXIT: "1" }) });
        assert.equal(fallback.code, 0, fallback.stdout + fallback.stderr);
        assert.match(fallback.stdout, /winget did not finish \(exit code 1\); installing Node\.js from the nodejs\.org zip instead/u);
        const zipNode = path.join(box.home, "AppData", "Local", "OpenViking", "node", "node.exe");
        const zipStub = readStub(box);
        assert.equal(zipStub.execPath.toLowerCase(), zipNode.toLowerCase());
        assert.equal(zipStub.env.OPENVIKING_NODE_SOURCE, "zip");
      }));
    } finally {
      box.cleanup();
    }
  });

  // Runs on POSIX too: the checksum refusal comes before anything Windows-only.
  test(`${shell.name}: a Node.js zip that fails its checksum is not installed`, { skip: NO_SHELL }, async () => {
    const box = sandbox({ withNode: false });
    const site = nodeSite({ corrupt: true });
    try {
      await withServer(site.routes, async (base) => {
        const env = envWith(box.env, {
          OPENVIKING_NODE_DIST: `${base}/node`, OPENVIKING_NODE_SOURCE: "zip", OPENVIKING_INSTALL_NODE: "1", OPENVIKING_LANG: "en",
          // Read only when the registry is not there to say (POSIX).
          ...(IS_WINDOWS ? {} : { PROCESSOR_ARCHITECTURE: process.arch === "arm64" ? "ARM64" : "AMD64" }),
        });
        const result = await run(shell.file, fileArgs(shell, ["--yes"]), { env });
        assert.equal(result.code, 1, result.stdout + result.stderr);
        assert.match(result.stderr, /SHA-256/u);
        assert.ok(!existsSync(path.join(box.home, "AppData", "Local", "OpenViking", "node")), "nothing installed");
      });
    } finally {
      box.cleanup();
    }
  });

  // The real engine: needs the staged plugin bundle (testing/staged-bundle.mjs;
  // CI stages it beforehand, with Git Bash, and names it in
  // OPENVIKING_TEST_BUNDLE_DIR) and the fake agent CLIs (testing/fake-cli.mjs).
  test(`${shell.name}: a real install and uninstall through the launcher writes BOM-free JSON and cleans up`, { skip: WINDOWS_ONLY }, async (t) => {
    let staged;
    let fakes;
    try {
      staged = await import(pathToFileURL(path.join(SHARED, "testing", "staged-bundle.mjs")).href);
      fakes = await import(pathToFileURL(path.join(SHARED, "testing", "fake-cli.mjs")).href);
    } catch (error) {
      t.skip(`test helpers missing: ${error.message}`);
      return;
    }
    const bundle = await staged.stagedBundle();
    const box = sandbox();
    try {
      const zip = path.join(box.root, "installer.zip");
      await zipTool.buildInstallerZip(zip, "20261204-test");
      fakes.installFakeCli(box.bin, "claude", fakes.FAKES.claude());
      const log = path.join(box.root, "cli-log.jsonl");
      const { withMockOpenViking, writeJson } = await import(pathToFileURL(path.join(SHARED, "testing", "support.mjs")).href);
      await withMockOpenViking((req, res) => writeJson(res, { status: "ok", result: {} }), async (server) => {
        // One site, as the docs hosts serve it: the engine zip and the staged release beside it.
        await withServer({ "/dl/memory-plugin-shared/installer.zip": () => readFileSync(zip) }, async (site) => {
          const env = envWith(box.env, {
            OPENVIKING_DOWNLOAD_BASE: `${site}/dl`,
            OPENVIKING_SKIP_VERSION_CHECK: "1",
            OPENVIKING_FAKE_CLI_LOG: log,
            OPENVIKING_FAKE_CLI_STATE: path.join(box.root, "cli-state"),
          });
          const install = await run(shell.file, fileArgs(shell, ["--yes", "--harness", "claude,cursor", "--url", server, "--api-key", ""]), { env });
          assert.equal(install.code, 0, install.stdout + install.stderr);
          const written = jsonFilesUnder(box.home);
          assert.ok(written.length > 0, "the install wrote JSON");
          for (const file of written) {
            const bytes = readFileSync(file);
            assert.ok(!(bytes[0] === 0xef && bytes[1] === 0xbb && bytes[2] === 0xbf), `${file} has a BOM`);
            if (!file.endsWith(".jsonl")) assert.doesNotThrow(() => JSON.parse(bytes.toString("utf8")), file);
          }
          assert.ok(fakes.readCliLog(log).some((call) => call.cli === "claude" && call.argv[0] === "plugin"), "claude plugin commands ran");
          const cursorHooks = path.join(box.home, ".cursor", "hooks.json");
          assert.match(readFileSync(cursorHooks, "utf8"), /scripts\/hook\.mjs/u);

          const uninstall = await run(shell.file, fileArgs(shell, ["--uninstall", "--yes", "--harness", "cursor"]), { env });
          assert.equal(uninstall.code, 0, uninstall.stdout + uninstall.stderr);
          if (existsSync(cursorHooks)) assert.doesNotMatch(readFileSync(cursorHooks, "utf8"), /openviking|scripts\/hook\.mjs/iu);
          assert.ok(!existsSync(path.join(box.home, ".openviking", "agent-integrations", "cursor")), "cursor integration removed");
        }, { files: fileURLToPath(bundle.base) });
      });
    } finally {
      box.cleanup();
    }
  });
}

function jsonFilesUnder(dir) {
  const out = [];
  const visit = (current) => {
    let names = [];
    try { names = readdirSync(current, { withFileTypes: true }); } catch { return; }
    for (const entry of names) {
      const full = path.join(current, entry.name);
      if (entry.isDirectory()) {
        if (entry.name === "node_modules" || entry.name === "memory-plugin-marketplace") continue;
        visit(full);
      } else if (/\.jsonl?$/u.test(entry.name)) {
        out.push(full);
      }
    }
  };
  visit(dir);
  return out;
}
