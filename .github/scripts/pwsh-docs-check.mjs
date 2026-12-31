// Runs every powershell block of the onboarding runbooks in Windows PowerShell 5.1
// and PowerShell 7, each block in a fresh process. The blocks are extracted from
// the md files; only the placeholders are replaced.
import { spawn, spawnSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";

const DOCS = path.resolve("docs/images/agents");
const TEMP = process.env.TEMP;
const HOME = os.homedir();
const DAY = 86400_000;
const SHELLS = ["powershell", "pwsh"];
const FILES = { "onboarding.md": 8, "onboarding-team.md": 8, "onboarding-other-hosts.md": 1 };
let failures = 0;
const summary = [];
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const tmp = (name) => path.join(TEMP, name);
const rm = (name) => fs.rmSync(tmp(name), { force: true });

function check(ok, label) {
  console.log(`  ${ok ? "PASS" : "FAIL"} ${label}`);
  if (!ok) { failures++; console.log(`::error::${label}`); }
  return ok;
}

/** Resolves on `close`, i.e. when the shell exited AND nothing holds its output pipes. */
function run(shell, command, policy = "RemoteSigned", extra = {}) {
  // The runner's console is UTF-8 and the blocks change it; a Chinese Windows starts with code page 936.
  spawnSync("cmd", ["/c", "chcp 936 >nul"], { stdio: "inherit" });
  return new Promise((resolve) => {
    const started = Date.now();
    const args = ["-NoProfile", ...(policy ? ["-ExecutionPolicy", policy] : []), "-Command", command];
    const child = spawn(shell, args, { stdio: ["ignore", "pipe", "pipe"], env: { ...process.env, ...extra } });
    const out = [], err = [];
    child.stdout.on("data", (d) => out.push(d));
    child.stderr.on("data", (d) => err.push(d));
    const timer = setTimeout(() => child.kill(), 180_000);
    child.on("close", (code) => {
      clearTimeout(timer);
      const stdout = Buffer.concat(out).toString("utf8"), stderr = Buffer.concat(err).toString("utf8");
      console.log(`  exit ${code} after ${Date.now() - started} ms`);
      for (const [n, t] of [["stdout", stdout], ["stderr", stderr]]) {
        if (t.trim()) console.log(t.trimEnd().split(/\r?\n/).map((l) => `  ${n}| ${l}`).join("\n"));
      }
      resolve({ code, stdout, stderr, all: stdout + stderr, ms: Date.now() - started });
    });
  });
}

// ---- fixtures (all made up) ----
const PROJECT = path.join(HOME, "ov docs check", "示例项目");
const DOC = path.join(PROJECT, "docs", "年度 方案.md");
fs.rmSync(path.dirname(PROJECT), { recursive: true, force: true });
function put(file, bytes, ageDays = 1) {
  fs.mkdirSync(path.dirname(file), { recursive: true });
  fs.writeFileSync(file, bytes);
  const t = new Date(Date.now() - ageDays * DAY);
  fs.utimesSync(file, t, t);
}
put(DOC, "# 示例\n".repeat(300));
put(path.join(PROJECT, "report.pdf"), Buffer.alloc(5000));
put(path.join(PROJECT, "[draft] notes.txt"), "x");
put(path.join(PROJECT, ".notes", "a.html"), Buffer.alloc(1024));
put(path.join(PROJECT, "assets.zip"), Buffer.alloc(15 * 1024 * 1024));
put(path.join(PROJECT, "big.pptx"), Buffer.alloc(21 * 1024 * 1024));
put(path.join(PROJECT, "old.md"), "old", 20);
put(path.join(PROJECT, "main.js"), "1");
for (const d of ["node_modules/x", ".git", "dist", "sub/build"]) put(path.join(PROJECT, d, "readme.md"), "no");
const expectedDocs = (team) => new Map([
  [DOC, Math.ceil(fs.statSync(DOC).size / 1024)],
  [path.join(PROJECT, "report.pdf"), 5],
  [path.join(PROJECT, "[draft] notes.txt"), 1],
  [path.join(PROJECT, ".notes", "a.html"), 1],
  [path.join(PROJECT, "assets.zip"), 15360],
  ...(team ? [] : [[path.join(PROJECT, "big.pptx"), 21504]]),
]);
fs.mkdirSync(path.join(HOME, ".openviking"), { recursive: true });
// Port 9 has no listener: every server call must end in a connection error.
fs.writeFileSync(path.join(HOME, ".openviking", "ovcli.conf"), JSON.stringify({ url: "http://127.0.0.1:9", api_key: "made-up" }));
const SID = "11111111-2222-4333-8444-555555555555";
const at = (m) => new Date(Date.now() - DAY + m * 1000).toISOString();
put(path.join(HOME, ".claude", "projects", "C--example", `${SID}.jsonl`), [
  { type: "user", uuid: "a", sessionId: SID, cwd: PROJECT, timestamp: at(0), message: { role: "user", content: "帮我写示例方案" } },
  { type: "assistant", uuid: "b", parentUuid: "a", sessionId: SID, cwd: PROJECT, timestamp: at(5), message: { role: "assistant", content: [{ type: "text", text: "好的，这是示例方案。" }] } },
].map((l) => JSON.stringify(l)).join("\n") + "\n");
const putMemory = () => fs.writeFileSync(tmp("ov-agent-memory.jsonl"), JSON.stringify({
  id: "agent-memory-claude-CLAUDE-20260101", messages: [{ role: "user", text: "我喜欢简短的结论。", created_at: at(0) }] }) + "\n");

const SUBST = [
  ["<claude|codex>", "claude"], ["<tmp>", TEMP], ["<user_id>", "alice"],
  ["<项目目录>", PROJECT], ["<project directory>", PROJECT], ["<文档路径>", DOC], ["<document path>", DOC],
  ["<项目名>", "示例项目"], ["<project>", "示例项目"], ["<我的文件夹>", "小例(alice)"], ["<my folder>", "Al(alice)"],
  ["<值>", "claude"], ["<value>", "claude"], ["<服务地址>", "http://127.0.0.1:9"], ["<server URL>", "http://127.0.0.1:9"],
  ["<用户的 key>", "made-up"], ["<the user's key>", "made-up"],
];
function blocks(lang, file) {
  const text = fs.readFileSync(path.join(DOCS, lang, file), "utf8").replace(/\r\n/g, "\n");
  return [...text.matchAll(/^( *)```powershell\n([\s\S]*?)^ *```$/gm)].map(([, indent, body]) => {
    let code = body.split("\n").map((l) => (l.startsWith(indent) ? l.slice(indent.length) : l)).join("\n").trim();
    for (const [from, to] of SUBST) code = code.replaceAll(from, to);
    if (/<[^<>\n]+>/.test(code)) check(false, `${lang}/${file}: placeholder left in: ${code}`);
    return code;
  });
}
/** The bash blocks documented as identical in PowerShell: no powershell block follows them. */
function sameBlocks(lang, file) {
  const text = fs.readFileSync(path.join(DOCS, lang, file), "utf8").replace(/\r\n/g, "\n");
  return [...text.matchAll(/^( *)```(?:bash|sh)\n([\s\S]*?)^ *```\n(\n[^\n]+\n\n *```powershell)?/gm)].filter((m) => !m[3]).map(([, , body]) => {
    let code = body.split("\n").map((l) => l.trim()).join("\n").trim();
    // Unquoted in the team runbook: the agent quotes a path with spaces, in bash as in PowerShell.
    code = code.replace(/add-resource <(文档路径|document path)>/, `add-resource "${DOC}"`);
    for (const [from, to] of [...SUBST, ["<目录>", "x"], ["<folder>", "x"], ["<directory>", "x"], ["<记忆的 URI>", "viking://user/alice/memories/x.md"], ["<memory URI>", "viking://user/alice/memories/x.md"], ["<项目名或他的工作>", "示例"], ["<project name or their work>", "demo"]]) code = code.replaceAll(from, to);
    if (/<[^<>\n]+>/.test(code)) check(false, `${lang}/${file}: placeholder left in: ${code}`);
    return code;
  });
}
function kindOf(code) {
  if (code.includes("openviking.ai/install.ps1")) return "install";
  if (code.includes("Invoke-WebRequest")) return "download";
  if (code.includes("Get-ChildItem")) return "search";
  if (code.includes("ov-onboarding-import done")) return "job";
  if (code.startsWith("Start-Process")) return "starter";
  if (code.includes("--input")) return "memory-import";
  if (code.startsWith("node ")) return "session-import";
  if (code.startsWith("ov write")) return "write";
  return "unknown";
}
// Anything that means PowerShell, node or the CLI did not get what the doc meant to pass.
const BAD = /ParserError|ParseException|not recognized|CommandNotFound|Cannot find module|MODULE_NOT_FOUND|does not exist|No such file|cannot find the (file|path)|Unexpected argument|unknown option|SyntaxError|PSSecurityException|FullyQualifiedErrorId/i;
const CONN = /could not reach the server|Connection Error|Could not reach OpenViking/i;

async function runBlock(shell, kind, code, team) {
  if (kind === "download") {
    rm("ov-import-history.mjs");
    const r = await run(shell, code, "Restricted");
    const f = tmp("ov-import-history.mjs");
    const size = fs.existsSync(f) ? fs.statSync(f).size : 0;
    check(size > 10_000, `ov-import-history.mjs downloaded (${size} bytes)`);
    check(!BAD.test(r.all), "no PowerShell/node/argument error");
    if (code.includes("--dry-run")) check(r.stdout.includes(SID), "node ran the script and listed the fixture session");
  } else if (kind === "search") {
    const r = await run(shell, code, "Restricted");
    const got = new Map(r.stdout.split(/\r?\n/).filter(Boolean).map((l) => { const m = l.match(/^(\d+) (.+)$/); return m ? [m[2], +m[1]] : [l, NaN]; }));
    const want = expectedDocs(team);
    check(got.size === want.size && [...want].every(([p, kb]) => got.get(p) === kb), `exactly the ${want.size} expected files with their KB sizes`);
    check(!r.stderr.trim(), "no error output");
  } else if (kind === "session-import" || kind === "memory-import") {
    putMemory();
    const r = await run(shell, code, "Restricted");
    check(CONN.test(r.all) && !BAD.test(r.all), "reached the connection step (no server here), no other error");
  } else if (kind === "write") {
    fs.writeFileSync(tmp("ov-progress.md"), "示例项目 进展\n");
    const r = await run(shell, code);
    const n = code.split("\n").length;
    check((r.all.match(/Connection Error/g) || []).length === n && !BAD.test(r.all), `${n} command(s) reached the connection step, no other error`);
  } else if (kind === "job") {
    fs.writeFileSync(tmp("ov-onboarding-import.ps1"), code + "\n"); // UTF-8, no BOM: what an agent writes
    check(true, "written to ov-onboarding-import.ps1 (UTF-8, no BOM); the starter runs it");
  } else if (kind === "starter") {
    rm("ov-onboarding-import.log");
    putMemory();
    const job = fs.readFileSync(tmp("ov-onboarding-import.ps1"), "utf8");
    const log = () => (fs.existsSync(tmp("ov-onboarding-import.log")) ? fs.readFileSync(tmp("ov-onboarding-import.log"), "utf8") : "");
    const r = await run(shell, code, "Restricted");
    const atExit = log();
    check(r.code === 0 && !r.all.trim(), "starter exits 0 without output");
    check(r.ms < 10_000 && !atExit.includes("import done"), `starting shell had exited (${r.ms} ms) before the job finished`);
    for (let i = 0; i < 60 && !log().includes("ov-onboarding-import done"); i++) await sleep(1000);
    const text = log();
    console.log(text.trimEnd().split(/\r?\n/).map((l) => `  log| ${l}`).join("\n"));
    const labels = [...job.matchAll(/"\[exit \$LASTEXITCODE\] (.+?)"/g)].map((m) => m[1]);
    const lines = text.split(/\r?\n/);
    check(labels.length === (team ? 4 : 3), `${labels.length} labelled commands`);
    let from = 0;
    for (const label of labels) {
      const i = lines.findIndex((l, n) => n >= from && /^\[exit \d+\] /.test(l) && l.endsWith(`] ${label}`));
      check(i >= 0, `log has "[exit N] ${label}" in order: ${lines[i]}`);
      from = i + 1;
    }
    check(text.trimEnd().endsWith("ov-onboarding-import done"), "done line is last");
    check(!text.includes("\ufffd") && !text.includes("\0"), "log is valid UTF-8");
    check(!BAD.test(text), "no PowerShell/path/argument error in the log");
    check((text.match(/Connection Error/g) || []).length === labels.length - 2 && /could not reach the server/.test(text), "every command got to the connection step");
    check(!fs.existsSync(tmp("ov-agent-memory.jsonl")), "temporary JSONL removed");
  } else check(false, `unknown block kind: ${code}`);
}

console.log("::group::environment");
for (const s of SHELLS) await run(s, '"$($PSVersionTable.PSVersion) $($PSVersionTable.PSEdition)"; "TEMP=$env:TEMP"; "OutputEncoding=" + [Console]::OutputEncoding.WebName; Get-ExecutionPolicy -List | Out-String; (Get-Command ov -All).Source; Get-UICulture | Out-String', null);
await run("powershell", "ov language en; ov --version");
console.log("::endgroup::");

await run("powershell", '"OutputEncoding=" + [Console]::OutputEncoding.WebName');

const shape = {};
for (const file of Object.keys(FILES)) for (const lang of ["zh", "en"]) {
  const list = blocks(lang, file);
  const kinds = list.map(kindOf).join(",");
  console.log(`\n### ${lang}/${file}: ${kinds}`);
  for (const code of sameBlocks(lang, file)) for (const shell of SHELLS) {
    const label = `${shell} ${lang}/${file} no-twin bash block: ${code.split("\n")[0].slice(0, 40)}`;
    const before = failures;
    console.log(`::group::${label}`);
    console.log(code.replace(/^/gm, "  > "));
    fs.writeFileSync(tmp("ov-sessions.jsonl"), JSON.stringify({ id: "s1", cwd: process.cwd(), messages: [{ role: "user", text: "示例", created_at: at(0) }] }) + "\n");
    const r = await run(shell, code);
    if (code.startsWith("node ")) check(r.code === 0 && r.stdout.includes('"sessions": 1') && !BAD.test(r.all), "dry run listed the session of $PWD");
    else {
      const n = code.split("\n").length;
      check((r.all.match(/Connection Error/g) || []).length === n && !BAD.test(r.all), "every command reached the connection step");
      console.log("  -- the same with ov.cmd under the Restricted policy (troubleshooting row)");
      const c = await run(shell, code.replace(/^ov /gm, "ov.cmd "), "Restricted");
      check((c.all.match(/Connection Error/g) || []).length === n && !BAD.test(c.all), "ov.cmd: every command reached the connection step");
      if (code.includes(DOC)) check(c.all.includes(`add-resource ${DOC} `), "ov.cmd: the document path arrived intact");
    }
    console.log("::endgroup::");
    summary.push(`${failures === before ? "ok  " : "FAIL"} ${label}`);
  }
  check(list.length === FILES[file], `${FILES[file]} powershell blocks`);
  check((shape[file] ??= kinds) === kinds, "zh and en have the same blocks in the same order");
  for (const shell of SHELLS) for (const code of list) {
    const kind = kindOf(code);
    const label = `${shell} ${lang}/${file} ${kind}`;
    const before = failures;
    console.log(`::group::${label}`);
    console.log(code.split("\n").map((l) => `  > ${l}`).join("\n"));
    // Not run: it was in the doc before and installs plugins; only parsed.
    if (kind === "install") {
      const r = await run(shell, `$null = [scriptblock]::Create(@'\n${code}\n'@); 'parsed'`);
      check(r.stdout.trim() === "parsed" && !r.stderr.trim(), "existing block, parse check only");
    } else await runBlock(shell, kind, code, file.includes("team"));
    console.log("::endgroup::");
    summary.push(`${failures === before ? "ok  " : "FAIL"} ${label}`);
  }
}

console.log("\n### probes (reported, not asserted)");
const search = blocks("zh", "onboarding.md").find((c) => kindOf(c) === "search");
for (const s of SHELLS) {
  console.log(`-- ${s}: document search without the OutputEncoding line`);
  await run(s, search.split("\n").slice(1).join("\n"));
  console.log(`-- ${s}: Restricted, ov --version`);
  await run(s, "ov --version", "Restricted");
  console.log(`-- ${s}: Restricted, ov.cmd --version`);
  await run(s, "ov.cmd --version", "Restricted");
  console.log(`-- ${s}: Restricted, npm --version / npm.cmd --version`);
  await run(s, "npm --version", "Restricted");
  await run(s, "npm.cmd --version", "Restricted");
  console.log(`-- ${s}: Restricted, zh-CN UI culture, ov --version`);
  await run(s, "[Console]::OutputEncoding = [Text.Encoding]::UTF8; [Threading.Thread]::CurrentThread.CurrentUICulture = 'zh-CN'; ov --version", "Restricted");
}

console.log(`\n### summary\n${summary.join("\n")}\nfailures: ${failures}`);
process.exit(failures ? 1 : 0);
