#!/usr/bin/env node
/**
 * Real-agent smoke driver: node run-host.mjs <host>
 *
 * Installs the real agent CLI described by cases/<host>.mjs, installs the
 * OpenViking plugin into it with the real launcher (install.ps1, or the engine
 * directly where no PowerShell exists), runs one headless turn against the mock
 * model, and checks from the mock OpenViking's request log that our hooks ran.
 * Then uninstalls and checks the agent still runs a turn, without our hooks.
 *
 * Environment (all optional):
 *   OVSMOKE_ROOT       work directory (default <RUNNER_TEMP|tmp>/ovsmoke-<host>)
 *   OVSMOKE_ARTIFACTS  where logs and copies of written files go (default <root>/artifacts)
 *   OVSMOKE_PS         Windows: "5.1" (powershell.exe, default) or "7" (pwsh) starts install.ps1
 *   OVSMOKE_PWSH       elsewhere: a pwsh to start install.ps1 with (else the engine runs directly)
 *   OVSMOKE_GIT        "hidden" | "present": what the workflow set up, for the report only
 *   OPENVIKING_TEST_BUNDLE_DIR  a staged plugin bundle (testing/staged-bundle.mjs) to reuse
 *
 * Exit code 0 when every check passed. The report is printed and written to
 * <artifacts>/report.json.
 */

import { copyFileSync, existsSync, mkdirSync, readFileSync, readdirSync, rmSync, statSync, symlinkSync, writeFileSync } from "node:fs";
import { createServer } from "node:http";
import os from "node:os";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

import { IS_WINDOWS, envWith, getEnv, readJsonl, run, sleep, waitFor, which } from "./lib.mjs";
import { RECALL_MARKER, startMockOpenViking } from "./mock-openviking.mjs";
import { REPLY_TEXT, startMockModel } from "./mock-model.mjs";

const HERE = path.dirname(fileURLToPath(import.meta.url));
const REPO = path.resolve(HERE, "..", "..", "..");
const SHARED = path.join(REPO, "examples", "memory-plugin-shared");
const LAUNCHER = path.join(SHARED, "install.ps1");
const ENGINE = path.join(SHARED, "installer", "install.mjs");

// A profile name with a space, an apostrophe and CJK, as the installer tests use.
const PROFILE_NAME = "Jane O'Doe 张三";
const WORKDIR_NAME = "项目 work";
const PROMPT_CJK = "请记住：我最喜欢的茶是西湖龙井，周末常去杭州。";
const DUMMY_OV_KEY = "ovsmoke-dummy-api-key";

// ---------------------------------------------------------------------------

const hostId = process.argv[2];
if (!hostId) {
  process.stderr.write("usage: node run-host.mjs <host>\n");
  process.exit(2);
}
const caseFile = path.join(HERE, "cases", `${hostId}.mjs`);
if (!existsSync(caseFile)) {
  process.stderr.write(`no case file ${caseFile}\n`);
  process.exit(2);
}
const hostCase = (await import(pathToFileURL(caseFile).href)).default;

const root = path.resolve(process.env.OVSMOKE_ROOT || path.join(process.env.RUNNER_TEMP || os.tmpdir(), `ovsmoke-${hostId}`));
const artifacts = path.resolve(process.env.OVSMOKE_ARTIFACTS || path.join(root, "artifacts"));
rmSync(root, { recursive: true, force: true, maxRetries: 5 });
mkdirSync(artifacts, { recursive: true });
const profile = path.join(root, PROFILE_NAME);
const workdir = path.join(profile, WORKDIR_NAME);
const toolsDir = path.join(root, "tools");
for (const dir of [workdir, toolsDir, path.join(profile, "AppData", "Local"), path.join(profile, "AppData", "Roaming")]) mkdirSync(dir, { recursive: true });

const files = {
  ovLog: path.join(artifacts, "openviking-requests.jsonl"),
  modelLog: path.join(artifacts, "model-requests.jsonl"),
  hookDebug: path.join(artifacts, "hook-debug.jsonl"),
  probe: path.join(artifacts, "hook-probe.jsonl"),
  console: path.join(artifacts, "console.log"),
};

const report = {
  host: hostId,
  platform: `${process.platform}-${process.arch}`,
  node: process.version,
  git: process.env.OVSMOKE_GIT || "",
  installerShell: "",
  agentVersion: "",
  profile,
  checks: [],
  observations: {},
};

function check(name, pass, detail = "") {
  report.checks.push({ name, pass: Boolean(pass), detail: String(detail).slice(0, 2000) });
  process.stdout.write(`${pass ? "PASS" : "FAIL"}  ${name}${detail && !pass ? `\n      ${String(detail).slice(0, 2000).replace(/\n/gu, "\n      ")}` : ""}\n`);
  return Boolean(pass);
}

function note(key, value) {
  report.observations[key] = value;
}

function step(title) {
  process.stdout.write(`\n=== ${title}\n`);
}

/** Copy a file or a directory tree (small files only) into artifacts/<label>. */
function collect(src, label) {
  try {
    if (!existsSync(src)) return;
    const dest = path.join(artifacts, "files", label);
    const visit = (from, to, depth) => {
      const info = statSync(from);
      if (info.isDirectory()) {
        if (depth > 6) return;
        for (const name of readdirSync(from)) {
          if (name === "node_modules" || name === ".git") continue;
          visit(path.join(from, name), path.join(to, name), depth + 1);
        }
      } else if (info.size < 2_000_000) {
        mkdirSync(path.dirname(to), { recursive: true });
        copyFileSync(from, to);
      }
    };
    visit(src, dest, 0);
  } catch (error) {
    process.stdout.write(`(could not collect ${src}: ${error.message})\n`);
  }
}

// ---------------------------------------------------------------------------
// Environment the installer and the agent see: the profile with CJK, no
// OPENVIKING_* or model credentials from the machine.

function baseEnv() {
  const out = {};
  for (const [key, value] of Object.entries(process.env)) {
    if (/^(OPENVIKING_|OV_|ANTHROPIC_|OPENAI_|CLAUDE_|CODEX_|NODE_OPTIONS$)/iu.test(key)) continue;
    out[key] = value;
  }
  return envWith(out, {
    USERPROFILE: profile,
    HOME: profile,
    LOCALAPPDATA: path.join(profile, "AppData", "Local"),
    APPDATA: path.join(profile, "AppData", "Roaming"),
    XDG_CONFIG_HOME: IS_WINDOWS ? undefined : path.join(profile, ".config"),
    XDG_DATA_HOME: IS_WINDOWS ? undefined : path.join(profile, ".local", "share"),
    XDG_STATE_HOME: IS_WINDOWS ? undefined : path.join(profile, ".local", "state"),
    XDG_CACHE_HOME: IS_WINDOWS ? undefined : path.join(profile, ".cache"),
  });
}

let env = baseEnv();

function addPath(dir) {
  env = envWith(env, { PATH: `${dir}${path.delimiter}${getEnv(env, "PATH") || ""}` });
}

// ---------------------------------------------------------------------------
// Download site: installer.zip and the staged plugin release, as launcher.test.mjs serves them.

async function startSite() {
  const staged = await import(pathToFileURL(path.join(SHARED, "testing", "staged-bundle.mjs")).href);
  const bundle = await staged.stagedBundle();
  const zipTool = await import(pathToFileURL(path.join(REPO, ".github", "scripts", "build-installer-zip.mjs")).href);
  const zip = path.join(root, "installer.zip");
  await zipTool.buildInstallerZip(zip, "20261205-smoke");
  const filesDir = fileURLToPath(bundle.base);
  const requests = [];
  const server = createServer((req, res) => {
    const pathname = new URL(req.url, "http://x").pathname;
    requests.push(`${req.method} ${pathname}`);
    let body;
    if (pathname === "/dl/memory-plugin-shared/installer.zip") body = readFileSync(zip);
    else if (pathname.startsWith("/dl/")) {
      const file = path.join(filesDir, ...decodeURIComponent(pathname.slice(4)).split("/"));
      if (!path.relative(filesDir, file).startsWith("..") && existsSync(file) && statSync(file).isFile()) body = readFileSync(file);
    }
    if (body === undefined) { res.writeHead(404).end(); return; }
    res.writeHead(200, { "Content-Type": "application/octet-stream" });
    res.end(body);
  });
  await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
  return {
    base: `http://127.0.0.1:${server.address().port}/dl`,
    requests,
    close: () => new Promise((resolve) => { server.closeAllConnections?.(); server.close(() => resolve()); }),
  };
}

// ---------------------------------------------------------------------------
// The launcher.

function installerCommand(args) {
  if (IS_WINDOWS) {
    const ps = process.env.OVSMOKE_PS === "7" ? which("pwsh.exe", env) || "pwsh.exe"
      : path.join(getEnv(env, "SystemRoot") || "C:\\Windows", "System32", "WindowsPowerShell", "v1.0", "powershell.exe");
    report.installerShell = `${process.env.OVSMOKE_PS === "7" ? "pwsh 7" : "powershell 5.1"} (${ps})`;
    return { file: ps, args: ["-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-File", LAUNCHER, ...args], extraEnv: {} };
  }
  const pwsh = process.env.OVSMOKE_PWSH || which("pwsh", env);
  if (pwsh) {
    // The launcher looks for node.exe, as on Windows (launcher.test.mjs does the same).
    const bin = path.join(root, "node-exe-bin");
    if (!existsSync(path.join(bin, "node.exe"))) {
      mkdirSync(bin, { recursive: true });
      symlinkSync(process.execPath, path.join(bin, "node.exe"));
      addPath(bin);
    }
    report.installerShell = `pwsh (${pwsh})`;
    // No SystemRoot: the launcher takes its Expand-Archive path instead of tar.exe.
    return { file: pwsh, args: ["-NoProfile", "-NonInteractive", "-File", LAUNCHER, ...args], extraEnv: { SystemRoot: path.join(root, "no-windows") } };
  }
  report.installerShell = "engine directly (no PowerShell here)";
  return { file: process.execPath, args: [ENGINE, "--dist", "tos", ...args], extraEnv: {} };
}

async function runInstaller(args, label, site) {
  const cmd = installerCommand(args);
  return run(cmd.file, cmd.args, {
    env: envWith(env, { OPENVIKING_DOWNLOAD_BASE: site.base, OPENVIKING_SKIP_VERSION_CHECK: "1", OPENVIKING_LANG: "en", ...cmd.extraEnv }),
    cwd: profile,
    timeoutMs: 15 * 60_000,
    logFile: files.console,
    label,
  });
}

// ---------------------------------------------------------------------------
// Expectations.

function matching(entries, expectation) {
  return entries.filter((entry) => {
    if (expectation.method && entry.method !== expectation.method) return false;
    if (expectation.path && !expectation.path.test(entry.path)) return false;
    if (expectation.query && !expectation.query.test(decodeURIComponent(entry.query || ""))) return false;
    return true;
  });
}

function summarizeOv(entries) {
  const counts = {};
  for (const entry of entries) {
    const key = `${entry.method} ${entry.path.replace(/\/sessions\/[^/]+/u, "/sessions/{id}")}`;
    counts[key] = (counts[key] || 0) + 1;
  }
  return counts;
}

// ---------------------------------------------------------------------------

const ovMock = await startMockOpenViking({ logFile: files.ovLog });
const ctxPromptMarker = `OVSMOKE-PROMPT-${Date.now().toString(36)}`;
const prompt = `${PROMPT_CJK} ${ctxPromptMarker}`;
const modelMock = await startMockModel({ logFile: files.modelLog, watch: [RECALL_MARKER, PROMPT_CJK, ctxPromptMarker] });
let site = null;
let exitCode = 1;

const ctx = {
  host: hostId,
  root, profile, workdir, toolsDir, artifacts, files,
  isWindows: IS_WINDOWS,
  get env() { return env; },
  setEnv(changes) { env = envWith(env, changes); },
  addPath,
  modelUrl: modelMock.url,
  ovUrl: ovMock.url,
  prompt,
  promptCjk: PROMPT_CJK,
  replyText: REPLY_TEXT,
  recallMarker: RECALL_MARKER,
  run: (file, args, options = {}) => run(file, args, { env, cwd: workdir, logFile: files.console, ...options }),
  which: (name) => which(name, env),
  collect,
  note,
  check,
  log: (text) => process.stdout.write(`${text}\n`),
};

/** Environment for an agent turn: hook debug log and the probe on. */
function turnEnv(extra) {
  return envWith(env, {
    OPENVIKING_DEBUG: "1",
    OPENVIKING_DEBUG_LOG: files.hookDebug,
    OVSMOKE_PROBE_LOG: files.probe,
    // Forward slashes: NODE_OPTIONS reads a backslash inside quotes as an escape.
    NODE_OPTIONS: `--require "${path.join(HERE, "hook-probe.cjs").replaceAll("\\", "/")}"`,
    ...extra,
  });
}

async function runTurn(label) {
  const spec = await hostCase.turn(ctx);
  const result = await run(spec.file, spec.args, {
    env: turnEnv(spec.env || {}),
    cwd: spec.cwd || workdir,
    stdin: spec.stdin,
    timeoutMs: spec.timeoutMs || 5 * 60_000,
    logFile: files.console,
    label,
  });
  writeFileSync(path.join(artifacts, `${label}.stdout.txt`), result.stdout);
  writeFileSync(path.join(artifacts, `${label}.stderr.txt`), result.stderr);
  return result;
}

try {
  step(`case ${hostId}: install the agent CLI`);
  const installed = await hostCase.install(ctx);
  report.agentVersion = installed?.version || "";
  check("agent CLI installed", installed?.ok !== false && Boolean(report.agentVersion), installed?.detail || report.agentVersion);
  if (hostCase.configure) await hostCase.configure(ctx);

  step("stage the plugin bundle and serve the download site");
  site = await startSite();

  step(`install the plugin with the real launcher (--harness ${hostCase.harness})`);
  const install = await runInstaller(["--yes", "--harness", hostCase.harness, "--url", ovMock.url, "--api-key", DUMMY_OV_KEY, ...(hostCase.installArgs || [])], "install", site);
  note("installerShell", report.installerShell);
  check("installer exit code 0", install.code === 0, `exit ${install.code}\n${(install.stdout + install.stderr).slice(-3000)}`);
  check("installer reported nothing as not done", !/Not done|未完成/u.test(install.stdout), install.stdout.slice(-2000));
  if (install.code !== 0) throw new Error("the installer failed; nothing to smoke (see console.log)");
  for (const [label, file] of Object.entries(hostCase.writtenFiles?.(ctx) || {})) collect(file, `after-install/${label}`);
  collect(path.join(profile, ".openviking"), "after-install/openviking-home");

  if (hostCase.afterInstall) await hostCase.afterInstall(ctx, { install });

  step("one headless turn against the mock model");
  const ovBefore = readJsonl(files.ovLog).length;
  const turn = await runTurn("turn");
  const expected = hostCase.expect?.events || [];
  // The write path may answer first and post from a detached worker: wait for it.
  await waitFor(() => {
    const entries = readJsonl(files.ovLog).slice(ovBefore);
    return expected.every((exp) => matching(entries, exp).length > 0);
  }, { ms: 45_000 });
  await sleep(2000);
  const ovEntries = readJsonl(files.ovLog).slice(ovBefore);
  const modelEntries = readJsonl(files.modelLog);
  note("openvikingRequests", summarizeOv(ovEntries));
  note("modelRequests", modelEntries.map((e) => `${e.method} ${e.path} ${e.wire}${e.stream ? " stream" : ""} ${e.status}`));

  const expectedExit = hostCase.expect?.exitCode ?? 0;
  check(`agent exit code ${expectedExit}`, turn.code === expectedExit, `exit ${turn.code}\nstderr: ${turn.stderr.slice(-2000)}`);
  if (hostCase.expect?.replyInOutput !== false) {
    check("the mock model's reply reached the agent's output", (turn.stdout + turn.stderr).includes(REPLY_TEXT.slice(0, 6)), turn.stdout.slice(-1500));
  }
  check(`the agent called the mock model (${hostCase.wire})`, modelEntries.some((e) => e.wire === hostCase.wire && e.status === 200),
    JSON.stringify(report.observations.modelRequests));
  check("the prompt (with its Chinese text) reached the model", modelEntries.some((e) => e.found?.[PROMPT_CJK]), "");

  for (const exp of expected) {
    const hits = matching(ovEntries, exp);
    check(`hook evidence: ${exp.name}`, hits.length > 0, `no ${exp.method || ""} ${exp.path} in ${JSON.stringify(report.observations.openvikingRequests)}`);
    if (exp.containsPrompt && hits.length) {
      check(`  ${exp.name} carries the Chinese prompt intact`, hits.some((h) => h.body.includes(PROMPT_CJK)), hits.map((h) => h.body.slice(0, 600)).join("\n"));
    }
    if (exp.containsReply && hits.length) {
      check(`  ${exp.name} carries the model's Chinese reply intact`, hits.some((h) => h.body.includes(REPLY_TEXT)), hits.map((h) => h.body.slice(0, 600)).join("\n"));
    }
  }
  if (hostCase.expect?.userAgent) {
    const bad = ovEntries.filter((e) => !hostCase.expect.userAgent.test(e.ua));
    check(`every OpenViking request names the integration (${hostCase.expect.userAgent})`, ovEntries.length > 0 && bad.length === 0, bad.slice(0, 5).map((e) => `${e.path} ua=${e.ua}`).join("\n"));
  }
  check("every OpenViking request carried the API key", ovEntries.length > 0 && ovEntries.every((e) => e.auth || e.path === "/health"), "");
  if (hostCase.expect?.recallReachesModel) {
    check("the recalled memory reached the model (hook output was injected)", modelEntries.some((e) => e.found?.[RECALL_MARKER]), "");
  }
  const hookErrors = [...(await hostCase.hookErrors?.(ctx, turn) || [])];
  const debug = readJsonl(files.hookDebug);
  for (const line of debug) {
    if (line.error && !/pending|ECONNREFUSED/u.test(JSON.stringify(line.error))) hookErrors.push(`hook debug log: ${line.hook} ${line.stage}: ${JSON.stringify(line.error).slice(0, 300)}`);
  }
  check("no hook error shown or logged", hookErrors.length === 0, hookErrors.slice(0, 10).join("\n"));

  const probes = readJsonl(files.probe);
  note("hookProcesses", probes.map((p) => `${p.worker ? "detached worker" : (p.argv || []).slice(0, 3).map((a) => path.basename(String(a))).join(" ")} <- ${p.parent}${p.env?.SHLVL ? ` SHLVL=${p.env.SHLVL}` : ""}`));
  const parentCommands = [...new Set(probes.filter((p) => !p.worker && p.parentCommand && p.parent !== "claude.exe").map((p) => p.parentCommand))];
  if (parentCommands.length) note("hookParentCommandLines", parentCommands.map((c) => (c.length > 1200 ? `${c.slice(0, 1200)}...` : c)));
  if (hostCase.observe) await hostCase.observe(ctx, { turn, ovEntries, modelEntries, probes, debug });
  if (hostCase.expect?.hookParent) {
    const want = hostCase.expect.hookParent(ctx);
    // Hook processes only: the MCP proxy is started by the agent itself, and a worker by the hook.
    const direct = probes.filter((p) => !p.worker && !/mcp-proxy\.mjs$/u.test(String(p.argv?.[0] || "")));
    if (want) {
      check(`hooks were started by ${want}`, direct.length > 0 && direct.every((p) => want.test(String(p.parent))),
        direct.map((p) => `${(p.argv || []).slice(1, 3).join(" ")} <- ${p.parent}`).join("\n") || "no probe lines (NODE_OPTIONS did not reach the hooks?)");
    }
  }

  step("uninstall");
  const uninstall = await runInstaller(["--uninstall", "--yes", "--harness", hostCase.harness], "uninstall", site);
  check("uninstall exit code 0", uninstall.code === 0, `exit ${uninstall.code}\n${(uninstall.stdout + uninstall.stderr).slice(-3000)}`);
  if (hostCase.uninstall) await hostCase.uninstall(ctx);
  for (const [label, file] of Object.entries(hostCase.writtenFiles?.(ctx) || {})) collect(file, `after-uninstall/${label}`);

  step("the agent still runs a turn, without our hooks");
  const ovAfterUninstall = readJsonl(files.ovLog).length;
  const again = await runTurn("turn-after-uninstall");
  await sleep(3000);
  const late = readJsonl(files.ovLog).slice(ovAfterUninstall);
  check(`agent exit code ${expectedExit} after uninstall`, again.code === expectedExit, `exit ${again.code}\nstderr: ${again.stderr.slice(-2000)}`);
  check("no OpenViking request after uninstall", late.length === 0, JSON.stringify(summarizeOv(late)));

  exitCode = report.checks.every((c) => c.pass) ? 0 : 1;
} catch (error) {
  check("driver ran to the end", false, error?.stack || String(error));
  exitCode = 1;
} finally {
  try { if (hostCase.collectLogs) await hostCase.collectLogs(ctx); } catch {}
  await ovMock.close();
  await modelMock.close();
  if (site) {
    note("downloadSiteRequests", site.requests);
    await site.close();
  }
  writeFileSync(path.join(artifacts, "report.json"), `${JSON.stringify(report, null, 2)}\n`);
  const passed = report.checks.filter((c) => c.pass).length;
  process.stdout.write(`\n=== report: ${hostId} ${report.agentVersion} | git ${report.git || "?"} | installer via ${report.installerShell}\n`);
  for (const [key, value] of Object.entries(report.observations)) {
    process.stdout.write(`${key}: ${typeof value === "string" ? value : JSON.stringify(value, null, 1)}\n`);
  }
  process.stdout.write(`${passed}/${report.checks.length} checks passed -> ${exitCode === 0 ? "GREEN" : "RED"}\n`);
  if (process.env.GITHUB_STEP_SUMMARY) {
    try {
      const lines = [`### ${hostId} ${report.agentVersion} (git ${report.git || "?"}, installer: ${report.installerShell})`, "",
        ...report.checks.map((c) => `- ${c.pass ? "PASS" : "**FAIL**"} ${c.name}`), "",
        "```", JSON.stringify(report.observations, null, 1).slice(0, 6000), "```", ""];
      writeFileSync(process.env.GITHUB_STEP_SUMMARY, `${lines.join("\n")}\n`, { flag: "a" });
    } catch {}
  }
  process.exit(exitCode);
}
