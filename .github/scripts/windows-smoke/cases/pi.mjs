/**
 * pi (@earendil-works/pi-coding-agent).
 *
 * Installed from npm without install scripts (as pi's docs/windows.md gives
 * it), pointed at the mock model with a custom OpenAI-compatible provider in
 * ~/.pi/agent/models.json (api "openai-completions", a dummy apiKey: no login),
 * one turn with `pi --mode json` (print mode with the event stream).
 *
 * pi has no shell hooks: our integration is an extension pi auto-discovers at
 * ~/.pi/agent/extensions/openviking/index.ts and loads in-process (jiti). So
 * there is no hook process and no shell between pi and our code; the evidence
 * that the extension loaded and ran is the mock OpenViking's request log
 * (session start, recall in the `context` event, capture at `turn_end`, commit
 * at `session_shutdown`) with the pi User-Agent. The hook probe records nothing
 * for pi, and that absence is itself checked: no process of ours was started.
 */

import { existsSync, mkdirSync, readFileSync, readdirSync, rmSync, writeFileSync } from "node:fs";
import path from "node:path";

const VERSION = process.env.OVSMOKE_PI_VERSION || "1.8.0";
const PACKAGE = "@earendil-works/pi-coding-agent";
const PROVIDER = "ovsmoke";
const MODEL = "ovsmoke-mock";

function agentDir(ctx) {
  return path.join(ctx.profile, ".pi", "agent");
}

function extensionDir(ctx) {
  return path.join(agentDir(ctx), "extensions", "openviking");
}

/** The npm shim users type as `pi`: pi.cmd in the prefix on Windows, <prefix>/bin/pi elsewhere. */
function piShim(ctx) {
  return ctx.isWindows ? path.join(ctx.toolsDir, "pi.cmd") : path.join(ctx.toolsDir, "bin", "pi");
}

function piPackageDir(ctx) {
  return ctx.isWindows
    ? path.join(ctx.toolsDir, "node_modules", ...PACKAGE.split("/"))
    : path.join(ctx.toolsDir, "lib", "node_modules", ...PACKAGE.split("/"));
}

function readSettings(ctx) {
  try { return JSON.parse(readFileSync(path.join(agentDir(ctx), "settings.json"), "utf8")); } catch { return null; }
}

/** Whether settings.json still lists the extension directory as a package, in either slash form. */
function listsExtension(settings) {
  return (settings?.packages || []).some((entry) => /extensions(?:\\+|\/)openviking/u.test(typeof entry === "string" ? entry : JSON.stringify(entry)));
}

/** pi's own report of an extension that failed to load or threw in a handler. */
const EXTENSION_ERROR = /(failed to load extension|extension[^\n]{0,80}(error|failed|threw)|error[^\n]{0,80}extension)/iu;

export default {
  id: "pi",
  harness: "pi",
  wire: "chat",
  installArgs: [],

  async install(ctx) {
    const npm = ctx.which(ctx.isWindows ? "npm.cmd" : "npm");
    if (!npm) return { ok: false, detail: "npm not on PATH" };
    const result = await ctx.run(npm, ["install", "-g", "--prefix", ctx.toolsDir, "--ignore-scripts", "--no-audit", "--no-fund", `${PACKAGE}@${VERSION}`],
      { timeoutMs: 10 * 60_000, label: "npm install pi" });
    if (result.code !== 0) return { ok: false, detail: result.stderr.slice(-2000) };
    ctx.addPath(ctx.isWindows ? ctx.toolsDir : path.join(ctx.toolsDir, "bin"));
    ctx.note("piShim", piShim(ctx));
    ctx.note("piOnPath", ctx.which("pi"));
    const version = await ctx.run(piShim(ctx), ["--version"], { timeoutMs: 120_000, label: "pi --version" });
    return { ok: version.code === 0, version: (version.stdout || version.stderr).trim(), detail: version.stderr };
  },

  async configure(ctx) {
    // A custom OpenAI-compatible provider on the mock; the dummy key makes the model available.
    const dir = agentDir(ctx);
    mkdirSync(dir, { recursive: true });
    writeFileSync(path.join(dir, "models.json"), `${JSON.stringify({
      providers: {
        [PROVIDER]: {
          baseUrl: `${ctx.modelUrl}/v1`,
          api: "openai-completions",
          apiKey: "sk-ovsmoke-dummy",
          models: [{ id: MODEL, name: "ovsmoke mock" }],
        },
      },
    }, null, 2)}\n`);
    ctx.setEnv({
      // No pi.dev traffic: no version check, no model catalog refresh.
      PI_OFFLINE: "1",
      PI_SKIP_VERSION_CHECK: "1",
    });
    // What an older installer left: the extension directory also registered as a pi package
    // (a duplicate load). The installer must drop it with `pi remove <dir>`, through pi.cmd, on a
    // path with a space, an apostrophe and CJK. pi's own `pi install` writes the entry, so the
    // stored form is whatever pi writes on Windows.
    const ext = extensionDir(ctx);
    mkdirSync(ext, { recursive: true });
    writeFileSync(path.join(ext, "index.ts"), "export default function () {}\n");
    const added = await ctx.run(piShim(ctx), ["install", ext], { label: "pi install <stale extension dir>" });
    const settings = readSettings(ctx);
    ctx.note("piPackagesBeforeInstall", settings?.packages ?? null);
    ctx.check("precondition: a stale package entry for the extension directory", added.code === 0 && listsExtension(settings),
      `${added.code} ${added.stderr} ${JSON.stringify(settings)}`);
  },

  turn(ctx) {
    return {
      file: piShim(ctx),
      args: ["--mode", "json", "--provider", PROVIDER, "--model", MODEL, ctx.prompt],
      timeoutMs: 5 * 60_000,
    };
  },

  expect: {
    events: [
      // session_start -> start(): the profile block reads profile.md.
      { name: "session_start (profile read)", method: "GET", path: /^\/api\/v1\/content\/read$/u, query: /profile\.md/u },
      // context: recall for the prompt (search/search answers 503 here, so find follows).
      { name: "context (recall)", method: "POST", path: /^\/api\/v1\/search\/(search|find|recall)$/u },
      // turn_end: the turn is captured into the session.
      { name: "turn_end (capture)", method: "POST", path: /^\/api\/v1\/sessions\/[^/]+\/messages(\/batch)?$/u, containsPrompt: true, containsReply: true },
      // session_shutdown: the session is committed before pi exits.
      { name: "session_shutdown (commit)", method: "POST", path: /^\/api\/v1\/sessions\/[^/]+\/commit$/u },
    ],
    userAgent: /^openviking-memory-pi\//u,
    recallReachesModel: true,
    // In-process: no hook process exists to have a parent.
    hookParent() { return null; },
  },

  hookErrors(ctx, turn) {
    const out = [];
    for (const line of turn.stderr.split(/\r?\n/u)) {
      if (EXTENSION_ERROR.test(line)) out.push(`stderr: ${line.slice(0, 600)}`);
    }
    for (const line of turn.stdout.split(/\r?\n/u)) {
      if (!line.trim().startsWith("{")) continue;
      let event;
      try { event = JSON.parse(line); } catch { continue; }
      if (/error/iu.test(String(event.type)) || (event.type === "extension_ui_request" && /error/iu.test(String(event.notifyType || event.level || "")))) {
        out.push(`json event: ${line.slice(0, 600)}`);
      }
    }
    return out;
  },

  async afterInstall(ctx, { install }) {
    const settings = readSettings(ctx);
    ctx.note("piPackagesAfterInstall", settings?.packages ?? null);
    ctx.check("the installer dropped the stale package entry (pi remove)", !listsExtension(settings), JSON.stringify(settings));
    ctx.check("the installer's validation found no duplicate registration", !/still registered as a package/u.test(install.stdout + install.stderr), "");
    const list = await ctx.run(piShim(ctx), ["list"], { label: "pi list after install" });
    ctx.note("piListAfterInstall", `${list.code} ${list.stdout.trim()} ${list.stderr.trim()}`.slice(0, 1500));
    // The installer's "Verify" next step: the extension's doctor, run with node (it imports
    // ../config.ts through Node's type stripping) against the mock.
    const doctor = await ctx.run(ctx.which("node") || process.execPath, [path.join(extensionDir(ctx), "scripts", "ov-memory-doctor.mjs")],
      { label: "pi doctor", timeoutMs: 120_000 });
    ctx.note("piDoctor", `exit ${doctor.code}\n${(doctor.stdout + doctor.stderr).slice(-3000)}`);
    // The mock's /health returns no identity for the dummy key, so "api key rejected" is expected;
    // any other failure (a crash, the install or config checks) is not.
    const text = doctor.stdout + doctor.stderr;
    const failures = text.split(/\r?\n/u).filter((line) => /^\s*✗/u.test(line) && !/api key rejected/u.test(line));
    ctx.check("the extension's doctor runs to its summary on this machine (Verify step)",
      /== Summary ==/u.test(text) && failures.length === 0, `exit ${doctor.code}\n${failures.join("\n")}\n${text.slice(-1500)}`);
  },

  observe(ctx, { turn, probes }) {
    // In-process extension: nothing of ours runs as a separate process.
    ctx.check("no hook process was started (the extension runs inside pi)", probes.length === 0,
      probes.map((p) => `${(p.argv || []).join(" ")} <- ${p.parent}`).join("\n"));
    const types = {};
    for (const line of turn.stdout.split(/\r?\n/u)) {
      try {
        const event = JSON.parse(line);
        types[event.type] = (types[event.type] || 0) + 1;
        if (event.type === "session") ctx.note("piSessionHeader", event);
      } catch {}
    }
    ctx.note("piJsonEvents", types);
    ctx.note("piStderr", turn.stderr.slice(-2000));
    ctx.note("extensionFilesPresent", existsSync(path.join(extensionDir(ctx), "index.ts")));
  },

  async uninstall(ctx) {
    // The installer leaves pi alone on --uninstall (installer/hosts/pi.mjs); its next steps
    // tell the user to remove the extension directory, which is what this does.
    rmSync(extensionDir(ctx), { recursive: true, force: true, maxRetries: 5 });
    ctx.check("extension directory removed", !existsSync(extensionDir(ctx)), extensionDir(ctx));
    const list = await ctx.run(piShim(ctx), ["list"], { label: "pi list" });
    ctx.note("piListAfterUninstall", `${list.code} ${list.stdout.trim()} ${list.stderr.trim()}`.slice(0, 1500));
  },

  writtenFiles(ctx) {
    const dir = agentDir(ctx);
    const out = {
      "settings.json": path.join(dir, "settings.json"),
      "models.json": path.join(dir, "models.json"),
      "extension-package.json": path.join(extensionDir(ctx), "package.json"),
    };
    const ext = path.join(dir, "extensions");
    if (existsSync(ext)) out["extensions-dir"] = ext;
    return out;
  },

  collectLogs(ctx) {
    ctx.collect(path.join(agentDir(ctx), "sessions"), "pi-sessions");
    ctx.collect(path.join(agentDir(ctx), "settings.json"), "pi-settings.json");
    const ext = path.join(agentDir(ctx), "extensions");
    if (existsSync(ext)) ctx.note("extensionsDirAtEnd", readdirSync(ext));
    ctx.note("piPackageDir", piPackageDir(ctx));
  },
};
