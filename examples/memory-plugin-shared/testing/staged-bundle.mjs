#!/usr/bin/env node
/**
 * The release bundle the parity runs install from, staged once per content
 * and shared by every test process on the machine.
 *
 * Staging runs sync.mjs, which writes generated copies. Run inside the repo,
 * that would rewrite files under the feet of everyone else using the checkout,
 * so it never does: the inputs are copied to a scratch directory outside the
 * repo and staged there. The result sits under a content key, so an unchanged
 * tree is reused, a changed one is staged again, and concurrent callers wait on
 * one lock instead of building side by side.
 *
 * Layout of `<root>/<key>/`:
 *   memory-plugin-marketplace/                       what stage-memory-plugin-marketplace.sh made
 *   tos/releases/latest/memory-plugin-marketplace.zip  the same, zipped as a release
 *   tos/plugins/claude/marketplace.json              answers a download-base probe
 *   sh/install.sh                                    the install.sh those inputs carry
 *   READY                                            written last
 *
 * CLI: `node testing/staged-bundle.mjs` stages (or finds) the bundle and prints
 * its directory. CI runs it once before the tests. Needs bash (Git Bash on
 * Windows).
 */

import { spawnSync } from "node:child_process";
import { createHash } from "node:crypto";
import {
  cpSync, existsSync, lstatSync, mkdirSync, readdirSync, readFileSync, renameSync, rmSync, statSync, writeFileSync,
} from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

import { DATA_TARGETS, ROOT, SKILL_TARGETS, SKILLS_DIR, TARGETS } from "../sync.mjs";
import { writeZip } from "./zip.mjs";

const EXAMPLES = path.join(ROOT, "examples");
// What stage-memory-plugin-marketplace.sh ships (its DIRS list).
const BUNDLE_DIRS = [".claude-plugin", ".agents", "agent-hook-plugin", "opencode-plugin", "pi-coding-agent-extension", "memory-plugin-shared"];
const STAGE_SCRIPTS = [".github/scripts/stage-memory-plugin-marketplace.sh", ".github/scripts/check-marketplace-archive.mjs"];
const SKIPPED_NAMES = new Set(["node_modules", ".git", "__pycache__"]);
// Not part of a release bundle and not read by install.sh: editing them must
// not restage. The engine runs from the checkout, never from the bundle.
const SKIPPED_TREES = ["examples/memory-plugin-shared/installer", "examples/memory-plugin-shared/testing"];

const LOCK_POLL_MS = 250;
const LOCK_WAIT_MS = 10 * 60 * 1000;
// A lock directory whose holder never wrote its pid is abandoned after this.
const LOCK_NO_PID_MS = 30 * 1000;
// Staged keys nobody has used for this long are deleted on the next stage.
const PRUNE_AFTER_MS = 2 * 24 * 60 * 60 * 1000;

const rel = (abs) => path.relative(ROOT, abs).split(path.sep).join("/");

// sync.mjs writes these; the key covers their sources instead.
function generatedDirs() {
  return new Set([
    ...TARGETS.map((target) => rel(target.dir)),
    ...SKILL_TARGETS.map((target) => `${rel(target.dir)}/${target.skill}`),
  ]);
}

/** Repo-relative roots the staging reads: the bundle dirs, and everything sync.mjs reads or writes. */
export function stagingInputs() {
  const roots = new Set([
    ...BUNDLE_DIRS.map((dir) => `examples/${dir}`),
    ...TARGETS.map((target) => rel(target.root)),
    ...DATA_TARGETS.map((target) => rel(target.dir)),
    rel(SKILLS_DIR),
    rel(path.join(EXAMPLES, "agent-hook-plugin")),
  ]);
  return [...roots].sort();
}

function skipped(relPath, generated) {
  if (SKIPPED_NAMES.has(path.posix.basename(relPath))) return true;
  if (relPath.endsWith(".test.mjs")) return true;
  return SKIPPED_TREES.some((tree) => relPath === tree || relPath.startsWith(`${tree}/`))
    || generated.has(relPath);
}

function filesUnder(relDir, generated, out) {
  const abs = path.join(ROOT, relDir);
  let info;
  try {
    info = lstatSync(abs);
  } catch {
    return out;
  }
  if (info.isFile()) {
    out.push(relDir);
    return out;
  }
  if (!info.isDirectory()) return out;
  for (const name of readdirSync(abs).sort()) {
    const child = `${relDir}/${name}`;
    if (skipped(child, generated)) continue;
    filesUnder(child, generated, out);
  }
  return out;
}

/** sha256 over the relative path and bytes of every staging input, first 16 hex. */
export function bundleKey() {
  const generated = generatedDirs();
  const hash = createHash("sha256");
  const files = [...stagingInputs(), ...STAGE_SCRIPTS].flatMap((root) => filesUnder(root, generated, []));
  for (const file of [...new Set(files)].sort()) {
    hash.update(`${file}\0`);
    hash.update(readFileSync(path.join(ROOT, file)));
    hash.update("\0");
  }
  return hash.digest("hex").slice(0, 16);
}

function describe(dir) {
  return {
    root: dir,
    base: pathToFileURL(path.join(dir, "tos")).href,
    zip: path.join(dir, "tos", "releases", "latest", "memory-plugin-marketplace.zip"),
    stage: path.join(dir, "memory-plugin-marketplace"),
    installSh: path.join(dir, "sh", "install.sh"),
  };
}

function alive(pid) {
  try {
    process.kill(pid, 0);
    return true;
  } catch (error) {
    return error.code === "EPERM";
  }
}

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

async function acquireLock(lock) {
  const deadline = Date.now() + LOCK_WAIT_MS;
  for (;;) {
    try {
      mkdirSync(lock);
      writeFileSync(path.join(lock, "pid"), String(process.pid));
      return;
    } catch (error) {
      if (error.code !== "EEXIST") throw error;
    }
    let pid = null;
    try {
      pid = Number(readFileSync(path.join(lock, "pid"), "utf8"));
    } catch {}
    let stale = false;
    if (pid) stale = !alive(pid);
    else {
      try {
        stale = Date.now() - statSync(lock).mtimeMs > LOCK_NO_PID_MS;
      } catch {}
    }
    if (stale) {
      rmSync(lock, { recursive: true, force: true });
      continue;
    }
    if (Date.now() > deadline) throw new Error(`timed out waiting for ${lock} (held by pid ${pid})`);
    await sleep(LOCK_POLL_MS);
  }
}

function prune(rootDir, keep) {
  for (const name of readdirSync(rootDir)) {
    if (name === keep || name.endsWith(".lock")) continue;
    const dir = path.join(rootDir, name);
    try {
      const ready = path.join(dir, "READY");
      const used = existsSync(ready) ? statSync(ready).mtimeMs : statSync(dir).mtimeMs;
      if (Date.now() - used > PRUNE_AFTER_MS) rmSync(dir, { recursive: true, force: true });
    } catch {}
  }
}

function run(command, args, options) {
  const result = spawnSync(command, args, { encoding: "utf8", ...options });
  if (result.status !== 0) {
    throw new Error(`${command} ${args.join(" ")} failed (${result.status ?? result.error}):\n${result.stdout}\n${result.stderr}`);
  }
  return result;
}

// A Windows path as Git Bash's tools take it. GNU tar unquotes escape
// sequences in its arguments, so the `\a` of `D:\a\_temp` reaches it as a BEL
// character and `tar -C` names a directory that does not exist; forward
// slashes mean the same path to every MSYS tool and to Windows.
const bashPath = (abs) => (process.platform === "win32" ? abs.split(path.sep).join("/") : abs);

function build(dir) {
  const generated = generatedDirs();
  const src = path.join(dir, "src");
  for (const root of [...stagingInputs(), ...STAGE_SCRIPTS]) {
    const from = path.join(ROOT, root);
    if (!existsSync(from)) continue;
    cpSync(from, path.join(src, root), {
      recursive: true,
      filter: (abs) => {
        const relPath = rel(abs);
        return relPath === root || !skipped(relPath, generated);
      },
    });
  }
  // The staged copies start empty, so sync.mjs builds every one of them from
  // the sources rather than trusting whatever the checkout had generated.
  run("bash", [bashPath(path.join(src, STAGE_SCRIPTS[0])), bashPath(path.join(dir, "memory-plugin-marketplace"))], { cwd: src });

  const latest = path.join(dir, "tos", "releases", "latest");
  mkdirSync(latest, { recursive: true });
  writeZip(path.join(latest, "memory-plugin-marketplace.zip"), dir, "memory-plugin-marketplace");
  const probe = path.join(dir, "tos", "plugins", "claude");
  mkdirSync(probe, { recursive: true });
  cpSync(path.join(dir, "memory-plugin-marketplace", ".claude-plugin", "marketplace.json"), path.join(probe, "marketplace.json"));
  mkdirSync(path.join(dir, "sh"));
  cpSync(path.join(src, "examples", "memory-plugin-shared", "install.sh"), path.join(dir, "sh", "install.sh"));
  rmSync(src, { recursive: true, force: true });
}

/**
 * The staged bundle for the current inputs, built on first use.
 * `rootDir`: OPENVIKING_TEST_BUNDLE_DIR, else `<tmpdir>/openviking-test-bundle`.
 */
export async function stagedBundle({ rootDir = process.env.OPENVIKING_TEST_BUNDLE_DIR || path.join(tmpdir(), "openviking-test-bundle") } = {}) {
  const key = bundleKey();
  const dir = path.join(rootDir, key);
  if (existsSync(path.join(dir, "READY"))) return describe(dir);
  mkdirSync(rootDir, { recursive: true });
  const lock = `${dir}.lock`;
  await acquireLock(lock);
  try {
    if (existsSync(path.join(dir, "READY"))) return describe(dir);
    const tmp = `${dir}.tmp-${process.pid}`;
    rmSync(tmp, { recursive: true, force: true });
    rmSync(dir, { recursive: true, force: true });
    mkdirSync(tmp, { recursive: true });
    try {
      build(tmp);
      renameSync(tmp, dir);
    } catch (error) {
      rmSync(tmp, { recursive: true, force: true });
      throw error;
    }
    writeFileSync(path.join(dir, "READY"), `${new Date().toISOString()}\n`);
    prune(rootDir, key);
    return describe(dir);
  } finally {
    rmSync(lock, { recursive: true, force: true });
  }
}

const isDirectRun = process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url);
if (isDirectRun) {
  stagedBundle().then(
    (bundle) => process.stdout.write(`${bundle.root}\n`),
    (error) => {
      process.stderr.write(`${error?.stack || error}\n`);
      process.exit(1);
    },
  );
}
