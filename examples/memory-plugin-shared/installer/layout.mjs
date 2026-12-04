/**
 * Where the engine's own files are, whichever way it was started.
 *
 * The engine imports its helpers by relative path
 * (`../lib/install/host-json-config.mjs`,
 * `../../agent-hook-plugin/lib/cli-launch.mjs`), so every copy of it keeps
 * the layout of the repository's examples/ directory: the repository itself,
 * the unpacked installer.zip (top directory `openviking-installer/`), and the
 * copy a Windows install keeps under <ovHome>/installer/ for an offline
 * uninstall. ENGINE_FILES is the one list of what such a copy holds; the
 * zip build and the self-copy both use it.
 */

import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

/** Marker file at the root of installer.zip and of the <ovHome>/installer copy. */
export const ENGINE_MARKER = ".openviking-installer";
/** Top directory inside installer.zip. */
export const ZIP_TOP_DIR = "openviking-installer";
/** The entry point, relative to the engine root. */
export const ENTRY = "memory-plugin-shared/installer/install.mjs";

/** What an engine copy holds, relative to the engine root: directories end in `/`. */
export const ENGINE_FILES = Object.freeze([
  "memory-plugin-shared/installer/",
  "memory-plugin-shared/lib/install/",
  "agent-hook-plugin/lib/cli-launch.mjs",
]);
// Never shipped in a copy: tests, their fixtures, dependencies.
const EXCLUDED = [/\.test\.mjs$/u, /(^|\/)fixtures\//u, /(^|\/)node_modules\//u, /(^|\/)\.git\//u];

/** The engine root: the directory that holds memory-plugin-shared/ and agent-hook-plugin/. */
export function engineRoot(moduleUrl = import.meta.url) {
  return path.resolve(path.dirname(fileURLToPath(moduleUrl)), "..", "..");
}

/**
 * How this copy of the engine was started.
 *
 * @returns {{root: string, kind: "checkout"|"zip"|"tree", checkoutDir: string|null}}
 *   checkout: the repository (dev mode available, as install.sh:1986-1997 decides it);
 *   zip: an unpacked installer.zip or the <ovHome>/installer copy (marker present);
 *   tree: any other copy (an extracted bundle).
 */
export function locateEngine(root = engineRoot(), { exists = fs.existsSync, isDirectory = (p) => {
  try { return fs.statSync(p).isDirectory(); } catch { return false; }
} } = {}) {
  // A linked worktree keeps `.git` as a file, so test for existence.
  if (exists(path.join(root, "..", ".git")) && isDirectory(path.join(root, "agent-hook-plugin", ".claude-plugin"))) {
    return { root, kind: "checkout", checkoutDir: path.resolve(root, "..") };
  }
  if (exists(path.join(root, ENGINE_MARKER))) return { root, kind: "zip", checkoutDir: null };
  return { root, kind: "tree", checkoutDir: null };
}

/** Every file of an engine copy under `root`, relative with `/` separators, sorted. */
export function listEngineFiles(root = engineRoot()) {
  const out = [];
  const visit = (relative) => {
    const full = path.join(root, ...relative.split("/"));
    let stat;
    try { stat = fs.statSync(full); } catch { return; }
    if (stat.isDirectory()) {
      for (const name of fs.readdirSync(full)) visit(`${relative.replace(/\/$/u, "")}/${name}`);
    } else if (!EXCLUDED.some((pattern) => pattern.test(relative))) {
      out.push(relative);
    }
  };
  for (const entry of ENGINE_FILES) visit(entry.replace(/\/$/u, ""));
  return out.sort();
}

/** The marker's content: what a launcher checks before running the entry. */
export function markerContent(version) {
  return `${JSON.stringify({ schema: 1, name: "openviking-installer", version, entry: ENTRY })}\n`;
}
