/**
 * The copy of the engine a Windows install keeps under <ovHome>/installer,
 * so `--uninstall` works offline: on POSIX the uninstall command pipes
 * install.sh from the site, on Windows it runs this copy. Not used on POSIX.
 */

import fs from "node:fs";

import { isDoubleQuoteSafe, powershellArg } from "../lib/install/registrations.mjs";
import { WINDOWS_LAUNCHER_URL } from "./catalog.mjs";
import { ENGINE_MARKER, ENTRY, engineRoot, listEngineFiles, markerContent } from "./layout.mjs";
import { anyIntegrationLeft } from "./steps/agent-integration.mjs";
import { INSTALLER_VERSION } from "./version.mjs";

/**
 * A path as a command the user can paste. POSIX: `~`-shortened, as
 * install.sh's short_path. win32: the user is in PowerShell, which does not
 * expand `~` in a native command's argument and does expand `$` and the
 * backtick inside double quotes, so a path under the profile is written as
 * "$env:USERPROFILE\..." when the rest of it is safe there (also keeps a
 * name with a space, an apostrophe or CJK out of the text); any other path
 * is a single-quoted literal, where only a quote needs escaping.
 */
export function commandPath(platform, file) {
  if (!platform.isWindows) return platform.shortPath(file);
  const short = platform.shortPath(file);
  if (short === "~") return '"$env:USERPROFILE"';
  const rest = short.startsWith("~\\") ? short.slice(2) : null;
  if (rest !== null && isDoubleQuoteSafe(rest)) return `"$env:USERPROFILE\\${rest}"`;
  return powershellArg(file);
}

/** `node <script>` as the user types it (commandPath). */
export function nodeCommand(platform, script) {
  return `node ${commandPath(platform, script)}`;
}

/**
 * The command that runs the installed installer, flags following it: on
 * POSIX install.sh's INSTALL_COMMAND (install.sh:123), on Windows the engine
 * copy, which works offline. Hosts append `--uninstall --yes --harness <h>`
 * for their next-steps block.
 */
export function installCommand(platform, installSiteUrl) {
  if (!platform.isWindows) return `curl -fsSL ${installSiteUrl}/install | bash -s --`;
  return nodeCommand(platform, platform.path.join(platform.ovHome, "installer", ...ENTRY.split("/")));
}

/**
 * The command to run the install again with other flags, before anything is
 * installed: on Windows the published launcher.
 */
export function rerunCommand(platform, installSiteUrl) {
  if (!platform.isWindows) return installCommand(platform, installSiteUrl);
  return `& ([scriptblock]::Create((irm ${WINDOWS_LAUNCHER_URL})))`;
}

/**
 * Copy the running engine to <ovHome>/installer through a staged directory.
 * Skipped when the running engine is that copy already.
 *
 * @param {object} ctx
 * @param {{root?: string, version?: string}} [options]
 */
export function copyEngine(ctx, { root = engineRoot(), version = INSTALLER_VERSION } = {}) {
  const { platform } = ctx;
  const dest = ctx.paths.engineCopy;
  if (platform.samePath(root, dest)) return dest;
  const staged = `${dest}.tmp`;
  ctx.remove(staged);
  for (const relative of listEngineFiles(root)) {
    const from = platform.path.join(root, ...relative.split("/"));
    const to = platform.path.join(staged, ...relative.split("/"));
    ctx.mkdir(platform.path.dirname(to));
    fs.copyFileSync(from, to);
  }
  ctx.writeText(platform.path.join(staged, ENGINE_MARKER), markerContent(version));
  ctx.swapDir(staged, dest);
  return dest;
}

/**
 * Remove the engine copy once no integration needs it for an uninstall.
 * The running engine may be that copy: its modules are loaded already, and
 * a failure to delete the directory only leaves it for the next run.
 */
export function removeEngineCopyIfUnused(ctx) {
  if (!ctx.platform.isWindows || anyIntegrationLeft(ctx)) return false;
  try {
    ctx.remove(ctx.paths.engineCopy);
    return true;
  } catch {
    return false;
  }
}
