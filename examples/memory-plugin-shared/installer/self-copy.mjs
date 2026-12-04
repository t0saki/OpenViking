/**
 * The copy of the engine a Windows install keeps under <ovHome>/installer,
 * so `--uninstall` works offline: on POSIX the uninstall command pipes
 * install.sh from the site, on Windows it runs this copy
 * (contracts §10). Not used on POSIX.
 */

import fs from "node:fs";

import { ENGINE_MARKER, ENTRY, engineRoot, listEngineFiles, markerContent } from "./layout.mjs";
import { anyIntegrationLeft } from "./steps/agent-integration.mjs";
import { INSTALLER_VERSION } from "./version.mjs";

/**
 * The command that runs the installed installer, flags following it: on
 * POSIX install.sh's INSTALL_COMMAND (install.sh:123), on Windows the engine
 * copy, which works offline (contracts §10). Hosts append
 * `--uninstall --yes --harness <h>` for their next-steps block.
 */
export function installCommand(platform, installSiteUrl) {
  if (!platform.isWindows) return `curl -fsSL ${installSiteUrl}/install | bash -s --`;
  const entry = platform.path.join(platform.ovHome, "installer", ...ENTRY.split("/"));
  return `node "${entry}"`;
}

/** The command that uninstalls config-driven hosts; the harness list follows it. */
export function uninstallCommand(platform, installSiteUrl) {
  return `${installCommand(platform, installSiteUrl)} --uninstall --yes --harness`;
}

/**
 * The command to run the install again with other flags, before anything is
 * installed: on Windows the launcher from the site (build-spec §0).
 */
export function rerunCommand(platform, installSiteUrl) {
  if (!platform.isWindows) return installCommand(platform, installSiteUrl);
  return `& ([scriptblock]::Create((irm ${installSiteUrl}/install.ps1)))`;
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
