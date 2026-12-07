/**
 * The per-host step modules, by catalog `module` name, and the interface
 * each one implements. Imports are static so the installer.zip build can
 * follow them.
 *
 * @typedef {object} Selection  one thing to install, built by install.mjs
 * @property {string} id        catalog id ("claude", "trae-cn", "dsh-desktop")
 * @property {string} publicId  the id the user named ("trae-cli" for a TraeCode bin), else = id
 * @property {object} spec      catalog entry (catalog.mjs HARNESSES)
 * @property {string|null} bin  perBin harnesses: the command (claude, codex, trae-cli, a custom one); else null
 * @property {string} label     display label (install.sh:922-943)
 * @property {object} paths     detect.mjs resolveHarnessPaths(platform, spec)
 *
 * @typedef {object} StepResult
 * @property {"done"|"skipped"|"failed"} status  skipped/failed steps have called ctx.notDone() with the reason
 * @property {boolean} [fatal]  stop the run with exit 1 after this step (install.sh's set -e on a failing install_*)
 *
 * @typedef {object} ValidationResult
 * @property {"ok"|"warn"|"fail"} level
 * @property {boolean} agentFatal  a hook host failed: "Installation validation failed" and exit 1 (install.sh:3616-3864)
 * @property {string[]} problems   localized lines
 *
 * @typedef {object} HostModule
 * @property {string[]} ids  catalog ids it serves
 * @property {(platform: object, spec: object, opts: {bins?: string[]}) => {detected: boolean, via: string|null}} [detect]
 *   sync, read-only; omitted → detect.mjs detectHarness
 * @property {(ctx: object, sel: Selection) => Promise<void>} [prepare]
 *   optional, before the plan: version probes and questions install.sh asks
 *   before Review (Claude statusline, CLI prefix). Read-only CLIs only.
 * @property {(ctx: object, sel: Selection) => void|Promise<void>} plan
 *   read-only: ctx.plan(...) entries for the Review screen
 * @property {(ctx: object, sel: Selection) => Promise<StepResult>} install   after confirm
 * @property {(ctx: object, sel: Selection) => Promise<StepResult>} uninstall
 *   only for ids with spec.uninstall === "installer" (and codex for the legacy
 *   "trae-cli" hooks); runs with no bundle and no credentials
 * @property {(ctx: object, sel: Selection) => Promise<ValidationResult>} validate
 * @property {(ctx: object, sel: Selection) => import("../context.mjs").NextStep|null} nextSteps
 * @property {(ctx: object, sel: Selection) => object[]} [registrations]
 *   the rendered registrations validation smoke-runs through host-shell.mjs
 */

import antigravity from "./antigravity.mjs";
import claude from "./claude.mjs";
import cli from "./cli.mjs";
import codebuddy from "./codebuddy.mjs";
import codex from "./codex.mjs";
import copilot from "./copilot.mjs";
import cursor from "./cursor.mjs";
import dsh from "./dsh.mjs";
import kimicode from "./kimicode.mjs";
import opencode from "./opencode.mjs";
import pi from "./pi.mjs";
import qoder from "./qoder.mjs";
import trae from "./trae.mjs";
import zcode from "./zcode.mjs";

/** Module name (catalog `module`) → HostModule. */
export const HOST_MODULES = Object.freeze({
  antigravity, claude, cli, codebuddy, codex, copilot, cursor, dsh, kimicode, opencode, pi, qoder, trae, zcode,
});

/** The module that serves a catalog entry. */
export function hostModule(spec) {
  const module = HOST_MODULES[spec.module];
  if (!module) throw new Error(`No host module for ${spec.id}`);
  return module;
}
