/**
 * The pieces every config-driven host shares: the agent integration copied
 * from the bundle into <ovHome>/agent-integrations/<name>, the shared
 * installer helpers beside it, and the five skills tracked by ownership
 * records (install.sh:2766-2901, 3042-3053, 3550-3557).
 *
 * Call these from a host's install/uninstall only (after the confirmation).
 */

import fs from "node:fs";

import { HOST_SKILLS } from "../catalog.mjs";
import { WriteBeforeConfirmError } from "../context.mjs";
import { StepFailure } from "../errors.mjs";
import { manageSkill } from "../../lib/install/owned-skill.mjs";
import { retryTransient } from "../platform.mjs";

// Integration directories whose presence keeps the shared runtime (install.sh:3042-3051).
export const INTEGRATION_DIRS = Object.freeze([
  "cursor", "trae", "trae-cn", "trae-cli", "zcode", "kimicode", "codebuddy", "qoder", "antigravity", "copilot",
]);
// The plugin root is also the Claude Code and Codex plugin; their packaging is theirs alone (install.sh:2783-2784).
const NOT_FOR_HOSTS = [".claude-plugin", ".codex-plugin", ".mcp.json", "hooks", "commands", "mods", "scripts/statusline.mjs"];
const SKIPPED_NAMES = new Set(["node_modules", ".git"]);

function requireConfirmed(ctx, what) {
  if (!ctx.confirmed) throw new WriteBeforeConfirmError("write", what);
}

/** Copy filter: no node_modules or .git at any depth (install.sh's tar --exclude). */
export function copyFilter(platform) {
  return (src) => !SKIPPED_NAMES.has(platform.path.basename(src));
}

/**
 * Copy `<bundle>/agent-hook-plugin` for one host into `dest` (default
 * <ovHome>/agent-integrations/<destName>) through a staged directory, keeping
 * the integration.json an earlier install recorded (install.sh:2766-2793).
 *
 * @returns {string} the destination
 */
export function copyAgentIntegration(ctx, host, destName, dest = null) {
  const { platform, t } = ctx;
  requireConfirmed(ctx, destName);
  const source = ctx.bundle?.dir("agent-hook-plugin");
  if (!source) {
    ctx.error(`${t("Agent integration sources not found:", "未找到 Agent 接入源码：")} agent-hook-plugin`);
    throw new StepFailure(`${host} integration`, "agent-hook-plugin");
  }
  const target = dest || ctx.paths.integration(destName);
  const tmp = `${target}.tmp`;
  ctx.remove(tmp);
  ctx.mkdir(platform.path.dirname(tmp));
  // Windows needs a privilege for symbolic links, so links are copied as files there.
  fs.cpSync(source, tmp, {
    recursive: true,
    filter: copyFilter(platform),
    dereference: platform.isWindows,
    verbatimSymlinks: !platform.isWindows,
  });
  // One plugin serves every host; an installation is for one client, so the
  // other hosts' directories do not travel with it, nor do the test fixtures.
  const hostsDir = platform.path.join(tmp, "hosts");
  for (const name of safeReaddir(hostsDir)) {
    if (name !== host && isDir(platform.path.join(hostsDir, name))) ctx.remove(platform.path.join(hostsDir, name));
  }
  ctx.remove(platform.path.join(hostsDir, host, "fixtures"));
  for (const entry of NOT_FOR_HOSTS) ctx.remove(platform.path.join(tmp, ...entry.split("/")));
  // integration.json records this machine's installation and survives the replacement.
  const record = platform.path.join(target, "integration.json");
  if (fs.existsSync(record)) fs.copyFileSync(record, platform.path.join(tmp, "integration.json"));
  ctx.swapDir(tmp, target);
  return target;
}

/**
 * The integration plus, for hosts that run hooks from OpenViking home, the
 * installer helpers under memory-plugin-shared/lib/install (only install/ is
 * replaced: hosts from older installers import modules beside it)
 * (install.sh:2798-2821). With `bundleRoot`, the integration goes into a
 * self-contained bundle instead (Kimi Code) and the helpers are not copied.
 *
 * Called as `(ctx, { host, destName, bundleRoot })` or `(ctx, host, destName, { bundleRoot })`.
 *
 * @returns {string} the integration root
 */
export function assembleAgentIntegration(ctx, hostOrOptions, destNameArg, { bundleRoot: bundleRootArg = null } = {}) {
  const { platform, t } = ctx;
  const named = typeof hostOrOptions === "object" && hostOrOptions !== null;
  const host = named ? hostOrOptions.host : hostOrOptions;
  const destName = named ? hostOrOptions.destName || host : destNameArg;
  const bundleRoot = named ? hostOrOptions.bundleRoot || null : bundleRootArg;
  const dest = bundleRoot ? platform.path.join(bundleRoot, "agent-integrations", destName) : null;
  const root = copyAgentIntegration(ctx, host, destName, dest);
  if (!bundleRoot) {
    const shared = ctx.bundle?.dir("memory-plugin-shared");
    if (!shared) {
      ctx.error(t("Shared agent runtime not found.", "未找到共享 Agent 运行时。"));
      throw new StepFailure(`${host} integration`, "memory-plugin-shared");
    }
    const installDest = platform.path.join(ctx.paths.sharedRuntime, "lib", "install");
    const tmp = `${installDest}.tmp`;
    ctx.remove(tmp);
    ctx.mkdir(platform.path.dirname(installDest));
    ctx.copyDir(platform.path.join(shared, "lib", "install"), tmp);
    ctx.swapDir(tmp, installDest);
  }
  return root;
}

/** Installers before ownership tracking left an integration without records; those skill copies are ours (install.sh:2872-2878). Read before reassembling. */
export function skillsPredateOwnership(ctx, client) {
  return isDir(ctx.paths.integration(client)) && !isDir(ctx.platform.path.join(ctx.platform.ovHome, `${client}-skill-ownership`));
}

function ownershipRecord(ctx, client, skill) {
  return ctx.platform.path.join(ctx.platform.ovHome, `${client}-skill-ownership`, `${skill}.json`);
}

/** fs.renameSync with the short win32 retry the context's own writes have. */
function skillRename(ctx) {
  return (from, to) => retryTransient(ctx.platform, () => fs.renameSync(from, to));
}

/** Install the five skills with ownership records (install.sh:2880-2888). */
export function installHostSkills(ctx, client, sourceDir, skillsDir, { adopt = false } = {}) {
  requireConfirmed(ctx, skillsDir);
  ctx.mkdir(skillsDir);
  for (const skill of HOST_SKILLS) {
    manageSkill("install", ctx.platform.path.join(sourceDir, skill), ctx.platform.path.join(skillsDir, skill),
      ownershipRecord(ctx, client, skill), adopt ? "1" : "0", { rename: skillRename(ctx) });
  }
}

/** Remove the skills we still own; edited or foreign ones stay (install.sh:2890-2901). */
export function uninstallHostSkills(ctx, client, skillsDir) {
  requireConfirmed(ctx, skillsDir);
  for (const skill of HOST_SKILLS) {
    manageSkill("uninstall", "", ctx.platform.path.join(skillsDir, skill), ownershipRecord(ctx, client, skill));
  }
}

/** Every skill path a host install touches, for the plan (install.sh:3970-3975). */
export function skillPaths(ctx, skillsDir) {
  return HOST_SKILLS.map((skill) => ctx.platform.path.join(skillsDir, skill));
}

/** Whether any config-driven integration directory remains. */
export function anyIntegrationLeft(ctx) {
  return INTEGRATION_DIRS.some((name) => isDir(ctx.paths.integration(name)));
}

/** Drop the shared runtime once no integration uses it (install.sh:3042-3053). */
export function removeSharedRuntimeIfUnused(ctx) {
  if (!anyIntegrationLeft(ctx)) ctx.remove(ctx.paths.sharedRuntime);
}

/**
 * A checkout's plugins need their generated shared modules before a whole
 * directory is copied; release bundles already contain them
 * (install.sh:3550-3557). Runs `node memory-plugin-shared/sync.mjs`.
 */
export async function syncSharedRuntime(ctx) {
  const shared = ctx.bundle?.dir("memory-plugin-shared");
  if (!shared) return;
  const { path } = ctx.platform;
  const real = fs.realpathSync(shared);
  const root = path.resolve(real, "..", "..");
  const sync = path.join(real, "sync.mjs");
  if (!fs.existsSync(sync) || !isDir(path.join(root, "examples", "memory-plugin-shared"))) return;
  const result = await ctx.runNode(sync, []);
  if (result.status !== 0) throw new StepFailure("sync.mjs", result.stderr.trim());
}

function safeReaddir(dir) {
  try { return fs.readdirSync(dir); } catch { return []; }
}

function isDir(file) {
  try { return fs.statSync(file).isDirectory(); } catch { return false; }
}
