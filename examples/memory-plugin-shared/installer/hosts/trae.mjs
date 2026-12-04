/**
 * Install step for TRAE and TRAE CN.
 *
 * Both use the `trae` host templates; the client id (and so the integration
 * directory, hooks file and skills) is the harness id. Behaviour reproduced:
 * install.sh:3075-3088 (MCP path), 3471-3484 (install), 2909-2921
 * (uninstall), 3616-3649 (validate), 4065 (plan). TRAE has no CLI, so there
 * is no version floor and nothing to report as not done.
 *
 * Windows (host-trae.md): hooks stay in %USERPROFILE%\.<id>\hooks.json, MCP
 * moves to %APPDATA%\Trae[ CN]\User\mcp.json (catalog paths.mcp), and the hook
 * command is the PowerShell literal registrations.mjs renders.
 */

import * as hostJsonConfig from "../../lib/install/host-json-config.mjs";
import { createConfigHost, restartNext, writeConfigs } from "./cursor.mjs";

/**
 * Where install.sh run through Git Bash (the OpenViking Helper on Windows)
 * put the MCP entry: $HOME/.<id>/mcp.json, a file TRAE on Windows does not
 * read (host-trae.md §5). Our entry there is dead; install and uninstall take
 * it out. Null on macOS/Linux, where that path is the real one or unused.
 */
export function legacyMcpPath(ctx, sel) {
  if (!ctx.platform.isWindows) return null;
  const legacy = ctx.platform.path.join(ctx.platform.home, `.${sel.id}`, "mcp.json");
  return ctx.platform.samePath(legacy, sel.paths.mcp) ? null : legacy;
}

/** The legacy file when it exists, for the plan and the clean-up. */
function existingLegacyMcp(ctx, sel) {
  const legacy = legacyMcpPath(ctx, sel);
  return legacy && ctx.exists(legacy) ? legacy : null;
}

/**
 * Remove our entry from the legacy file. A file that cannot be parsed is the
 * user's to fix; it never stops the install or the uninstall.
 */
function removeLegacyMcp(ctx, sel) {
  const legacy = existingLegacyMcp(ctx, sel);
  if (!legacy) return;
  try {
    hostJsonConfig.removeHostJsonConfigs({ mcpPath: legacy, os: ctx.platform.os });
  } catch (error) {
    ctx.warn(error?.message || String(error));
  }
}

const productLabel = (sel) => (sel.id === "trae-cn" ? "TRAE CN" : "TRAE");

export default createConfigHost({
  ids: ["trae", "trae-cn"],
  kind: "trae",
  adoptSkills: true,
  sessionStart: { key: "SessionStart", arg: "session-start" },
  planPaths: (ctx, sel) => [
    sel.paths.hooks, sel.paths.mcp, ctx.paths.integration(sel.id),
    ...[existingLegacyMcp(ctx, sel)].filter(Boolean),
  ],
  configFiles: (ctx, sel) => ({ hooks: sel.paths.hooks, mcp: sel.paths.mcp }),
  writeConfigs(ctx, sel, root) {
    writeConfigs(ctx, { kind: "trae", clientId: sel.id, hooksPath: sel.paths.hooks, mcpPath: sel.paths.mcp, root });
    removeLegacyMcp(ctx, sel);
  },
  afterSkills(ctx, sel) {
    // Not localized in install.sh either (install.sh:3481-3483).
    ctx.info(`${sel.id} hooks: ${sel.paths.hooks}`);
    ctx.info(`${sel.id} MCP: ${sel.paths.mcp}`);
    ctx.info(`${sel.id} skills: ${sel.paths.skills}`);
  },
  removeConfigs(ctx, sel) {
    hostJsonConfig.removeHostJsonConfigs({ hooksPath: sel.paths.hooks, mcpPath: sel.paths.mcp, os: ctx.platform.os });
    removeLegacyMcp(ctx, sel);
  },
  removedMessage: (ctx, sel) => (sel.id === "trae-cn"
    ? ctx.t("Removed TRAE CN OpenViking hooks, MCP config and skills.", "已移除 TRAE CN OpenViking hooks、MCP 配置与 skill。")
    : ctx.t("Removed TRAE OpenViking hooks, MCP config and skills.", "已移除 TRAE OpenViking hooks、MCP 配置与 skill。")),
  next: (ctx, sel) => restartNext(ctx, productLabel(sel)),
});
