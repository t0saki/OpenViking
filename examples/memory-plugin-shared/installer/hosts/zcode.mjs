/**
 * Install step for ZCode.
 *
 * ZCode reads hooks from ~/.zcode/cli/config.json → hooks.events and MCP
 * servers from mcp.servers, so the rendered ~/.zcode/hooks.json and
 * ~/.zcode/mcp.json are an intermediate step folded into config.json.
 * Behaviour reproduced: install.sh:3112-3140 (install), 2921-2971
 * (uninstall, its inline Node lifted into `cleanZcodeConfig`). Windows: the
 * renderer writes the `process` runner form (no shell,
 * `timeoutMs`, absolute forward-slash paths), and the same fold applies. The
 * intermediate files stay on win32 too: integration.json records them as the
 * hook and MCP configs, as on POSIX. ZCode is a desktop app with no version
 * command install.sh reads, so there is no version floor to check.
 */

import * as hostJsonConfig from "../../lib/install/host-json-config.mjs";
import { createConfigHost, restartNext, writeConfigs } from "./cursor.mjs";

/**
 * config.json without this installer's hook groups and MCP server
 * (install.sh:2934-2967), or null when there is nothing safe to write: an
 * absent, malformed or non-object config is never overwritten.
 *
 * A hook group is ours when it carries the "openviking-memory" tag, as
 * install.sh decides it. The win32 `process` form has no env and no comment
 * to carry that tag, so there `ownsHook` (the path marker) decides too.
 *
 * @param {string|null} text  config.json's content
 * @param {{isWindows: boolean, ownsHook?: (value: unknown) => boolean}} options
 */
export function cleanZcodeConfig(text, { isWindows, ownsHook = hostJsonConfig.ownsHook }) {
  if (text === null || text === undefined) return null;
  let config;
  try {
    config = JSON.parse(text);
  } catch {
    return null;
  }
  if (typeof config !== "object" || config === null || Array.isArray(config)) return null;
  const ours = (group) => JSON.stringify(group).includes("openviking-memory") || (isWindows && ownsHook(group));
  if (config.hooks?.events) {
    for (const [event, handlers] of Object.entries(config.hooks.events)) {
      config.hooks.events[event] = (Array.isArray(handlers) ? handlers : []).filter((group) => !ours(group));
      if (config.hooks.events[event].length === 0) delete config.hooks.events[event];
    }
    if (Object.keys(config.hooks.events).length === 0) delete config.hooks.events;
  }
  // The MCP server goes only when it is ours (carries the tag in its env).
  if (config.mcp?.servers?.openviking && JSON.stringify(config.mcp.servers.openviking).includes("openviking-memory")) {
    delete config.mcp.servers.openviking;
    if (Object.keys(config.mcp.servers).length === 0) delete config.mcp.servers;
    if (Object.keys(config.mcp).length === 0) delete config.mcp;
  }
  return `${JSON.stringify(config, null, 2)}\n`;
}

export default createConfigHost({
  ids: ["zcode"],
  kind: "zcode",
  sessionStart: { key: "SessionStart", arg: "session-start" },
  planPaths: (ctx, sel) => [sel.paths.config, sel.paths.hooks, sel.paths.mcp, ctx.paths.integration("zcode")],
  configFiles: (ctx, sel) => ({ hooks: sel.paths.config, mcp: sel.paths.config }),
  writeConfigs(ctx, sel, root) {
    ctx.mkdir(ctx.platform.path.dirname(sel.paths.config));
    writeConfigs(ctx, { kind: "zcode", clientId: "zcode", hooksPath: sel.paths.hooks, mcpPath: sel.paths.mcp, root });
    try {
      // `os`: on win32 the rewrite retries a rename ZCode briefly blocks by holding config.json open.
      hostJsonConfig.mergeZcodeConfig({
        configPath: sel.paths.config, hooksPath: sel.paths.hooks, mcpPath: sel.paths.mcp, os: ctx.platform.os,
      });
    } catch (error) {
      // install.sh prints the helper's own error, then this warning, and stops (install.sh:3133-3134).
      ctx.stderr(`${error?.message || String(error)}\n`);
      ctx.warn(ctx.t("Failed to merge ZCode config", "ZCode 配置合并失败"));
      throw Object.assign(new Error("ZCode config merge failed"), { reported: true });
    }
  },
  afterSkills(ctx, sel) {
    const { t } = ctx;
    ctx.info(`${t("ZCode hooks installed:", "ZCode hooks 已安装：")} ${sel.paths.config} (hooks.events)`);
    ctx.info(`${t("ZCode MCP installed:", "ZCode MCP 已安装：")} ${sel.paths.config} (mcp.servers)`);
    ctx.info(`${t("ZCode skills installed:", "ZCode skill 已安装：")} ${sel.paths.skills}`);
  },
  removeConfigs(ctx, sel) {
    // install.sh runs this cleanup with `|| true`: a problem here never stops the uninstall.
    try {
      const cleaned = cleanZcodeConfig(ctx.readText(sel.paths.config), { isWindows: ctx.platform.isWindows });
      // install.sh renames a fresh file over it (install.sh:2963-2965), so the mode is 0644 less the umask.
      if (cleaned !== null) ctx.writeText(sel.paths.config, cleaned, { mode: 0o644 });
    } catch {}
    // The intermediate files the install rendered.
    ctx.remove(sel.paths.hooks);
    ctx.remove(sel.paths.mcp);
  },
  removedMessage: (ctx) => ctx.t("Removed ZCode OpenViking hooks, MCP config and skills.", "已移除 ZCode OpenViking hooks、MCP 配置与 skill。"),
  next: (ctx) => restartNext(ctx, "ZCode"),
});
