/**
 * Install step for CodeBuddy Code: a local marketplace installed through
 * `codebuddy plugin ...`.
 *
 * Lifted from install.sh (104af1ba9): :4376 install, :3006 uninstall, :3765
 * validate, :4089-4091 plan, :4241-4244 next steps, :637 detection; the shared
 * work is in ../steps/marketplace-host.mjs. install.sh has no CodeBuddy
 * version floor, so neither does this step.
 *
 * Windows (read from @tencent-ai/codebuddy-code 2.188.1, dist/codebuddy.js):
 *  - The staged hooks carry the absolute plugin path, double-quoted with
 *    forward slashes, because CodeBuddy turns ${CODEBUDDY_PLUGIN_ROOT} into an
 *    MSYS `/c/...` path that node cannot open (enrichPluginHookConfigs with
 *    windowsPathToUnix). That
 *    command is valid in Git Bash and in PowerShell, whichever CodeBuddy
 *    picks; a plugin path that would change inside double quotes is refused.
 *  - The MCP entry keeps ${CODEBUDDY_PLUGIN_ROOT}: CodeBuddy substitutes it
 *    there as a native path and spawns without a shell (enrichWithPluginEnvironment).
 *  - CODEBUDDY_CONFIG_DIR moves the config dir
 *    (https://www.codebuddy.ai/docs/cli/installation). install.sh
 *    ignores it on POSIX, so POSIX keeps ~/.codebuddy for parity.
 */

import { UnsafePathError, renderMarketplaceHooks } from "../../lib/install/registrations.mjs";
import { runRegistration } from "../host-shell.mjs";
import {
  doctorCommand, installMarketplaceHost, marketplacePaths, marketplaceRegistrations,
  uninstallCommand, uninstallMarketplaceHost, validateMarketplaceHost,
} from "../steps/marketplace-host.mjs";

const HOST = "codebuddy";
const CLI = "codebuddy";
const LABEL = "CodeBuddy Code";

// The smallest hooks template the shared renderer accepts for CodeBuddy.
const PROBE_TEMPLATE = Object.freeze({
  hooks: { SessionStart: [{ hooks: [{ type: "command", command: "node ${CODEBUDDY_PLUGIN_ROOT}/x.mjs" }] }] },
});

/**
 * CodeBuddy's config dir: `CODEBUDDY_CONFIG_DIR` on win32 when it is an
 * absolute path (https://www.codebuddy.ai/docs/cli/installation), else the catalog's `~/.codebuddy`
 * (install.sh:3006 passes "$HOME/.codebuddy").
 */
export function configDir(platform, sel) {
  if (platform.isWindows) {
    const custom = platform.expandHome(platform.getEnv("CODEBUDDY_CONFIG_DIR") || "");
    if (custom && platform.path.isAbsolute(custom)) return platform.path.normalize(custom);
  }
  return sel.paths.home || platform.path.join(platform.home, ".codebuddy");
}

/**
 * Whether the plugin root can go into CodeBuddy's double-quoted hook command
 * on this OS. Asks the shared renderer itself, so the rule is the one that
 * writes the file (lib/install/registrations.mjs renderMarketplaceHooks).
 */
export function pluginRootIsSafe(platform, pluginRoot) {
  try {
    renderMarketplaceHooks({ host: HOST, os: platform.os, template: PROBE_TEMPLATE, pluginDir: pluginRoot });
    return true;
  } catch (error) {
    if (error instanceof UnsafePathError) return false;
    throw error;
  }
}

function unsafeRoot(ctx) {
  const { pluginRoot } = marketplacePaths(ctx.platform, HOST);
  return pluginRootIsSafe(ctx.platform, pluginRoot) ? null : pluginRoot;
}

export default {
  ids: [HOST],

  plan(ctx, sel) {
    const plugins = ctx.platform.path.join(configDir(ctx.platform, sel), "plugins");
    const entry = { harness: HOST, label: LABEL, paths: [plugins, ctx.paths.integration(HOST)] };
    if (unsafeRoot(ctx)) {
      entry.note = ctx.t(
        "Skipped: the OpenViking folder path contains \", `, $ or a typographic double quote, which CodeBuddy's hook shell would change.",
        "将跳过：OpenViking 目录路径含有 \"、`、$ 或中文双引号，CodeBuddy 的 hook shell 会改写它。",
      );
    }
    ctx.plan(entry);
  },

  install(ctx) {
    const unsafe = unsafeRoot(ctx);
    if (unsafe) {
      // Refused before the bundle download, so nothing is staged.
      ctx.notDone(ctx.t(
        `${LABEL} runs its hooks through a shell, so its plugin path cannot contain ", \`, $ or a typographic double quote: ${unsafe}. Set OPENVIKING_HOME to a folder without them and re-run this installer.`,
        `${LABEL} 通过 shell 运行 hook，插件路径中不能含有 "、\`、$ 或中文双引号：${unsafe}。请把 OPENVIKING_HOME 设为不含这些字符的目录后重新运行本安装脚本。`,
      ));
      return { status: "skipped" };
    }
    return installMarketplaceHost(ctx, { host: HOST, clis: [CLI] });
  },

  uninstall(ctx, sel) {
    return uninstallMarketplaceHost(ctx, { host: HOST, cli: CLI, configDir: configDir(ctx.platform, sel) });
  },

  validate(ctx) {
    return validateMarketplaceHost(ctx, { host: HOST, clis: [CLI], runRegistration });
  },

  nextSteps(ctx) {
    const { runtime } = marketplacePaths(ctx.platform, HOST);
    return {
      harness: HOST,
      title: LABEL,
      next: ctx.t("run /reload-plugins or start a new session", "运行 /reload-plugins 或新建会话"),
      updates: ctx.t("re-run this installer", "重新运行本安装脚本"),
      verify: doctorCommand(ctx.platform, ctx.platform.path.join(runtime, "scripts", "ov-memory-doctor.mjs")),
      uninstall: uninstallCommand(ctx, HOST),
    };
  },

  /** The staged plugin's hooks and MCP server, once installed. */
  registrations(ctx) {
    const { pluginRoot } = marketplacePaths(ctx.platform, HOST);
    const hooksText = ctx.readText(ctx.platform.path.join(pluginRoot, "hooks", "hooks.json"));
    if (hooksText === null) return [];
    const mcpText = ctx.readText(ctx.platform.path.join(pluginRoot, ".mcp.json"));
    return marketplaceRegistrations({ host: HOST, platform: ctx.platform, hooksText, mcpText });
  },
};
