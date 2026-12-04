/**
 * Install step for Kimi Code.
 * Behaviour to reproduce: install.sh:3265-3315 (install),
 * :2974-3004 (uninstall), :3698-3729 (validate), :4229-4232 (next steps).
 * Interface: ./index.mjs HostModule.
 *
 * Kimi gets a self-contained native plugin: the assembled runtime plus the
 * manifest kimi.plugin.json, handed to lib/install/kimicode-plugin.mjs, which
 * copies it to <KIMI_CODE_HOME>/plugins/managed/openviking-memory and records
 * it in plugins/installed.json. The manifest is the same on every OS: Kimi
 * runs each hook through cmd.exe on Windows (sh elsewhere) with the plugin
 * root as cwd, so `node ./agent-integrations/...` needs no quoting
 * (@moonshot-ai/kimi-code 2.9.0 dist/main.mjs: runHook spawns with
 * shell: true, plugin hooks get cwd: record.root).
 */

import fs from "node:fs";

import {
  BusyDirectoryError,
  installLibFile,
  isBusyOutput,
  nodeCheck,
  nodeCommandHint,
  quitAndRerun,
  replaceDir,
  rerunText,
  restoreAside,
  sharedSteps,
  uninstallCommand,
  validationResult,
} from "./opencode.mjs";
import { runRegistration } from "../host-shell.mjs";

const PLUGIN_ID = "openviking-memory";
// Files of the generic plugin root a Kimi bundle does not carry (install.sh:3276).
const DROPPED_ROOT_FILES = ["README.md", "README_CN.md", "DESIGN.md", "plugin.json"];

/** Where the managed copy lives. */
export function kimiPluginRoot(platform, kimiHome) {
  return platform.path.join(kimiHome, "plugins", "managed", PLUGIN_ID);
}

/**
 * Whether Kimi's registry lists the plugin: "yes", "no" or "invalid"
 * (install.sh:2977-2991). A managed directory counts as installed even when
 * the registry is unreadable: install.sh:2991 then hands the registry to the
 * helper, which decides.
 */
export function kimiInstallState(ctx, kimiHome) {
  if (ctx.exists(kimiPluginRoot(ctx.platform, kimiHome))) return "yes";
  const text = ctx.readText(ctx.platform.path.join(kimiHome, "plugins", "installed.json"));
  if (text === null) return "no";
  try {
    const value = JSON.parse(text);
    return Array.isArray(value.plugins) && value.plugins.some((plugin) => plugin?.id === PLUGIN_ID) ? "yes" : "no";
  } catch {
    return "invalid";
  }
}

/** Whether the user switched the plugin off in Kimi (install.sh:3719-3722). */
function switchedOff(ctx, kimiHome) {
  try {
    const plugins = JSON.parse(ctx.readText(ctx.platform.path.join(kimiHome, "plugins", "installed.json")) || "{}").plugins || [];
    return plugins.some((plugin) => plugin?.id === PLUGIN_ID && plugin.enabled === false);
  } catch {
    return false;
  }
}

/**
 * The hooks Kimi runs, from the installed manifest: cmd.exe on Windows, sh
 * elsewhere, with the plugin root as cwd.
 */
export function kimiRegistrations(platform, manifest, pluginRoot) {
  const form = platform.isWindows ? "cmd" : "sh";
  const hooks = (manifest.hooks || []).map((hook) => ({
    host: "kimicode", client: "kimicode", role: "hook", event: hook.event,
    ...(hook.matcher ? { matcher: hook.matcher } : {}),
    form, command: hook.command, cwd: pluginRoot, timeoutMs: (hook.timeout || 30) * 1000,
  }));
  const mcp = Object.values(manifest.mcpServers || {}).map((server) => ({
    host: "kimicode", client: "kimicode", role: "mcp", event: "", form: "exec",
    command: server.command, args: server.args || [], env: server.env || {}, cwd: pluginRoot,
  }));
  return [...hooks, ...mcp];
}

export function createKimicodeHost(deps = sharedSteps) {
  const persistedDir = (ctx) => ctx.platform.path.join(ctx.paths.integration("kimicode"), "lib", "install");

  return {
    ids: ["kimicode"],

    plan(ctx, sel) {
      ctx.plan({ harness: sel.id, label: sel.label, paths: [sel.paths.plugins, ctx.paths.integration("kimicode")] });
    },

    async install(ctx, sel) {
      const p = ctx.platform.path;
      // The release bundle is fetched on first use after the confirmation (install.sh:2195).
      await ctx.bundle?.ensure();
      const bundle = p.join(ctx.paths.agentIntegrations, `kimicode-bundle.${process.pid}`);
      ctx.remove(bundle);
      ctx.mkdir(bundle);
      let aside = null;
      const persisted = persistedDir(ctx);
      try {
        const root = await deps.assembleAgentIntegration(ctx, { host: "kimicode", destName: "kimicode", bundleRoot: bundle });
        for (const name of DROPPED_ROOT_FILES) ctx.remove(p.join(root, name));
        const hostDir = p.join(root, "hosts", "kimicode");
        ctx.copyDir(p.join(hostDir, "kimi.plugin.json"), p.join(bundle, "kimi.plugin.json"));
        // The manifest names ./skills/, resolved from the plugin root.
        ctx.copyDir(p.join(root, "skills"), p.join(bundle, "skills"));
        ctx.remove(p.join(root, "skills"));
        // The host's modules stay; its manifest and skills now live at the bundle root.
        for (const name of fs.readdirSync(hostDir)) {
          if (!name.endsWith(".mjs")) ctx.remove(p.join(hostDir, name));
        }

        // The helper uninstall needs later is kept outside the plugin, swapped
        // in whole so a failed install leaves the previous one (install.sh:3290-3306).
        const staged = `${persisted}.tmp.${process.pid}`;
        ctx.remove(staged);
        ctx.mkdir(staged);
        ctx.copyDir(installLibFile("kimicode-plugin.mjs"), p.join(staged, "kimicode-plugin.mjs"));
        aside = replaceDir(ctx, staged, persisted, { aside: `${persisted}.previous.${process.pid}`, keepAside: true });

        const result = await ctx.runNode(p.join(persisted, "kimicode-plugin.mjs"), ["install", sel.paths.home, bundle]);
        if (result.status !== 0) {
          restoreAside(ctx, aside, persisted);
          aside = null;
          if (isBusyOutput(ctx.platform, result.stderr)) {
            ctx.notDone(quitAndRerun(ctx, "Kimi Code", kimiPluginRoot(ctx.platform, sel.paths.home)));
            return { status: "failed" };
          }
          // The helper's own error, as install.sh leaves it on stderr (install.sh:3307).
          ctx.stderr(result.stderr || `${result.error?.message || "kimicode-plugin.mjs install failed"}\n`);
          return { status: "failed", fatal: true };
        }
      } catch (error) {
        if (aside) restoreAside(ctx, aside, persisted);
        aside = null;
        if (!(error instanceof BusyDirectoryError)) throw error;
        ctx.notDone(quitAndRerun(ctx, "Kimi Code", error.dir));
        return { status: "failed" };
      } finally {
        if (aside) ctx.remove(aside);
        ctx.remove(bundle);
      }
      ctx.info(`${ctx.t("Kimi Code native plugin installed:", "Kimi Code 原生插件已安装：")} ${PLUGIN_ID}`);
      return { status: "done" };
    },

    async uninstall(ctx, sel) {
      const kimiHome = sel.paths.home;
      const state = kimiInstallState(ctx, kimiHome);
      if (state === "invalid") {
        ctx.error(ctx.t("Kimi Code plugin registry is invalid; refusing to overwrite it.", "Kimi Code 插件注册表无效，拒绝覆盖。"));
        return { status: "failed", fatal: true };
      }
      if (state === "yes") {
        const helper = ctx.platform.path.join(persistedDir(ctx), "kimicode-plugin.mjs");
        if (!ctx.exists(helper)) {
          ctx.error(ctx.t("Kimi Code uninstall runtime is missing.", "Kimi Code 卸载运行时缺失。"));
          return { status: "failed", fatal: true };
        }
        const result = await ctx.runNode(helper, ["remove", kimiHome]);
        if (result.status !== 0) {
          // The helper stays so the uninstall can simply run again.
          if (isBusyOutput(ctx.platform, result.stderr)) {
            ctx.notDone(quitAndRerun(ctx, "Kimi Code", kimiPluginRoot(ctx.platform, kimiHome), { uninstall: true }));
            return { status: "failed" };
          }
          ctx.stderr(result.stderr || "kimicode-plugin.mjs remove failed\n");
          return { status: "failed", fatal: true };
        }
      }
      ctx.remove(ctx.paths.integration("kimicode"));
      ctx.info(ctx.t("Removed the native Kimi Code plugin.", "已移除 Kimi Code 原生插件。"));
      return { status: "done" };
    },

    async validate(ctx, sel) {
      const { platform } = ctx;
      const p = platform.path;
      const kimiHome = sel.paths.home;
      const root = kimiPluginRoot(platform, kimiHome);
      const runtime = p.join(root, "agent-integrations", "kimicode");
      const helper = p.join(persistedDir(ctx), "kimicode-plugin.mjs");
      const files = [
        p.join(root, "kimi.plugin.json"),
        p.join(runtime, "scripts", "hook.mjs"),
        p.join(runtime, "scripts", "uri-guard.mjs"),
        p.join(runtime, "servers", "mcp-proxy.mjs"),
        p.join(root, "skills", "openviking-memory", "SKILL.md"),
        p.join(runtime, "lib", "agent-hook-runtime.mjs"),
      ];
      const problems = [];
      const verified = ctx.exists(helper)
        && (await ctx.runNode(helper, ["verify", kimiHome], { readOnly: true })).status === 0
        && files.every((file) => ctx.exists(file));
      if (!verified) {
        const message = `kimicode: ${ctx.t("native plugin installation is incomplete", "原生插件安装不完整")}`;
        ctx.warn(message);
        return validationResult([message], true);
      }
      let agentFatal = false;
      if (!await nodeCheck(ctx, p.join(runtime, "scripts", "hook.mjs"))) {
        problems.push(`kimicode: node --check ${p.join(runtime, "scripts", "hook.mjs")}`);
        agentFatal = true;
      }
      if (!await smoke(ctx, root, runtime)) {
        const message = `kimicode: ${ctx.t("installed Hook runtime failed its smoke test", "已安装的 Hook 运行时 smoke test 失败")}`;
        ctx.warn(message);
        problems.push(message);
        agentFatal = true;
      }
      ctx.info(`kimicode: ${ctx.t("native plugin installed (Hooks + MCP + skills)", "原生插件已安装（Hooks + MCP + skills）")}`);
      // A note, not a problem: install.sh:3719-3724 warns but keeps ok=1, so no
      // "Validation reported issues" line follows.
      if (switchedOff(ctx, kimiHome)) {
        ctx.warn(`kimicode: ${ctx.t(
          "the plugin is switched off in Kimi Code and stays off; switch it on there to use it",
          "插件在 Kimi Code 中处于关闭状态，升级后仍保持关闭；需要在 Kimi Code 中打开才会生效",
        )}`);
      }
      return validationResult(problems, agentFatal);
    },

    nextSteps(ctx, sel) {
      const doctor = ctx.platform.path.join(kimiPluginRoot(ctx.platform, sel.paths.home), "agent-integrations", "kimicode", "scripts", "ov-memory-doctor.mjs");
      return {
        harness: sel.id,
        title: "Kimi Code",
        next: ctx.t("start a new session (not /reload)", "新建会话（不要用 /reload）"),
        updates: rerunText(ctx),
        verify: nodeCommandHint(ctx, doctor),
        uninstall: uninstallCommand(ctx, "kimicode"),
      };
    },

    registrations(ctx, sel) {
      const root = kimiPluginRoot(ctx.platform, sel.paths.home);
      const text = ctx.readText(ctx.platform.path.join(root, "kimi.plugin.json"));
      return text ? kimiRegistrations(ctx.platform, JSON.parse(text), root) : [];
    },
  };
}

/**
 * The SessionStart smoke test. POSIX runs the hook by absolute path with the
 * installer's Node, as install.sh:3712-3713 does. Windows runs the manifest's
 * command the way Kimi does (cmd.exe, cwd = plugin root), which also proves
 * that `node` is on PATH for Kimi's hooks.
 */
async function smoke(ctx, root, runtime) {
  const env = { OPENVIKING_MEMORY_ENABLED: "0" };
  if (!ctx.platform.isWindows) {
    const result = await ctx.runCli(ctx.platform.execPath, [ctx.platform.path.join(runtime, "scripts", "hook.mjs"), "session-start", "kimicode"],
      { input: "{}", env: { HOME: ctx.platform.home, ...env }, readOnly: true });
    return result.status === 0;
  }
  const manifest = JSON.parse(ctx.readText(ctx.platform.path.join(root, "kimi.plugin.json")) || "{}");
  const sessionStart = kimiRegistrations(ctx.platform, manifest, root).find((reg) => reg.role === "hook" && reg.event === "SessionStart");
  if (!sessionStart) return false;
  const result = await runRegistration(sessionStart, { platform: ctx.platform, stdin: "{}", env });
  return result.code === 0;
}

export default createKimicodeHost();
