/**
 * Install step for Antigravity (the app and the agy CLI).
 * Behaviour to reproduce: install.sh:3165-3263 (install,
 * a lifted Node heredoc), :3013-3032 (uninstall), :3730-3764 (validate),
 * :4233-4236 (next steps). Interface: ./index.mjs HostModule.
 *
 * Antigravity loads plugins from directories under ~/.gemini/config/plugins:
 * plugin.json, a hooks.json whose top-level key names the plugin, an optional
 * mcp_config.json and skills/. The directory is the installer's alone, so it
 * is written whole instead of merged into user files.
 *
 * POSIX keeps install.sh's hook literal (env prefix, single-quoted absolute
 * paths). Windows runs each hook through cmd.exe with the plugin directory as
 * cwd (https://antigravity.google/docs/build-plugins.md), so the literal is
 * `node ./scripts/hook.mjs <event> antigravity`: no quotes, no paths, no env
 * prefix. ./scripts/hook.mjs is a small launcher in the plugin directory that
 * sets the integration identity and imports the installed runtime by file URL.
 */


import { ownsHook } from "../../lib/install/host-json-config.mjs";
import { antigravityLauncher, renderAntigravityPlugin as renderPluginFiles } from "../../lib/install/registrations.mjs";
import { stripJsonc } from "../../lib/install/jsonc-edit.mjs";
import { runRegistration } from "../host-shell.mjs";
import { isTransientNodeLink } from "../platform.mjs";
import { versionAtLeast } from "./pi.mjs";
import {
  BusyDirectoryError,
  nodeCheck,
  nodeCommandHint,
  quitAndRerun,
  removeDir,
  replaceDir,
  rerunText,
  sharedSteps,
  uninstallCommand,
  validationResult,
} from "./opencode.mjs";

const PLUGIN_ID = "openviking-memory";
const CLIENT = "antigravity";
// First releases that pass a quoted hook command to cmd.exe intact: agy
// 1.5.8 and the app 2.33.0 (https://antigravity.google/docs/changelog.md).
// Only the quoted node.exe fallback needs them.
const AGY_QUOTED_COMMAND_MIN = "1.5.8";
const APP_QUOTED_COMMAND_MIN = "2.33.0";

/**
 * The launcher Windows hooks start, from the shared
 * renderer; `target` is the file URL of the installed script.
 */
export function launcherSource({ version, target }) {
  return antigravityLauncher({ version, targetUrl: target });
}

/**
 * Render the plugin directory's generated files through the shared renderer
 * (lib/install/registrations.mjs, which the goldens and the Windows replay
 * pin), plus the registrations validation smoke-runs.
 *
 * @param {object} options
 * @param {object} options.platform    createPlatform() result
 * @param {object} options.template    hosts/antigravity/hooks.json
 * @param {string} options.root        installed runtime (<ovHome>/agent-integrations/antigravity)
 * @param {string} options.pluginDir   ~/.gemini/config/plugins/openviking-memory
 * @param {string} options.nodeBin     the installer's node
 * @param {string} options.version     plugin version
 * @param {boolean} [options.nodeOnPath] win32: `node` resolves on PATH, so the hook literal names it bare
 * @returns {{hooks: object, mcp: object, launchers: Record<string,string>, registrations: object[]}}
 *   launchers: relative path (forward slashes) → source, win32 only
 */
export function renderAntigravityPlugin({ platform, template, root, pluginDir, nodeBin, version, nodeOnPath = true }) {
  const { hooks, mcp, launchers } = renderPluginFiles({
    os: platform.os, root, nodeBin, version, template, withMcp: true, bareNode: nodeOnPath,
  });
  const registrations = [];
  const record = (event, handler, matcher) => registrations.push({
    host: CLIENT, client: CLIENT, role: "hook", event, ...(matcher ? { matcher } : {}),
    form: platform.isWindows ? "cmd" : "sh", command: handler.command, cwd: pluginDir, timeoutMs: (handler.timeout || 30) * 1000,
  });
  // PreToolUse groups its handlers under a matcher; the other events list them flat.
  for (const events of Object.values(hooks)) {
    for (const [event, handlers] of Object.entries(events)) {
      for (const handler of handlers) {
        if (Array.isArray(handler.hooks)) for (const inner of handler.hooks) record(event, inner, handler.matcher);
        else record(event, handler);
      }
    }
  }
  const server = mcp.mcpServers.openviking;
  registrations.push({ host: CLIENT, client: CLIENT, role: "mcp", event: "", form: "exec", command: server.command, args: server.args, env: server.env });
  return { hooks, mcp, launchers, registrations };
}

/**
 * Whether the user's own mcp_config.json already has an OpenViking server: a
 * second would hand the model every tool twice, and the manual steps this
 * installer replaced named no key for it, so any name that mentions
 * OpenViking counts (install.sh:3204-3211).
 */
export function userHasOpenVikingServer(text) {
  try {
    const servers = JSON.parse(stripJsonc(text || "")).mcpServers || {};
    return Object.keys(servers).some((name) => /openviking/iu.test(name));
  } catch {
    return false;
  }
}

/** Whether the plugin directory is ours (install.sh:3183-3187); a hooks.json we cannot read is not. */
function ownsPluginDir(ctx, pluginDir) {
  const hooksFile = ctx.platform.path.join(pluginDir, "hooks.json");
  if (!ctx.exists(hooksFile)) return false;
  try {
    return ownsHook(ctx.readJson(hooksFile));
  } catch {
    return false;
  }
}

/** The first `x.y.z` in a `--version` output, or null. */
export function parseVersion(text) {
  return /(\d+\.\d+\.\d+)/u.exec(String(text || ""))?.[1] || null;
}

/**
 * What to tell the user about the quoted node.exe fallback (win32, `node` not
 * on PATH), which needs agy 1.5.8 / the app 2.33.0 (see above): a
 * Not-done item when agy is known to be older, a note when the version could
 * not be read (no agy, only the app; or agy did not answer), nothing when
 * `node` is on PATH or agy is new enough.
 *
 * @returns {{kind: "notDone"|"info", text: string} | null}
 */
export function quotedNodeNotice(ctx, { nodeOnPath, agyVersion }) {
  if (nodeOnPath) return null;
  if (agyVersion && versionAtLeast(agyVersion, AGY_QUOTED_COMMAND_MIN)) return null;
  if (agyVersion) {
    return { kind: "notDone", text: ctx.t(
      `Antigravity runs the hooks with the full path of node.exe because Node.js is not on PATH; that needs agy ${AGY_QUOTED_COMMAND_MIN} or newer (found ${agyVersion}) or the Antigravity app ${APP_QUOTED_COMMAND_MIN} or newer. Update agy, or add Node.js to PATH, and run the installer again.`,
      `Node.js 不在 PATH 中，Antigravity 会用 node.exe 的完整路径运行 hook；这需要 agy ${AGY_QUOTED_COMMAND_MIN} 或更新版本（当前 ${agyVersion}），或 Antigravity app ${APP_QUOTED_COMMAND_MIN} 或更新版本。请升级 agy，或把 Node.js 加入 PATH，然后重新运行本安装脚本。`,
    ) };
  }
  return { kind: "info", text: ctx.t(
    `Antigravity runs the hooks with the full path of node.exe because Node.js is not on PATH; this works with the Antigravity app ${APP_QUOTED_COMMAND_MIN} or newer and agy ${AGY_QUOTED_COMMAND_MIN} or newer.`,
    `Node.js 不在 PATH 中，Antigravity 会用 node.exe 的完整路径运行 hook；Antigravity app ${APP_QUOTED_COMMAND_MIN} 及以上、agy ${AGY_QUOTED_COMMAND_MIN} 及以上版本支持这种方式。`,
  ) };
}

/**
 * Whether the hook literal may name `node` bare: always on POSIX; on win32
 * when PATH finds a node that is not an fnm per-shell link, which only
 * shells that ran `fnm env` have on PATH, so the Antigravity app cannot rely on it.
 */
export function antigravityFindsNode(platform) {
  if (!platform.isWindows) return true;
  const hit = platform.which("node");
  return Boolean(hit) && !isTransientNodeLink(hit);
}

/**
 * The next step: a new conversation; on win32 a restart first when this run
 * installed Node.js (install.ps1 sets OPENVIKING_NODE_SOURCE only then), since
 * an Antigravity already open keeps the PATH it started with.
 */
export function antigravityNext(ctx) {
  if (ctx.platform.isWindows && ctx.platform.getEnv("OPENVIKING_NODE_SOURCE")) {
    return ctx.t("restart Antigravity, then start a new conversation", "重启 Antigravity，然后开启新对话");
  }
  return ctx.t("start a new conversation in the Antigravity app or agy", "在 Antigravity app 或 agy 中新开一个对话");
}

/**
 * @param {object} [deps]
 * @param {Function} [deps.assembleAgentIntegration]  the shared assembly step
 * @param {() => Date} [deps.now]
 */
export function createAntigravityHost({ assembleAgentIntegration = sharedSteps.assembleAgentIntegration, now = () => new Date() } = {}) {
  // Per-run facts prepare() learns for install(); keyed by context so runs never share them.
  const runs = new WeakMap();
  const nodeOnPath = (ctx) => antigravityFindsNode(ctx.platform);

  return {
    ids: [CLIENT],

    /**
     * Windows without `node` on PATH falls back to a quoted node.exe path,
     * which older agy builds mangle. Ask agy for its
     * version now, read-only, so install() can say what to update.
     */
    async prepare(ctx) {
      const facts = { nodeOnPath: nodeOnPath(ctx), agyVersion: null };
      if (!facts.nodeOnPath && ctx.hasCli("agy")) {
        const result = await ctx.runCli("agy", ["--version"], { readOnly: true, timeoutMs: 15_000 });
        facts.agyVersion = result.status === 0 ? parseVersion(result.stdout) : null;
      }
      runs.set(ctx, facts);
    },

    plan(ctx, sel) {
      ctx.plan({ harness: sel.id, label: sel.label, paths: [sel.paths.plugin, ctx.paths.integration(CLIENT)] });
    },

    async install(ctx, sel) {
      const { platform } = ctx;
      const p = platform.path;
      const facts = runs.get(ctx) || { nodeOnPath: nodeOnPath(ctx), agyVersion: null };
      // The bundle is fetched on first use after the confirmation (install.sh:2195).
      await ctx.bundle?.ensure();
      const root = await assembleAgentIntegration(ctx, { host: CLIENT, destName: CLIENT });
      const pluginDir = sel.paths.plugin;
      const configDir = p.dirname(p.dirname(pluginDir));
      const version = ctx.readJson(p.join(root, "plugin.json")).version;
      // A directory of the same name that this installer did not write stays put.
      if (ctx.exists(pluginDir) && !ownsPluginDir(ctx, pluginDir)) {
        // Bare on stderr, as install.sh's inline Node writes it (install.sh:3185).
        ctx.stderr(`${ctx.t(`${pluginDir} exists and is not an OpenViking plugin; move it aside and re-run.`,
          `${pluginDir} 已存在且不是 OpenViking 插件；请先把它移到别处再重新运行。`)}\n`);
        return { status: "failed", fatal: true };
      }
      const hostDir = p.join(root, "hosts", CLIENT);
      const rendered = renderAntigravityPlugin({
        platform, template: ctx.readJson(p.join(hostDir, "hooks.json")), root, pluginDir,
        nodeBin: platform.nodeBin, version, nodeOnPath: facts.nodeOnPath,
      });
      const userHasServer = userHasOpenVikingServer(ctx.readText(sel.paths.userMcp));
      const capabilities = userHasServer ? ["hooks", "skills"] : ["hooks", "mcp", "skills"];

      // Stage beside plugins/, not in it, so an interrupted run leaves no second
      // plugin for Antigravity to load; the config directory keeps the rename on
      // one filesystem.
      const staged = p.join(configDir, `.${PLUGIN_ID}.${process.pid}.tmp`);
      ctx.remove(staged);
      ctx.mkdir(staged);
      ctx.copyDir(p.join(hostDir, "plugin.json"), p.join(staged, "plugin.json"));
      ctx.writeJson(p.join(staged, "hooks.json"), rendered.hooks, { mode: 0o600 });
      for (const [relative, source] of Object.entries(rendered.launchers)) {
        ctx.writeText(p.join(staged, ...relative.split("/")), source);
      }
      ctx.copyDir(p.join(root, "skills"), p.join(staged, "skills"));
      if (!userHasServer) ctx.writeJson(p.join(staged, "mcp_config.json"), rendered.mcp, { mode: 0o600 });
      try {
        replaceDir(ctx, staged, pluginDir, { aside: p.join(configDir, `.${PLUGIN_ID}.${process.pid}.previous`) });
      } catch (error) {
        ctx.remove(staged);
        if (!(error instanceof BusyDirectoryError)) throw error;
        ctx.notDone(quitAndRerun(ctx, "Antigravity", pluginDir));
        return { status: "failed" };
      }

      // Records about our own files stay native paths.
      const manifestPath = p.join(root, "integration.json");
      const previous = ctx.exists(manifestPath) ? ctx.readJson(manifestPath) : {};
      const stamp = now().toISOString();
      ctx.writeJson(manifestPath, {
        schemaVersion: 1,
        id: PLUGIN_ID,
        version,
        client: CLIENT,
        installMode: "managed-native",
        source: ctx.state.sourceMode,
        capabilities,
        hooksConfig: p.join(pluginDir, "hooks.json"),
        ...(userHasServer ? {} : { mcpConfig: p.join(pluginDir, "mcp_config.json") }),
        installedAt: previous.installedAt || stamp,
        updatedAt: stamp,
      });

      ctx.info(`${ctx.t("Antigravity plugin installed:", "Antigravity 插件已安装：")} ${pluginDir}`);
      if (userHasServer) {
        ctx.info(`${ctx.t("Kept the openviking MCP server you already configured; the plugin adds no second one:",
          "保留你已配置的 openviking MCP 服务，插件不再重复添加：")} ${sel.paths.userMcp}`);
      }
      const notice = quotedNodeNotice(ctx, facts);
      if (notice?.kind === "notDone") ctx.notDone(notice.text);
      else if (notice) ctx.info(notice.text);
      return { status: "done" };
    },

    async uninstall(ctx, sel) {
      const p = ctx.platform.path;
      const pluginDir = sel.paths.plugin;
      if (ctx.exists(pluginDir)) {
        if (!ownsPluginDir(ctx, pluginDir)) {
          ctx.warn(`${ctx.t("Left in place because OpenViking did not write it:", "不是 OpenViking 写入的，已保留：")} ${pluginDir}`);
        } else {
          try {
            removeDir(ctx, pluginDir, { aside: p.join(p.dirname(p.dirname(pluginDir)), `.${PLUGIN_ID}.${process.pid}.removed`) });
          } catch (error) {
            if (!(error instanceof BusyDirectoryError)) throw error;
            ctx.notDone(quitAndRerun(ctx, "Antigravity", pluginDir, { uninstall: true }));
            return { status: "failed" };
          }
        }
      }
      ctx.remove(ctx.paths.integration(CLIENT));
      ctx.info(ctx.t("Removed the Antigravity OpenViking plugin.", "已移除 Antigravity OpenViking 插件。"));
      return { status: "done" };
    },

    async validate(ctx, sel) {
      const { platform } = ctx;
      const p = platform.path;
      const pluginDir = sel.paths.plugin;
      const root = ctx.paths.integration(CLIENT);
      const sessionStart = sessionStartRegistration(ctx, pluginDir);
      // Scripts node must parse: the runtime's, plus on win32 the launchers the
      // hook commands start from the plugin directory.
      const scripts = [
        p.join(root, "scripts", "hook.mjs"),
        p.join(root, "scripts", "uri-guard.mjs"),
        p.join(root, "servers", "mcp-proxy.mjs"),
        ...(platform.isWindows ? [p.join(pluginDir, "scripts", "hook.mjs"), p.join(pluginDir, "scripts", "uri-guard.mjs")] : []),
      ];
      const files = [
        p.join(pluginDir, "plugin.json"),
        p.join(pluginDir, "skills", "openviking-memory", "SKILL.md"),
        ...scripts,
        p.join(root, "integration.json"),
        p.join(root, "lib", "agent-hook-runtime.mjs"),
      ];
      if (!sessionStart || !files.every((file) => ctx.exists(file))) {
        const message = `antigravity: ${ctx.t("plugin installation is incomplete", "插件安装不完整")}`;
        ctx.warn(message);
        return validationResult([message], true);
      }
      const problems = [];
      let agentFatal = false;
      for (const file of scripts) {
        if (!await nodeCheck(ctx, file)) {
          problems.push(`antigravity: node --check ${file}`);
          agentFatal = true;
        }
      }
      // The rendered command is checked by running it the way Antigravity
      // does, not by searching for a path (install.sh:3733-3752).
      const result = await runRegistration(sessionStart, { platform, stdin: "{}", env: { OPENVIKING_MEMORY_ENABLED: "0" } });
      if (result.code !== 0) {
        const message = `antigravity: ${ctx.t("installed Hook runtime failed its smoke test", "已安装的 Hook 运行时 smoke test 失败")}`;
        ctx.warn(message);
        problems.push(message);
        agentFatal = true;
      } else if (ctx.exists(p.join(pluginDir, "mcp_config.json"))) {
        ctx.info(`antigravity: ${ctx.t("plugin installed (Hooks + MCP + skills)", "插件已安装（Hooks + MCP + skills）")}`);
      } else {
        ctx.info(`antigravity: ${ctx.t("plugin installed (Hooks + skills; MCP from your own config)", "插件已安装（Hooks + skills；MCP 沿用你自己的配置）")}`);
      }
      return validationResult(problems, agentFatal);
    },

    nextSteps(ctx, sel) {
      return {
        harness: sel.id,
        title: "Antigravity",
        next: antigravityNext(ctx),
        updates: rerunText(ctx),
        verify: nodeCommandHint(ctx, ctx.platform.path.join(ctx.paths.integration(CLIENT), "scripts", "ov-memory-doctor.mjs")),
        uninstall: uninstallCommand(ctx, CLIENT),
      };
    },

    registrations(ctx, sel) {
      const text = ctx.readText(ctx.platform.path.join(sel.paths.plugin, "hooks.json"));
      if (!text) return [];
      return registrationsFromHooks(ctx.platform, JSON.parse(text), sel.paths.plugin);
    },
  };
}

/** Registrations for the hooks.json actually on disk. */
function registrationsFromHooks(platform, hooks, pluginDir) {
  const out = [];
  for (const [event, handlers] of Object.entries(hooks[PLUGIN_ID] || {})) {
    for (const handler of handlers) {
      for (const inner of Array.isArray(handler.hooks) ? handler.hooks : [handler]) {
        out.push({
          host: CLIENT, client: CLIENT, role: "hook", event, ...(handler.matcher ? { matcher: handler.matcher } : {}),
          form: platform.isWindows ? "cmd" : "sh", command: inner.command, cwd: pluginDir, timeoutMs: (inner.timeout || 30) * 1000,
        });
      }
    }
  }
  return out;
}

/**
 * The SessionStart hook as written, if it is the form this platform's
 * installer writes: POSIX carries the env prefix (install.sh:3738); Windows
 * runs the launcher in the plugin directory, which must exist.
 */
function sessionStartRegistration(ctx, pluginDir) {
  let hooks;
  try {
    hooks = JSON.parse(ctx.readText(ctx.platform.path.join(pluginDir, "hooks.json")) || "null");
  } catch {
    return null;
  }
  const registration = hooks ? registrationsFromHooks(ctx.platform, hooks, pluginDir).find((reg) => reg.event === "SessionStart") : null;
  if (!registration || typeof registration.command !== "string") return null;
  if (!ctx.platform.isWindows) return registration.command.includes("OPENVIKING_INTEGRATION_ID=") ? registration : null;
  return ctx.exists(ctx.platform.path.join(pluginDir, "scripts", "hook.mjs")) ? registration : null;
}

export default createAntigravityHost();
