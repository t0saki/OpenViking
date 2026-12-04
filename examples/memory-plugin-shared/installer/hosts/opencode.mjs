/**
 * Install step for OpenCode.
 * Behaviour to reproduce: host-opencode.md; install.sh:3490-3542 (install),
 * :3767-3794 (validate), :4249-4253 (next steps). Interface: ./index.mjs HostModule.
 *
 * OpenCode loads the plugin in-process from ~/.config/opencode/plugins, so the
 * registration is a file drop plus the `mcp.openviking` fallback entry in its
 * config; it is the same on every OS (host-opencode.md §2-§3).
 *
 * The second half of this file holds the few helpers the Antigravity, Kimi Code,
 * OpenCode, pi and CLI steps share (directory replacement that survives a busy
 * Windows directory, user command hints, `node --check`).
 */

import fs from "node:fs";
import { fileURLToPath } from "node:url";

import { updateOpencodeConfig } from "../../lib/install/jsonc-edit.mjs";
import { WriteBeforeConfirmError } from "../context.mjs";
import { DEFAULT_INSTALL_SITE } from "../catalog.mjs";
import { retryTransient } from "../platform.mjs";

// ---------------------------------------------------------------------------
// Helpers the in-process and CLI host steps share
// ---------------------------------------------------------------------------

/**
 * The shared install steps (`steps/agent-integration.mjs`),
 * loaded when first used so a host module imports cleanly before that file
 * exists and tests can pass their own.
 */
export const sharedSteps = Object.freeze({
  async assembleAgentIntegration(ctx, options) {
    const module = await import("../steps/agent-integration.mjs");
    return module.assembleAgentIntegration(ctx, options);
  },
  async syncSharedRuntime(ctx) {
    const module = await import("../steps/agent-integration.mjs");
    return module.syncSharedRuntime(ctx);
  },
});

/** The installer's own lib/install helper of that name (install.sh's require_install_lib_dir, sibling first). */
export function installLibFile(name) {
  return fileURLToPath(new URL(`../../lib/install/${name}`, import.meta.url));
}

/** A Windows directory another process holds open (an agent that is running). */
export class BusyDirectoryError extends Error {
  constructor(dir, cause) {
    super(`${dir} is in use: ${cause?.message || cause}`);
    this.name = "BusyDirectoryError";
    this.code = "OV_BUSY_DIRECTORY";
    this.dir = dir;
    this.cause = cause;
  }
}

function assertConfirmed(ctx, action, target) {
  if (!ctx.confirmed) throw new WriteBeforeConfirmError(action, target);
}

function busyOr(platform, error, dir) {
  return platform.isTransientFsError(error) ? new BusyDirectoryError(dir, error) : error;
}

/**
 * Put the staged directory in place of `dest`.
 *
 * The old tree is renamed to `aside` first instead of deleted: Windows
 * refuses to rename a directory while a running agent holds a file in it or
 * has it as its working directory, and that refusal happens before anything
 * changed, whereas a recursive delete would stop half way and leave a broken
 * plugin. A refusal that outlasts the short retry is a BusyDirectoryError
 * (win32 only; elsewhere the error is thrown as is). `aside` must sit outside
 * the agent's plugin discovery directory so a leftover is never loaded.
 *
 * @returns {string|null} the aside path when `keepAside` and an old tree existed
 */
export function replaceDir(ctx, staged, dest, { aside, keepAside = false, fsImpl = fs } = {}) {
  assertConfirmed(ctx, "replace", dest);
  const { platform } = ctx;
  fsImpl.rmSync(aside, { recursive: true, force: true });
  let moved = false;
  try {
    retryTransient(platform, () => fsImpl.renameSync(dest, aside));
    moved = true;
  } catch (error) {
    if (error.code !== "ENOENT") throw busyOr(platform, error, dest);
  }
  try {
    fsImpl.mkdirSync(platform.path.dirname(dest), { recursive: true });
    retryTransient(platform, () => fsImpl.renameSync(staged, dest));
  } catch (error) {
    if (moved) fsImpl.renameSync(aside, dest);
    throw busyOr(platform, error, dest);
  }
  if (!moved) return null;
  if (keepAside) return aside;
  try { fsImpl.rmSync(aside, { recursive: true, force: true }); } catch {}
  return null;
}

/** Undo replaceDir(..., {keepAside: true}): the new tree goes, the old one comes back. */
export function restoreAside(ctx, aside, dest, { fsImpl = fs } = {}) {
  assertConfirmed(ctx, "restore", dest);
  fsImpl.rmSync(dest, { recursive: true, force: true });
  if (aside && fsImpl.existsSync(aside)) fsImpl.renameSync(aside, dest);
}

/** Remove a directory by renaming it to `aside` first (see replaceDir); BusyDirectoryError on a held win32 directory. */
export function removeDir(ctx, dir, { aside, fsImpl = fs } = {}) {
  assertConfirmed(ctx, "remove", dir);
  const { platform } = ctx;
  fsImpl.rmSync(aside, { recursive: true, force: true });
  try {
    retryTransient(platform, () => fsImpl.renameSync(dir, aside));
  } catch (error) {
    if (error.code === "ENOENT") return false;
    throw busyOr(platform, error, dir);
  }
  try { fsImpl.rmSync(aside, { recursive: true, force: true }); } catch {}
  return true;
}

/** Whether a child process failed because Windows held a file (kimicode-plugin.mjs reports the fs error code). */
export function isBusyOutput(platform, text) {
  return platform.isWindows && /\b(EBUSY|EPERM|EACCES)\b/u.test(String(text || ""));
}

/** The not-done line for an agent that holds its plugin directory open (design-node-core.md §5). */
export function quitAndRerun(ctx, label, dir, { uninstall = false } = {}) {
  const where = ctx.platform.shortPath(dir);
  return uninstall
    ? ctx.t(`${label} is using ${where}. Quit ${label} and run the uninstall again.`,
      `${label} 正在使用 ${where}。请退出 ${label} 后重新运行卸载。`)
    : ctx.t(`${label} is using ${where}. Quit ${label} and run the installer again.`,
      `${label} 正在使用 ${where}。请退出 ${label} 后重新运行安装程序。`);
}

/** `node <script>` as the user types it: `~` path on POSIX, a quoted full path on Windows (cmd and PowerShell both take it). */
export function nodeCommandHint(ctx, file) {
  return ctx.platform.isWindows ? `node "${file}"` : `node ${ctx.platform.shortPath(file)}`;
}

/** How to delete files by hand: `rm -rf` on POSIX, Remove-Item in PowerShell. */
export function removeHint(ctx, files) {
  if (ctx.platform.isWindows) return `Remove-Item -Recurse -Force ${files.map((file) => `"${file}"`).join(", ")}`;
  return `rm -rf ${files.map((file) => ctx.platform.shortPath(file)).join(" ")}`;
}

/**
 * The uninstall command next steps print (install.sh:4182). Windows runs the
 * engine copy kept under <ovHome>/installer (contracts.md §10).
 */
export function uninstallCommand(ctx, harness) {
  const { platform } = ctx;
  if (platform.isWindows) {
    const entry = platform.path.join(ctx.paths.engineCopy, "memory-plugin-shared", "installer", "install.mjs");
    return `node "${entry}" --uninstall --yes --harness ${harness}`;
  }
  const site = String(platform.getEnv("OPENVIKING_INSTALL_SITE") || DEFAULT_INSTALL_SITE).replace(/\/$/u, "");
  return `curl -fsSL ${site}/install | bash -s -- --uninstall --yes --harness ${harness}`;
}

/** "re-run this installer" (install.sh:4181). */
export function rerunText(ctx) {
  return ctx.t("re-run this installer", "重新运行本安装脚本");
}

/** `node --check <file>` with the installer's Node. */
export async function nodeCheck(ctx, file) {
  const result = await ctx.runCli(ctx.platform.execPath, ["--check", file], { readOnly: true });
  return result.status === 0;
}

/** Import a module with the installer's Node: unlike --check it resolves the whole dependency graph (install.sh:3503-3505). */
export async function importCheck(ctx, file, { cwd } = {}) {
  const code = 'import { pathToFileURL } from "node:url"; await import(pathToFileURL(process.argv[2]));';
  const result = await ctx.runCli(ctx.platform.execPath, ["--input-type=module", "-e", code, "check-runtime", file], { cwd, readOnly: true });
  return result.status === 0;
}

/** A directory of the plugin bundle (install.sh plugin_dir_on_disk), or null. */
export function bundleDir(ctx, root, name) {
  const dir = ctx.platform.path.join(root, name);
  return ctx.exists(dir) ? dir : null;
}

/** cpSync filter: what install.sh's `tar --exclude node_modules --exclude .git` leaves out. */
export function withoutDependencies(platform) {
  return (src) => !["node_modules", ".git"].includes(platform.path.basename(src));
}

/** Plain "ok/warn/fail" from what a validate step found. */
export function validationResult(problems, agentFatal) {
  return { level: agentFatal ? "fail" : problems.length ? "warn" : "ok", agentFatal, problems };
}

// ---------------------------------------------------------------------------
// OpenCode
// ---------------------------------------------------------------------------

/**
 * The config file to edit (install.sh:3526-3532): opencode.jsonc when it
 * already lists plugins, else opencode.json, else opencode.jsonc, else a new
 * opencode.json.
 */
export function opencodeConfigFile(ctx, paths) {
  const jsonc = ctx.readText(paths.configJsonc);
  if (jsonc !== null && jsonc.includes('"plugin"')) return paths.configJsonc;
  if (ctx.exists(paths.configJson)) return paths.configJson;
  if (jsonc !== null) return paths.configJsonc;
  return paths.configJson;
}

// The one-line re-export install.sh writes when the bundle has no wrapper (install.sh:3520).
const WRAPPER_FALLBACK = 'export { OpenVikingPlugin, default } from "./openviking/index.mjs"\n';

export function createOpencodeHost(deps = sharedSteps) {
  return {
    ids: ["opencode"],

    plan(ctx, sel) {
      if (!ctx.hasCli("opencode")) return;
      ctx.plan({ harness: sel.id, label: sel.label, paths: [sel.paths.plugin, sel.paths.wrapper, opencodeConfigFile(ctx, sel.paths)] });
    },

    async install(ctx, sel) {
      const { platform } = ctx;
      const p = platform.path;
      if (!ctx.hasCli("opencode")) {
        ctx.notDone(ctx.t("opencode CLI not found; skipping OpenCode install.", "未找到 opencode 命令，跳过 OpenCode 安装。"));
        return { status: "skipped" };
      }
      const root = await ctx.bundle.ensure();
      const pluginDir = bundleDir(ctx, root, "opencode-plugin");
      if (!pluginDir) {
        ctx.warn(ctx.t("OpenCode plugin sources not found; skipping.", "未找到 OpenCode 插件源码，跳过。"));
        return { status: "skipped" };
      }
      if (await deps.syncSharedRuntime(ctx) === false) return { status: "failed", fatal: true };
      const proxySource = p.join(pluginDir, "servers", "mcp-proxy.mjs");
      if (!await importCheck(ctx, proxySource)) {
        ctx.error(`OpenCode: ${proxySource} failed to load`);
        return { status: "failed", fatal: true };
      }

      const dest = sel.paths.plugin;
      const configDir = sel.paths.configDir;
      ctx.mkdir(p.dirname(dest));
      try {
        if (ctx.state.sourceMode === "dev") {
          linkPluginDir(ctx, pluginDir, dest);
        } else {
          // Staged beside plugins/, not in it: OpenCode loads every directory
          // under plugins/, so an interrupted run must not leave a second copy there.
          const staged = p.join(configDir, `.openviking-plugin.${process.pid}.tmp`);
          ctx.remove(staged);
          ctx.copyDir(pluginDir, staged, { filter: withoutDependencies(platform) });
          try {
            replaceDir(ctx, staged, dest, { aside: p.join(configDir, `.openviking-plugin.${process.pid}.previous`) });
          } catch (error) {
            ctx.remove(staged);
            throw error;
          }
        }
      } catch (error) {
        if (!(error instanceof BusyDirectoryError)) throw error;
        ctx.notDone(quitAndRerun(ctx, "OpenCode", dest));
        return { status: "failed" };
      }

      const wrapperSource = p.join(pluginDir, "wrappers", "openviking.js");
      if (ctx.exists(wrapperSource)) ctx.copyDir(wrapperSource, sel.paths.wrapper);
      else ctx.writeText(sel.paths.wrapper, WRAPPER_FALLBACK);

      writeOpencodeConfig(ctx, opencodeConfigFile(ctx, sel.paths), p.join(dest, "servers", "mcp-proxy.mjs"));
      ctx.info(`${ctx.t("OpenCode file plugin installed:", "OpenCode 文件插件已安装：")} ${dest}`);
      return { status: "done" };
    },

    // install.sh's --uninstall leaves OpenCode alone; next steps print the commands (install.sh:270).
    async uninstall() {
      return { status: "skipped" };
    },

    async validate(ctx, sel) {
      const p = ctx.platform.path;
      const problems = [];
      const fail = (message) => { ctx.warn(message); problems.push(message); };
      const wrapper = sel.paths.wrapper;
      const index = p.join(sel.paths.plugin, "index.mjs");
      const proxy = p.join(sel.paths.plugin, "servers", "mcp-proxy.mjs");
      if (ctx.exists(wrapper) && ctx.exists(index)) {
        ctx.info(`opencode: openviking-memory ${ctx.t("appears installed", "看起来已安装")}`);
      } else {
        fail(`opencode: openviking-memory ${ctx.t("not found in config/plugin dir", "未在配置或插件目录中找到")}`);
      }
      for (const file of [wrapper, index]) {
        if (ctx.exists(file) && !await nodeCheck(ctx, file)) problems.push(`opencode: node --check ${file}`);
      }
      if (ctx.exists(proxy)) {
        if (!await nodeCheck(ctx, proxy)) problems.push(`opencode: node --check ${proxy}`);
      } else {
        fail(`opencode: ${ctx.t("OpenViking MCP proxy not found", "未找到 OpenViking MCP proxy")}`);
      }
      // install.sh greps both files for the two keys (install.sh:3788).
      const texts = [sel.paths.configJson, sel.paths.configJsonc].map((file) => ctx.readText(file) || "");
      if (texts.some((text) => text.includes('"openviking"')) && texts.some((text) => text.includes('"mcp"'))) {
        ctx.info(`opencode: ${ctx.t("MCP server registered", "MCP server 已注册")}`);
      } else {
        fail(`opencode: ${ctx.t("MCP server not found in config", "配置中未找到 MCP server")}`);
      }
      return validationResult(problems, false);
    },

    nextSteps(ctx, sel) {
      if (!ctx.hasCli("opencode")) return null;
      const config = ctx.platform.shortPath(opencodeConfigFile(ctx, sel.paths));
      const files = removeHint(ctx, [sel.paths.plugin, sel.paths.wrapper]);
      return {
        harness: sel.id,
        title: "OpenCode",
        next: ctx.t("restart OpenCode", "重启 OpenCode"),
        updates: rerunText(ctx),
        verify: nodeCommandHint(ctx, ctx.platform.path.join(sel.paths.plugin, "scripts", "ov-memory-doctor.mjs")),
        uninstall: ctx.t(`${files}, then remove mcp.openviking from ${config}`, `${files}，再删除 ${config} 中的 mcp.openviking`),
      };
    },
  };
}

/**
 * Dev mode points the plugin at the checkout (install.sh:3508-3510). Windows
 * gets a junction: it needs no administrator rights or Developer Mode, unlike
 * a directory symlink (host-opencode.md §4.4).
 */
function linkPluginDir(ctx, target, dest) {
  try {
    ctx.remove(dest);
  } catch (error) {
    throw busyOr(ctx.platform, error, dest);
  }
  assertConfirmed(ctx, "link", dest);
  fs.symlinkSync(target, dest, pluginLinkType(ctx.platform));
}

/** The link type for dev mode: a junction on Windows (no admin rights or Developer Mode), a directory symlink elsewhere. */
export function pluginLinkType(platform) {
  return platform.isWindows ? "junction" : "dir";
}

/**
 * The edit jsonc-edit.mjs's CLI makes with no npm plugin spec (install.sh:3541):
 * it drops a spec an older install added and registers the MCP fallback. On
 * win32 the proxy path is written with forward slashes (platform.configPath);
 * OpenCode starts it through cross-spawn with an argv array, so spaces and CJK
 * need no quoting (host-opencode.md §3).
 */
export function opencodeConfigEdit(platform, mcpProxy) {
  return (raw) => updateOpencodeConfig(raw || "", { pluginSpec: "", mcpProxy: platform.configPath(mcpProxy) });
}

/**
 * install.sh:3534-3542: create the file when missing, back it up as
 * `.bak.<YYYYmmdd-HHMMSS>` (even a file it just created), then edit it.
 */
function writeOpencodeConfig(ctx, file, mcpProxy) {
  if (!ctx.exists(file)) ctx.writeText(file, "{\n}\n");
  ctx.backup(file, { style: "stamp" });
  ctx.editText(file, opencodeConfigEdit(ctx.platform, mcpProxy));
}

export default createOpencodeHost();
