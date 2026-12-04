/**
 * CodeBuddy Code and Qoder CLI: the installer assembles a local marketplace
 * under <ovHome>/agent-integrations/<host>/marketplace and installs the plugin
 * from it through the host's own plugin CLI (`codebuddy plugin ...`,
 * `qodercli plugins ...`).
 *
 * Lifted from install.sh (104af1ba9): install_marketplace_host :3388-3470,
 * uninstall_marketplace_host :3317-3347, validate_marketplace_host :3349-3384,
 * copy_agent_integration :2766-2793 (the bundle-root branch of
 * assemble_agent_integration :2798-2821, which refreshes no shared runtime).
 *
 * POSIX output is byte-identical to install.sh: hooks/hooks.json is copied
 * verbatim. On win32 it is rendered for the platform at install time
 * (build-spec §4): CodeBuddy gets the absolute plugin path, because it turns
 * ${CODEBUDDY_PLUGIN_ROOT} into an MSYS `/c/...` path that node cannot open
 * (host-codebuddy.md §2); Qoder gets the exec form with `args`, which runs
 * without Git Bash (host-qoder.md §2).
 */

import { DEFAULT_INSTALL_SITE, PLUGIN_NAME, VERSION_FLOORS } from "../catalog.mjs";
import { isDoubleQuoteSafe, powershellArg, renderMarketplaceHooks as renderHooksForOs } from "../../lib/install/registrations.mjs";

export const MARKETPLACE_NAME = "openviking";
export const PLUGIN_ID = `${PLUGIN_NAME}@${MARKETPLACE_NAME}`;

/** Hosts this step serves, with what differs between them. */
export const MARKETPLACE_HOSTS = Object.freeze({
  codebuddy: Object.freeze({ label: "CodeBuddy Code", sub: "plugin", listed: PLUGIN_NAME, rootVar: "CODEBUDDY_PLUGIN_ROOT" }),
  qoder: Object.freeze({ label: "Qoder CLI", sub: "plugins", listed: PLUGIN_ID, rootVar: "QODER_PLUGIN_ROOT" }),
});

// ---------------------------------------------------------------------------
// Pure helpers (unit-tested with an injected platform)
// ---------------------------------------------------------------------------

/** `<ovHome>/agent-integrations/<host>/marketplace` and the plugin root inside it. */
export function marketplacePaths(platform, host) {
  const integration = platform.path.join(platform.ovHome, "agent-integrations", host);
  const marketplace = platform.path.join(integration, "marketplace");
  const pluginRoot = platform.path.join(marketplace, PLUGIN_NAME);
  return { integration, marketplace, pluginRoot, runtime: platform.path.join(pluginRoot, "agent-integrations", host) };
}

/** The marketplace manifest install.sh writes (install.sh:3426-3439), as text. */
export function marketplaceManifest(label, version) {
  return `${JSON.stringify({
    name: MARKETPLACE_NAME,
    description: `OpenViking plugins for ${label} (managed by the OpenViking installer).`,
    owner: { name: "OpenViking" },
    plugins: [{
      name: PLUGIN_NAME,
      description: `Persistent context for ${label}, powered by OpenViking.`,
      version,
      source: `./${PLUGIN_NAME}`,
      category: "productivity",
    }],
  }, null, 2)}\n`;
}

/** Whether a CodeBuddy plugin root can go into a double-quoted hook command (the renderer's own rule). */
export function codebuddyRootIsSafe(platform, pluginRoot) {
  return isDoubleQuoteSafe(platform.configPath(pluginRoot));
}

function eachHook(config, visit) {
  for (const [event, groups] of Object.entries(config.hooks || {})) {
    if (!Array.isArray(groups)) continue;
    for (const group of groups) {
      for (const hook of group?.hooks || []) visit(hook, event, group);
    }
  }
}

/**
 * The hooks/hooks.json to write into the staged plugin.
 *
 * POSIX: the template text itself, unchanged (install.sh:3414 copies it).
 * win32:
 *  - codebuddy: `node "<abs forward-slash plugin root>/agent-integrations/codebuddy/scripts/hook.mjs" <event> codebuddy`,
 *    valid in Git Bash and in PowerShell (host-codebuddy.md §2). The caller
 *    refuses a root that codebuddyRootIsSafe() rejects.
 *  - qoder: `{command: "node", args: [...]}` when `qoderExec` (Qoder >= the
 *    hook-args floor), placeholders kept for Qoder to substitute natively;
 *    otherwise the template's shell string. The PreToolUse guard matcher gains
 *    `PowerShell`, the shell tool Qoder offers without Git Bash (host-qoder.md §5).
 *
 * @param {string} template  text of hosts/<host>/hooks.json
 * @param {{host: "codebuddy"|"qoder", platform: object, pluginRoot: string, qoderExec?: boolean}} options
 * @returns {string}
 */
export function renderMarketplaceHooks(template, { host, platform, pluginRoot, qoderExec = true }) {
  if (!platform.isWindows) return template;
  // One renderer for every OS, the one the registration goldens and the
  // Windows replay pin (lib/install/registrations.mjs).
  const rendered = renderHooksForOs({ host, os: platform.os, template: JSON.parse(template), pluginDir: pluginRoot, exec: qoderExec });
  return `${JSON.stringify(rendered, null, 2)}\n`;
}

/**
 * The registrations a staged marketplace plugin carries, as host-shell.mjs
 * runs them: hooks from the rendered hooks.json, the MCP server from .mcp.json.
 *
 * `form` is the shell the host uses on this OS: POSIX `sh`; win32 CodeBuddy
 * without Git Bash `powershell` (host-codebuddy.md §2), Qoder `exec` for the
 * args form and `sh` (its Git Bash) for a shell string (host-qoder.md §2).
 */
export function marketplaceRegistrations({ host, platform, hooksText, mcpText }) {
  const out = [];
  const hooks = JSON.parse(hooksText);
  eachHook(hooks, (hook, event, group) => {
    const exec = Array.isArray(hook.args);
    const form = exec ? "exec" : platform.isWindows && host === "codebuddy" ? "powershell" : "sh";
    out.push({
      host, client: host, role: "hook", event,
      ...(group.matcher ? { matcher: group.matcher } : {}),
      form, command: hook.command,
      ...(exec ? { args: hook.args } : {}),
      ...(hook.timeout ? { timeoutMs: hook.timeout * 1000 } : {}),
    });
  });
  if (mcpText) {
    for (const server of Object.values(JSON.parse(mcpText).mcpServers || {})) {
      out.push({ host, client: host, role: "mcp", event: "", form: "exec", command: server.command, args: server.args || [], ...(server.env ? { env: server.env } : {}) });
    }
  }
  return out;
}

/**
 * The documented uninstall command for a config-driven host.
 * POSIX: install.sh's `$INSTALL_COMMAND --uninstall --yes --harness <h>`
 * (install.sh:121-123, 4182). win32: the engine copy kept under
 * <ovHome>/installer (contracts §10).
 */
export function uninstallCommand(ctx, harness) {
  if (typeof ctx.uninstallCommand === "function") return ctx.uninstallCommand(harness);
  const { platform } = ctx;
  if (platform.isWindows) {
    const entry = platform.path.join(ctx.paths.engineCopy, "memory-plugin-shared", "installer", "install.mjs");
    return `node "${entry}" --uninstall --yes --harness ${harness}`;
  }
  const site = (platform.getEnv("OPENVIKING_INSTALL_SITE") || DEFAULT_INSTALL_SITE).replace(/\/$/u, "");
  return `curl -fsSL ${site}/install | bash -s -- --uninstall --yes --harness ${harness}`;
}

/** `node <doctor>` as the user types it: `~` on POSIX; a quoted full path on win32, where PowerShell does not expand `~` for node. */
export function doctorCommand(platform, script) {
  return platform.isWindows ? `node "${script}"` : `node ${platform.shortPath(script)}`;
}

/** The staging directory's suffix: install.sh uses its pid (`$$`). */
function stagingSuffix() {
  return String(process.pid);
}

// ---------------------------------------------------------------------------
// Steps
// ---------------------------------------------------------------------------

const ok = (result) => result.status === 0;

/**
 * Copy <bundle>/agent-hook-plugin to `dest` for one host (install.sh:2766-2793):
 * no node_modules/.git, no other hosts, no fixtures, none of the Claude/Codex packaging.
 */
export function copyAgentIntegration(ctx, { bundleRoot, host, dest }) {
  const { path, probe } = ctx.platform;
  const source = path.join(bundleRoot, "agent-hook-plugin");
  if (!probe.isDirectory(source)) {
    ctx.error(`${ctx.t("Agent integration sources not found:", "未找到 Agent 接入源码：")} agent-hook-plugin`);
    return null;
  }
  const tmp = `${dest}.tmp`;
  ctx.remove(tmp);
  ctx.mkdir(tmp);
  const skip = new Set(["node_modules", ".git"]);
  ctx.copyDir(source, tmp, { filter: (file) => !skip.has(path.basename(file)) });
  const hostsDir = path.join(tmp, "hosts");
  for (const name of probe.isDirectory(hostsDir) ? probe.readdir(hostsDir) : []) {
    const entry = path.join(hostsDir, name);
    if (name !== host && probe.isDirectory(entry)) ctx.remove(entry);
  }
  ctx.remove(path.join(hostsDir, host, "fixtures"));
  for (const name of [".claude-plugin", ".codex-plugin", ".mcp.json", "hooks", "commands", "mods", "scripts/statusline.mjs"]) {
    ctx.remove(path.join(tmp, ...name.split("/")));
  }
  const record = path.join(dest, "integration.json");
  if (probe.isFile(record)) ctx.copyDir(record, path.join(tmp, "integration.json"));
  ctx.remove(dest);
  ctx.mkdir(path.dirname(dest));
  ctx.swapDir(tmp, dest);
  return dest;
}

/**
 * Stage the marketplace into a fresh directory and return it
 * (install.sh:3392-3440), or null after an error was printed.
 */
export async function stageMarketplace(ctx, { host, label, bundleRoot, finalPluginRoot, qoderExec }) {
  const { path, probe } = ctx.platform;
  const bundle = path.join(ctx.paths.agentIntegrations, `${host}-bundle.${stagingSuffix()}`);
  ctx.remove(bundle);
  ctx.mkdir(bundle);
  const fail = () => { ctx.remove(bundle); return null; };
  let root = copyAgentIntegration(ctx, { bundleRoot, host, dest: path.join(bundle, "agent-integrations", host) });
  if (!root) return fail();
  for (const name of ["README.md", "README_CN.md", "DESIGN.md", "plugin.json"]) ctx.remove(path.join(root, name));
  // The host's modules stay where they are; its config files move into the layout the host reads.
  const config = path.join(bundle, `${host}-config`);
  const hostDir = path.join(root, "hosts", host);
  if (!probe.isDirectory(hostDir)) return fail();
  ctx.copyDir(hostDir, config);
  ctx.swapDir(path.join(root, "skills"), path.join(config, "skills"));
  for (const name of probe.readdir(hostDir)) {
    if (!name.endsWith(".mjs")) ctx.remove(path.join(hostDir, name));
  }
  // The host copies the plugin directory into its cache, so it carries the
  // whole agent-hook layout under agent-integrations/.
  ctx.mkdir(path.join(bundle, PLUGIN_NAME));
  ctx.swapDir(path.join(bundle, "agent-integrations"), path.join(bundle, PLUGIN_NAME, "agent-integrations"));
  root = path.join(bundle, PLUGIN_NAME);
  const manifestDir = `.${host}-plugin`;
  ctx.mkdir(path.join(root, manifestDir));
  ctx.mkdir(path.join(root, "hooks"));
  const pluginJson = ctx.readText(path.join(config, "plugin.json"));
  const hooksJson = ctx.readText(path.join(config, "hooks.json"));
  const mcpJson = ctx.readText(path.join(config, ".mcp.json"));
  if (pluginJson === null || hooksJson === null || mcpJson === null) return fail();
  ctx.writeText(path.join(root, manifestDir, "plugin.json"), pluginJson);
  ctx.writeText(path.join(root, "hooks", "hooks.json"),
    renderMarketplaceHooks(hooksJson, { host, platform: ctx.platform, pluginRoot: finalPluginRoot, qoderExec }));
  ctx.writeText(path.join(root, ".mcp.json"), mcpJson);
  ctx.copyDir(path.join(config, "skills"), path.join(root, "skills"));
  ctx.remove(config);
  // The entry pins the version the plugin manifest reports, which the host resolves the plugin by.
  let version = "";
  try { version = String(JSON.parse(pluginJson).version || ""); } catch { return fail(); }
  ctx.writeText(path.join(bundle, manifestDir, "marketplace.json"), marketplaceManifest(label, version));
  return bundle;
}

/**
 * install_marketplace_host: stage, swap into place, then register and install
 * through each CLI found. A missing CLI or a failing CLI command is a warning
 * with the manual commands, as in install.sh; staging errors are fatal.
 *
 * @param {object} ctx
 * @param {{host: "codebuddy"|"qoder", clis: string[], qoderExec?: boolean, cliHome?: (cli: string) => string}} options
 */
export async function installMarketplaceHost(ctx, { host, clis, qoderExec = true, cliHome }) {
  const { label, sub } = MARKETPLACE_HOSTS[host];
  const { path } = ctx.platform;
  const final = marketplacePaths(ctx.platform, host);
  if (host === "codebuddy" && ctx.platform.isWindows && !codebuddyRootIsSafe(ctx.platform, final.pluginRoot)) {
    ctx.notDone(ctx.t(
      `${label} runs its hooks through a shell, so its plugin path cannot contain ", \` or $: ${final.pluginRoot}. Set OPENVIKING_HOME to a folder without them and re-run this installer.`,
      `${label} 通过 shell 运行 hook，插件路径中不能含有 "、\` 或 $：${final.pluginRoot}。请把 OPENVIKING_HOME 设为不含这些字符的目录后重新运行本安装脚本。`,
    ));
    return { status: "skipped" };
  }
  const bundleRoot = await ctx.bundle.ensure();
  const staged = await stageMarketplace(ctx, { host, label, bundleRoot, finalPluginRoot: final.pluginRoot, qoderExec });
  if (!staged) return { status: "failed", fatal: true };
  ctx.remove(final.integration);
  ctx.mkdir(final.integration);
  ctx.swapDir(staged, final.marketplace);
  const marketplace = final.marketplace;
  for (const cli of clis) {
    // Quoted on win32 so the line survives a paste into PowerShell with a spaced
    // profile; POSIX stays unquoted, as install.sh prints it (install.sh:3466).
    const target = ctx.platform.isWindows ? powershellArg(marketplace) : marketplace;
    const manual = `${cli} ${sub} marketplace add ${target}; ${cli} ${sub} install ${PLUGIN_ID}`;
    if (!ctx.hasCli(cli)) {
      ctx.warn(`${ctx.t(`${cli} not found in PATH. Register the marketplace and install the plugin with:`, `PATH 中未找到 ${cli}。用这些命令注册 marketplace 并安装插件：`)} ${manual}`);
      continue;
    }
    let note = "";
    if (host === "qoder") {
      // Qoder's `marketplace add` copies the directory, so a re-install drops
      // the old copy first, which also uninstalls the plugin served from it.
      await ctx.runCli(cli, [sub, "marketplace", "remove", MARKETPLACE_NAME]);
      if (cliHome) ctx.remove(path.join(cliHome(cli), "plugins", "cache", MARKETPLACE_NAME));
      note = ctx.t(" Any previous install was removed.", "之前的安装已被移除。");
    }
    if (!ok(await ctx.runCli(cli, [sub, "marketplace", "add", marketplace]))) {
      ctx.warn(ctx.t(`Could not register the local marketplace with ${cli}.`, `未能向 ${cli} 注册本地 marketplace。`));
    }
    if (ok(await ctx.runCli(cli, [sub, "install", PLUGIN_ID, "-s", "user"]))) {
      ctx.info(`${ctx.t(`${label} plugin installed through ${cli}:`, `${label} 插件已通过 ${cli} 安装：`)} ${PLUGIN_NAME}`);
    } else {
      ctx.warn(`${ctx.t(`Could not install the ${label} plugin through ${cli}.${note} Install it with:`, `未能通过 ${cli} 安装 ${label} 插件。${note}用这些命令安装：`)} ${manual}`);
    }
  }
  return { status: "done" };
}

/** uninstall_marketplace_host for one CLI (install.sh:3317-3347). */
export async function uninstallMarketplaceHost(ctx, { host, cli, configDir }) {
  const { label, sub, listed } = MARKETPLACE_HOSTS[host];
  const { path, probe } = ctx.platform;
  const cache = path.join(configDir, "plugins", "cache", MARKETPLACE_NAME);
  const integration = ctx.paths.integration(host);
  const present = ctx.hasCli(cli);
  let removed = false;
  if (present) {
    if (ok(await ctx.runCli(cli, [sub, "uninstall", PLUGIN_ID]))) {
      removed = true;
    } else {
      const list = await ctx.runCli(cli, [sub, "list"]);
      if (ok(list) && !list.stdout.includes(listed)) removed = true;
    }
  }
  if (removed) {
    await ctx.runCli(cli, [sub, "marketplace", "remove", MARKETPLACE_NAME]);
    // The host CLI unregisters a plugin but keeps its cached copy.
    ctx.remove(cache);
    ctx.remove(integration);
    ctx.info(ctx.t(`Removed the ${label} plugin and its local marketplace.`, `已移除 ${label} 插件及其本地 marketplace。`));
  } else if (!present && !probe.exists(cache) && !probe.exists(integration)) {
    // Nothing of ours is there.
  } else {
    const remove = ctx.platform.isWindows
      ? `Remove-Item -Recurse -Force "${cache}", "${integration}"`
      : `rm -rf "${cache}" "${integration}"`;
    ctx.warn(`${ctx.t(`Could not uninstall the ${label} plugin through ${cli}; its files were left in place. Remove it with:`, `未能通过 ${cli} 卸载 ${label} 插件，其文件已保留。用这些命令移除：`)} ${cli} ${sub} uninstall ${PLUGIN_ID}; ${cli} ${sub} marketplace remove ${MARKETPLACE_NAME}; ${remove}`);
  }
  return { status: "done" };
}

/**
 * validate_marketplace_host (install.sh:3349-3384). Every failure is
 * agent-fatal, as there. On win32 the session-start registration is also
 * run the way the host runs it, through host-shell.mjs.
 *
 * @param {object} ctx
 * @param {{host: string, clis: string[], runRegistration?: Function}} options
 * @returns {Promise<{level: "ok"|"fail", agentFatal: boolean, problems: string[]}>}
 */
export async function validateMarketplaceHost(ctx, { host, clis, runRegistration }) {
  const { sub, listed } = MARKETPLACE_HOSTS[host];
  const { path, probe, execPath } = ctx.platform;
  const { pluginRoot: root, runtime: ai } = marketplacePaths(ctx.platform, host);
  const problems = [];
  const fail = (message) => { ctx.warn(`${host}: ${message}`); problems.push(`${host}: ${message}`); };
  const required = [
    path.join(root, `.${host}-plugin`, "plugin.json"), path.join(root, "hooks", "hooks.json"), path.join(root, ".mcp.json"),
    path.join(ai, "scripts", "hook.mjs"), path.join(ai, "scripts", "uri-guard.mjs"), path.join(ai, "servers", "mcp-proxy.mjs"),
    path.join(ai, "lib", "agent-hook-runtime.mjs"),
  ];
  if (!required.every((file) => probe.isFile(file))) {
    fail(ctx.t("plugin assembly is incomplete", "插件组装不完整"));
    return { level: "fail", agentFatal: true, problems };
  }
  const hook = path.join(ai, "scripts", "hook.mjs");
  if (!ok(await ctx.runCli(execPath, ["--check", hook], { readOnly: true }))) fail(`node --check ${hook}`);
  const smoke = await ctx.runCli(execPath, [hook, "session-start", host], { readOnly: true, input: "{}", env: { OPENVIKING_MEMORY_ENABLED: "0" } });
  if (!ok(smoke)) fail(ctx.t("installed Hook runtime failed its smoke test", "已安装的 Hook 运行时 smoke test 失败"));
  if (ctx.platform.isWindows && runRegistration) {
    const hooksText = ctx.readText(path.join(root, "hooks", "hooks.json"));
    const start = marketplaceRegistrations({ host, platform: ctx.platform, hooksText }).find((reg) => reg.event === "SessionStart");
    if (start && start.form !== "sh") {
      const vars = { [MARKETPLACE_HOSTS[host].rootVar]: root };
      const run = await runRegistration(start, { platform: ctx.platform, vars, env: { OPENVIKING_MEMORY_ENABLED: "0" } });
      if (run.code !== 0) fail(ctx.t("the registered session-start hook failed when run as the host runs it", "按宿主方式运行已注册的 session-start hook 失败"));
    }
  }
  let registered = false;
  for (const cli of clis) {
    if (!ctx.hasCli(cli)) continue;
    registered = true;
    const list = await ctx.runCli(cli, [sub, "list"], { readOnly: true });
    if (!list.stdout.includes(listed)) {
      fail(ctx.t(`plugin is assembled but not installed through ${cli}`, `插件已组装但未通过 ${cli} 安装`));
    }
  }
  if (registered) ctx.info(`${host}: ${ctx.t("plugin assembled (Hooks + MCP + skills)", "插件已组装（Hooks + MCP + skills）")}`);
  else ctx.warn(`${host}: ${ctx.t(`plugin assembled but not installed: ${clis.join(" ")} is not on PATH`, `插件已组装但未安装：PATH 中没有 ${clis.join(" ")}`)}`);
  return problems.length ? { level: "fail", agentFatal: true, problems } : { level: "ok", agentFatal: false, problems };
}

/** The floor below which Qoder runs hook `args` as bare `node` (catalog VERSION_FLOORS). */
export const QODER_HOOK_ARGS_FLOOR = VERSION_FLOORS.qoderHookArgs;
