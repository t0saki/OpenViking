/**
 * Install step for Codex and other Codex-format commands (TraeCode CLI 2.0
 * included), one Selection per command.
 *
 * Lifted from install.sh (104af1ba9): install_codex :2715-2760, marketplace
 * source/sync :2609-2680, legacy marketplace :2631-2648, legacy TRAE CLI hooks
 * :2572-2607 and :2841-2862 (TOML strip), ensure_codex_config :2682-2713,
 * plan :4033-4055, validation :3672-3693, next steps :4204-4222, and the
 * trae-cli branch of uninstall_agent_integrations :2923-2929.
 *
 * Windows differences (host-codex.md §4): the CLI may be the Codex app's
 * bundled codex.exe (catalog cli.known, resolved by cli-launch); Codex clones
 * a git marketplace with `git`, so without git.exe the bundle directory is
 * registered straight away; Codex canonicalizes a local source to `\\?\C:\...`,
 * so sources compare as Windows paths; the next steps say to trust the hooks
 * and print the app's codex.exe by path when PATH has no codex; hooks the
 * OpenViking Helper wrote into ~/.codex/hooks.json are removed once the
 * plugin is enabled (helper.md §1), so recall does not run twice.
 */

import { removeHostJsonConfigs } from "../../lib/install/host-json-config.mjs";
import { LEGACY_MARKETPLACE_NAME, PLUGIN_NAME } from "../catalog.mjs";
import { binBasename, marketplaceName, pluginId, sameSource } from "./claude.mjs";

const TRAE_BINS = new Set(["trae-cli", "traecli", "traex"]);
// The integration directories whose presence keeps the shared runtime (install.sh:2595-2606).
export const INTEGRATION_DIRS = Object.freeze([
  "cursor", "trae", "trae-cn", "trae-cli", "zcode", "kimicode", "codebuddy", "qoder", "antigravity", "copilot",
]);
const TRAE_MCP_TABLE = 'mcp_servers."openviking-memory"';

// ---------------------------------------------------------------------------
// Pure helpers
// ---------------------------------------------------------------------------

export function isNativeCodexBin(platform, bin) {
  return binBasename(platform, bin) === "codex";
}

export function isTraeBin(platform, bin) {
  return TRAE_BINS.has(binBasename(platform, bin));
}

/** codex_bin_label (install.sh:2564-2570). */
export function codexBinLabel(ctx, bin) {
  const name = binBasename(ctx.platform, bin);
  if (TRAE_BINS.has(name)) return "TraeCode CLI 2.0";
  if (name === "codex") return "Codex";
  return `${bin} ${ctx.t("(Codex-format)", "（Codex 格式）")}`;
}

/** The registered source of marketplace `name` in `codex plugin marketplace list --json` (install.sh:2613-2625). */
export function codexMarketplaceSource(raw, name) {
  try {
    const parsed = JSON.parse(raw);
    const list = Array.isArray(parsed) ? parsed : (parsed.marketplaces || []);
    const entry = list.find((x) => x.name === name);
    if (entry && entry.marketplaceSource) return String(entry.marketplaceSource.source || "");
    return entry ? String(entry.path || entry.repo || entry.url || entry.source || "") : "";
  } catch {
    return "";
  }
}

/** config.toml with `[section] key = value` set, the line editor of ensure_codex_config (install.sh:2689-2707). */
export function ensureSectionLine(src, section, key, value) {
  const lines = src.split(/\n/u);
  const header = `[${section}]`;
  const start = lines.findIndex((line) => line.trim() === header);
  if (start === -1) {
    const prefix = src.trimEnd();
    return `${prefix}${prefix ? "\n\n" : ""}${header}\n${key} = ${value}\n`;
  }
  let end = lines.length;
  for (let i = start + 1; i < lines.length; i += 1) if (/^\s*\[/u.test(lines[i])) { end = i; break; }
  for (let i = start + 1; i < end; i += 1) {
    if (new RegExp(`^\\s*${key}\\s*=`, "u").test(lines[i])) {
      lines[i] = `${key} = ${value}`;
      return lines.join("\n").replace(/\n*$/u, "\n");
    }
  }
  lines.splice(end, 0, `${key} = ${value}`);
  return lines.join("\n").replace(/\n*$/u, "\n");
}

/** The whole config.toml edit: plugin enabled, plugin hooks on (install.sh:2708-2709). */
export function ensureCodexConfigText(text, id) {
  return ensureSectionLine(ensureSectionLine(text, `plugins."${id}"`, "enabled", "true"), "features", "plugin_hooks", "true");
}

// The OpenViking Helper's Windows install (helper.md §1, config-writers.ts:801-876)
// put hooks running its repo copy of examples/codex-memory-plugin/scripts/*.mjs
// into the user's ~/.codex/hooks.json; beside the plugin's hooks they fire twice.
const HELPER_HOOK = /codex-memory-plugin[\\/]+scripts[\\/]/u;

/**
 * Codex hooks.json (`{hooks: {Event: [{matcher?, hooks: [{command}]}]}}`)
 * without the Helper's hooks; groups and events left empty go too. Returns
 * `{ value, removed }`; `value` is the input object when nothing matched.
 */
export function withoutHelperHooks(value) {
  const events = value && typeof value === "object" && value.hooks && typeof value.hooks === "object" ? value.hooks : null;
  if (!events) return { value, removed: 0 };
  let removed = 0;
  const isHelper = (hook) => typeof hook?.command === "string" && HELPER_HOOK.test(hook.command);
  const nextEvents = {};
  for (const [event, groups] of Object.entries(events)) {
    if (!Array.isArray(groups)) { nextEvents[event] = groups; continue; }
    const kept = [];
    for (const group of groups) {
      if (isHelper(group)) { removed += 1; continue; }
      if (!Array.isArray(group?.hooks)) { kept.push(group); continue; }
      const hooks = group.hooks.filter((hook) => !isHelper(hook));
      removed += group.hooks.length - hooks.length;
      if (hooks.length) kept.push(hooks.length === group.hooks.length ? group : { ...group, hooks });
    }
    if (kept.length) nextEvents[event] = kept;
  }
  return removed ? { value: { ...value, hooks: nextEvents }, removed } : { value, removed: 0 };
}

/**
 * How the user types `bin` in PowerShell: the name when PATH finds it, else
 * the call operator on the resolved path (the Codex app's codex.exe is not on
 * PATH, host-codex.md §1), single-quoted with `'` doubled.
 */
export function codexCommandForUser(ctx, bin) {
  if (!ctx.platform.isWindows || ctx.platform.which(bin)) return bin;
  const launch = ctx.resolveCli(bin);
  if (launch.kind !== "exe") return bin;
  return `& '${launch.command.replace(/'/gu, "''")}'`;
}

/**
 * TOML text without the `[target]` table and its sub-tables, blank runs
 * collapsed to one line, as install.sh's awk does (install.sh:2848-2860),
 * newline-terminated.
 */
export function stripTomlTable(text, target) {
  const prefix = `${target}.`;
  const lines = String(text).split("\n");
  if (lines.length && lines.at(-1) === "") lines.pop();
  const out = [];
  let skip = false;
  let started = false;
  let blank = false;
  for (const line of lines) {
    if (/^\s*\[[^\]]+\]\s*$/u.test(line)) {
      const name = line.replace(/^\s*\[/u, "").replace(/\]\s*$/u, "");
      skip = name === target || name.startsWith(prefix);
    }
    if (skip) continue;
    if (/^\s*$/u.test(line)) { blank = true; continue; }
    if (started && blank) out.push("");
    out.push(line);
    started = true;
    blank = false;
  }
  return `${out.join("\n")}\n`;
}

// ---------------------------------------------------------------------------
// Steps
// ---------------------------------------------------------------------------

const ok = (result) => result.status === 0;

function codexFiles(ctx, sel) {
  const { path } = ctx.platform;
  const home = sel.paths.home || path.join(ctx.platform.home, ".codex");
  const traeHome = sel.paths.traeHome || path.join(ctx.platform.home, ".trae");
  return {
    home,
    config: sel.paths.config || path.join(home, "config.toml"),
    hooks: path.join(home, "hooks.json"),
    traeHome,
    traeCliHooks: path.join(sel.paths.traeCliHome || path.join(traeHome, "cli"), "hooks.json"),
    traeToml: path.join(traeHome, "traecli.toml"),
  };
}

/** Codex clones a git marketplace with git (host-codex.md §4); on win32 only try it when git is there. */
function canUseGitMarketplace(ctx) {
  return ctx.state.sourceMode !== "dev" && (!ctx.platform.isWindows || ctx.hasCli("git"));
}

async function currentSource(ctx, bin) {
  const raw = String((await ctx.runCli(bin, ["plugin", "marketplace", "list", "--json"], { readOnly: true })).stdout || "").replace(/\n+$/u, "");
  return raw ? codexMarketplaceSource(raw, marketplaceName(ctx.platform)) : "";
}

async function hasLegacyMarketplace(ctx, sel) {
  if (isNativeCodexBin(ctx.platform, sel.bin)) return (ctx.readText(codexFiles(ctx, sel).config) ?? "").includes(LEGACY_MARKETPLACE_NAME);
  const listed = await ctx.runCli(sel.bin, ["plugin", "marketplace", "list"], { readOnly: true });
  return `${listed.stdout}${listed.stderr}`.includes(LEGACY_MARKETPLACE_NAME);
}

async function removeLegacyMarketplace(ctx, sel) {
  if (!(await hasLegacyMarketplace(ctx, sel))) return;
  ctx.info(`${ctx.t("Removing the OpenViking marketplace an earlier installer registered", "移除旧版安装器注册的 OpenViking marketplace")} (${LEGACY_MARKETPLACE_NAME})`);
  await ctx.runCli(sel.bin, ["plugin", "remove", `${PLUGIN_NAME}@${LEGACY_MARKETPLACE_NAME}`]);
  await ctx.runCli(sel.bin, ["plugin", "uninstall", `${PLUGIN_NAME}@${LEGACY_MARKETPLACE_NAME}`]);
  await ctx.runCli(sel.bin, ["plugin", "marketplace", "remove", LEGACY_MARKETPLACE_NAME]);
  if (isNativeCodexBin(ctx.platform, sel.bin)) {
    const { home } = codexFiles(ctx, sel);
    ctx.remove(ctx.platform.path.join(home, `${LEGACY_MARKETPLACE_NAME}-marketplace`));
    ctx.remove(ctx.platform.path.join(home, "plugins", "cache", LEGACY_MARKETPLACE_NAME));
  }
}

async function unregister(ctx, bin) {
  const id = pluginId(ctx.platform);
  await ctx.runCli(bin, ["plugin", "remove", id]);
  await ctx.runCli(bin, ["plugin", "uninstall", id]);
  await ctx.runCli(bin, ["plugin", "marketplace", "remove", marketplaceName(ctx.platform)]);
}

/** codex_marketplace_sync (install.sh:2656-2680). `quiet`: the git attempt's errors are not shown. */
async function marketplaceSync(ctx, sel, source, { quiet = false } = {}) {
  const name = marketplaceName(ctx.platform);
  const current = await currentSource(ctx, sel.bin);
  if (sameSource(ctx.platform, current, source)) {
    ctx.info(`${sel.bin} plugin marketplace upgrade (${name})`);
    await ctx.runCli(sel.bin, ["plugin", "marketplace", "upgrade", name]);
    return true;
  }
  if (current) ctx.info(`${ctx.t("Marketplace points elsewhere; re-registering", "marketplace 指向其他来源，重新注册")} (${current})`);
  if (current || !isNativeCodexBin(ctx.platform, sel.bin)) await unregister(ctx, sel.bin);
  ctx.info(`${sel.bin} plugin marketplace add ${source}`);
  const added = await ctx.runCli(sel.bin, ["plugin", "marketplace", "add", source]);
  if (ok(added)) return true;
  // A registration `marketplace list` did not report still holds the name.
  if (!String(added.stderr).includes("different source")) {
    // install.sh: printf '%s\n' "$out" >&2, the captured stderr without its trailing newlines.
    if (!quiet) ctx.stderr(`${String(added.stderr).replace(/\n+$/u, "")}\n`);
    return false;
  }
  await unregister(ctx, sel.bin);
  // install.sh lets this retry's stderr through, except for the git attempt (2>/dev/null).
  const retried = await ctx.runCli(sel.bin, ["plugin", "marketplace", "add", source]);
  if (!quiet && retried.stderr) ctx.stderr(retried.stderr);
  return ok(retried);
}

function hasLegacyTraeCli(ctx, sel) {
  if (!isTraeBin(ctx.platform, sel.bin)) return false;
  const files = codexFiles(ctx, sel);
  return /openviking/iu.test(ctx.readText(files.traeCliHooks) ?? "")
    || ctx.platform.probe.isDirectory(ctx.paths.integration("trae-cli"))
    || (ctx.readText(files.traeToml) ?? "").includes(`[${TRAE_MCP_TABLE}]`);
}

/** agent_remove_trae_cli_configs (install.sh:2841-2862). */
function removeTraeCliConfigs(ctx, sel) {
  const files = codexFiles(ctx, sel);
  removeHostJsonConfigs({ hooksPath: files.traeCliHooks, mcpPath: "", os: ctx.platform.os });
  const toml = ctx.readText(files.traeToml);
  if (toml === null) return;
  ctx.writeText(files.traeToml, stripTomlTable(toml, TRAE_MCP_TABLE), { mode: 0o600 });
}

function removeSharedRuntimeIfUnused(ctx) {
  const { probe } = ctx.platform;
  if (INTEGRATION_DIRS.some((name) => probe.isDirectory(ctx.paths.integration(name)))) return;
  ctx.remove(ctx.paths.sharedRuntime);
}

/** remove_legacy_trae_cli_integration (install.sh:2583-2607). */
function removeLegacyTraeCli(ctx, sel) {
  if (!isTraeBin(ctx.platform, sel.bin)) return;
  if (hasLegacyTraeCli(ctx, sel)) {
    removeTraeCliConfigs(ctx, sel);
    ctx.remove(ctx.paths.integration("trae-cli"));
    ctx.info(ctx.t(
      "Removed the deprecated TRAE CLI Hooks integration after installing the TraeCode CLI 2.0 plugin.",
      "TraeCode CLI 2.0 插件安装成功后，已移除弃用的 TRAE CLI Hooks 集成。",
    ));
  }
  removeSharedRuntimeIfUnused(ctx);
}

/** Whether ~/.codex/hooks.json holds the Helper's hooks (win32, native codex only); malformed is "no". */
function hasHelperHooks(ctx, sel) {
  if (!ctx.platform.isWindows || !isNativeCodexBin(ctx.platform, sel.bin)) return false;
  try {
    return withoutHelperHooks(ctx.readJson(codexFiles(ctx, sel).hooks)).removed > 0;
  } catch {
    return false;
  }
}

/** Drop the Helper's hooks once the plugin's own hooks are enabled; the old file stays as hooks.json.bak. */
function removeHelperHooks(ctx, sel) {
  if (!hasHelperHooks(ctx, sel)) return;
  const file = codexFiles(ctx, sel).hooks;
  ctx.editJson(file, (value) => withoutHelperHooks(value).value, { backup: "plain" });
  ctx.info(`${ctx.t("Removed the hooks an earlier OpenViking Helper install added to", "已移除旧版 OpenViking Helper 写入的 hooks：")} ${file}`);
}

/** Every mcp-proxy.mjs under a servers/ directory below `dir`, sorted. */
function cachedProxies(probe, path, dir) {
  const out = [];
  const walk = (current) => {
    for (const name of probe.isDirectory(current) ? probe.readdir(current) : []) {
      const entry = path.join(current, name);
      if (probe.isDirectory(entry)) walk(entry);
      else if (name === "mcp-proxy.mjs" && entry.split(/[\\/]/u).includes("servers")) out.push(entry);
    }
  };
  walk(dir);
  return out.sort();
}

function bundleDisplay(ctx) {
  return ctx.platform.shortPath(ctx.bundle?.plannedRoot || ctx.bundle?.root || ctx.paths.bundleDir);
}

export default {
  ids: ["codex"],

  /** print_plan's Codex lines for one command (install.sh:4033-4055). */
  async plan(ctx, sel) {
    if (!ctx.hasCli(sel.bin)) return;
    const bundle = bundleDisplay(ctx);
    const id = pluginId(ctx.platform);
    const lines = [];
    if (canUseGitMarketplace(ctx)) {
      lines.push(`${sel.bin} plugin marketplace add/upgrade ${ctx.state.codexGitUrl} (${ctx.t("fallback:", "失败时改用")} ${bundle})`);
    } else {
      lines.push(`${sel.bin} plugin marketplace add/upgrade ${bundle}`);
    }
    lines.push(`${sel.bin} plugin add ${id}`);
    if (await hasLegacyMarketplace(ctx, sel)) {
      lines.push(`${ctx.t("Removes the old marketplace", "移除旧 marketplace")} ${LEGACY_MARKETPLACE_NAME} (${sel.bin} plugin marketplace remove)`);
    }
    const files = codexFiles(ctx, sel);
    if (isNativeCodexBin(ctx.platform, sel.bin)) lines.push(ctx.platform.shortPath(files.config));
    ctx.plan({ harness: "codex", label: sel.label, commands: lines });
    if (hasLegacyTraeCli(ctx, sel)) {
      ctx.plan({
        harness: "codex",
        label: ctx.t("Removes the deprecated TRAE CLI Hooks integration", "移除弃用的 TRAE CLI Hooks 集成"),
        paths: [files.traeCliHooks, files.traeToml, ctx.paths.integration("trae-cli")],
      });
    }
    if (hasHelperHooks(ctx, sel)) {
      ctx.plan({
        harness: "codex",
        label: ctx.t("Removes the hooks an earlier OpenViking Helper install added", "移除旧版 OpenViking Helper 写入的 hooks"),
        paths: [files.hooks],
      });
    }
  },

  async install(ctx, sel) {
    const { bin } = sel;
    const native = isNativeCodexBin(ctx.platform, bin);
    if (!ctx.hasCli(bin)) {
      ctx.notDone(`${ctx.t("Codex-format CLI not found; skipping:", "未找到 Codex 格式 CLI，跳过：")} ${bin}`);
      return { status: "skipped" };
    }
    await removeLegacyMarketplace(ctx, sel);
    // Codex clones git marketplaces served over dumb HTTP from static hosting,
    // so the release carries a slim marketplace git repo that Codex upgrades.
    const tryGit = canUseGitMarketplace(ctx);
    if (tryGit && await marketplaceSync(ctx, sel, ctx.state.codexGitUrl, { quiet: true })) {
      ctx.state.codexGitBins = [...(ctx.state.codexGitBins || []), bin];
    } else {
      if (tryGit) {
        ctx.warn(ctx.t("Git marketplace unavailable; falling back to the archive directory.", "Git marketplace 不可用，回退到归档目录方式。"));
      } else if (ctx.state.sourceMode !== "dev") {
        ctx.info(ctx.t(
          "Git is not installed, so Codex installs from the downloaded bundle; re-run this installer to update it.",
          "未安装 Git，Codex 将从已下载的插件包安装；重新运行本安装脚本即可更新。",
        ));
      }
      const root = await ctx.bundle.ensure();
      if (!(await marketplaceSync(ctx, sel, root))) {
        ctx.error(`${bin} plugin marketplace add failed`);
        return { status: "failed", fatal: true };
      }
    }
    const id = pluginId(ctx.platform);
    const installed = ok(await ctx.runCli(bin, ["plugin", "add", id])) || ok(await ctx.runCli(bin, ["plugin", "install", id]));
    if (!installed) ctx.warn(`${bin} plugin add/install returned non-zero for ${id}`);
    if (installed) {
      if (ok(await ctx.runCli(bin, ["plugin", "enable", id]))) {
        try {
          removeLegacyTraeCli(ctx, sel);
          removeHelperHooks(ctx, sel);
        } catch (error) {
          ctx.error(error.message);
          return { status: "failed", fatal: true };
        }
      } else if (!native) {
        ctx.warn(ctx.t(
          "Plugin installed but could not be enabled; keeping the deprecated TRAE CLI Hooks integration.",
          "插件已安装但未能启用；保留弃用的 TRAE CLI Hooks 集成。",
        ));
      }
    }
    if (native) {
      const { config } = codexFiles(ctx, sel);
      ctx.editText(config, (text) => ensureCodexConfigText(text ?? "", id));
      ctx.info(`${ctx.t("Codex plugin enabled in", "Codex 插件已在配置中启用：")} ${config}`);
    } else {
      ctx.info(`${ctx.t("Codex-format plugin installed:", "Codex 格式插件已安装：")} ${bin} -> ${id}`);
    }
    return { status: "done" };
  },

  /** Only the legacy TraeCode CLI hooks are the installer's to remove (install.sh:2923-2929). */
  async uninstall(ctx, sel) {
    if (sel.publicId !== "trae-cli") return { status: "skipped" };
    try {
      removeTraeCliConfigs(ctx, { ...sel, bin: sel.bin || "trae-cli" });
    } catch (error) {
      ctx.error(error.message);
      return { status: "failed", fatal: true };
    }
    ctx.remove(ctx.paths.integration("trae-cli"));
    ctx.info(ctx.t("Removed TRAE CLI OpenViking hooks and MCP config.", "已移除 TRAE CLI OpenViking hooks 与 MCP 配置。"));
    return { status: "done" };
  },

  async validate(ctx, sel) {
    const problems = [];
    if (!ctx.hasCli(sel.bin)) return { level: "ok", agentFatal: false, problems };
    const list = (await ctx.runCli(sel.bin, ["plugin", "list"], { readOnly: true })).stdout || "";
    if (list.includes(PLUGIN_NAME)) {
      ctx.info(`${sel.bin}: ${PLUGIN_NAME} ${ctx.t("visible in plugin list", "已出现在插件列表")}`);
    } else {
      const message = `${sel.bin}: ${PLUGIN_NAME} ${ctx.t("not visible in plugin list", "未出现在插件列表")}`;
      ctx.warn(message);
      problems.push(message);
    }
    if (isNativeCodexBin(ctx.platform, sel.bin)) {
      const { path, probe, execPath } = ctx.platform;
      const cacheDir = path.join(codexFiles(ctx, sel).home, "plugins", "cache", marketplaceName(ctx.platform), PLUGIN_NAME);
      const cached = cachedProxies(probe, path, cacheDir).at(-1);
      if (cached) {
        if (ok(await ctx.runCli(execPath, ["--check", cached], { readOnly: true }))) {
          ctx.info(`codex: ${ctx.t("cached stdio proxy parses", "缓存中的 stdio 代理语法正常")} (${cached})`);
        } else {
          problems.push(`codex: node --check ${cached}`);
        }
      }
    }
    return { level: problems.length ? "warn" : "ok", agentFatal: false, problems };
  },

  nextSteps(ctx, sel) {
    if (!ctx.hasCli(sel.bin)) return null;
    const label = codexBinLabel(ctx, sel.bin);
    const id = pluginId(ctx.platform);
    // Codex has only `plugin remove`, TraeCode CLI only `plugin uninstall`.
    const remove = isTraeBin(ctx.platform, sel.bin) ? "uninstall" : "remove";
    const automatic = (ctx.state.codexGitBins || []).includes(sel.bin);
    const restart = ctx.t(`restart ${label}`, `重启 ${label}`);
    const command = codexCommandForUser(ctx, sel.bin);
    return {
      harness: sel.publicId || "codex",
      title: label,
      // Codex runs plugin hooks only after the user trusts them (host-codex.md §2).
      next: ctx.platform.isWindows && isNativeCodexBin(ctx.platform, sel.bin)
        ? ctx.t(`${restart}, then trust the OpenViking hooks in /hooks (in the Codex app: Settings > Hooks)`,
          `${restart}，然后在 /hooks 中信任 OpenViking hooks（Codex app 中为“设置 > Hooks”）`)
        : restart,
      updates: automatic
        ? ctx.t(`automatic; ${label} upgrades the marketplace when it starts`, `自动；${label} 启动时升级 marketplace`)
        : ctx.t("re-run this installer", "重新运行本安装脚本"),
      verify: ctx.t("run the $ov-memory-doctor skill in a session", "在会话中运行 $ov-memory-doctor skill"),
      // PowerShell 5.1 has no `&&`.
      uninstall: [`${command} plugin ${remove} ${id}`, `${command} plugin marketplace remove ${marketplaceName(ctx.platform)}`]
        .join(ctx.platform.isWindows ? "; " : " && "),
    };
  },
};
