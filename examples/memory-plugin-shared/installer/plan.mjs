/**
 * The Review screen and the confirmation (install.sh:3952-4155).
 *
 * Host modules record what they will change with ctx.plan(); this module
 * prints those records in install.sh's order, with the lines that belong to
 * no single host: ovcli.conf, the bundle download and the shared runtime.
 */

import { harness } from "./catalog.mjs";
import { InstallerExit } from "./errors.mjs";
import { maskSecret, effectiveConnection } from "./steps/ovcli.mjs";
import { publicNames } from "./selection.mjs";

// The order install.sh prints host entries in (install.sh:4012-4121); the
// two markers are its shared lines.
export const PLAN_ORDER = Object.freeze([
  "claude", "codex", "@bundle", "cursor", "trae", "trae-cn", "zcode", "copilot", "antigravity", "@shared",
  "kimicode", "codebuddy", "qoder", "opencode", "pi", "dsh", "dsh-desktop", "cli",
]);

const ITEM_INDENT = "      ";

/** One plan record as the lines install.sh's plan_item / plan_paths print. */
export function planEntryLines(platform, entry) {
  const lines = [];
  const paths = (entry.paths || []).map((p) => platform.shortPath(p));
  if (paths.length) lines.push(entry.label ? `${entry.label}: ${paths.join(", ")}` : paths.join(", "));
  for (const command of entry.commands || []) lines.push(command);
  if (entry.note) lines.push(!paths.length && !(entry.commands || []).length && entry.label ? `${entry.label}: ${entry.note}` : entry.note);
  // A record with only a label is one verbatim line ("npm install -g ...").
  if (!lines.length && entry.label) lines.push(entry.label);
  return lines;
}

/** "Selected harnesses" and the command lists (install.sh:3952-3959). */
export function printSelection(ctx, run) {
  const { t } = ctx;
  const sel = run.selection;
  const has = (id) => sel.selected.includes(id);
  ctx.info(`${t("Selected harnesses:", "已选择：")} ${publicNames(sel).join(" ")}`);
  if (has("claude")) ctx.info(`${t("Claude-format commands:", "Claude 格式命令：")} ${sel.claudeBins.join(" ")}`);
  if (sel.traecodeCliBin) ctx.info(`TraeCode CLI 2.0: ${sel.traecodeCliBin}`);
  if (has("codex") && !sel.traecodeCliBin) ctx.info(`${t("Codex-format commands:", "Codex 格式命令：")} ${sel.codexBins.join(" ")}`);
  if (has("dsh")) ctx.info(`${t("DeepSeek Harness profile:", "DeepSeek Harness profile：")} ${sel.dshProfile || harness("dsh").profiles.default}`);
  if (has("dsh-desktop") && ctx.state.dshDesktopCli) {
    ctx.info(`${t("DeepSeek Harness Desktop command:", "DeepSeek Harness Desktop 命令：")} ${ctx.platform.shortPath(ctx.state.dshDesktopCli)}`);
  }
}

/**
 * Collect the hosts' plan records, grouped by harness id, by calling each
 * selection's plan() in turn.
 */
export async function collectPlan(ctx, selections, moduleFor) {
  const groups = new Map();
  for (const sel of selections) {
    const before = ctx.records.plan.length;
    await moduleFor(sel).plan(ctx, sel);
    const added = ctx.records.plan.slice(before);
    const key = sel.id;
    groups.set(key, [...(groups.get(key) || []), ...added]);
  }
  return groups;
}

/** The plan lines in install.sh's order. */
export function planLines(ctx, run, groups) {
  const { t, platform } = ctx;
  const has = (id) => run.selection.selected.includes(id);
  const lines = [platform.shortPath(ctx.paths.ovcliConf)];
  const bundle = platform.shortPath(ctx.bundle.plannedRoot);
  for (const key of PLAN_ORDER) {
    if (key === "@bundle") {
      if (ctx.bundle.mode === "archive" && run.selection.selected.some((id) => harness(id)?.bundle === true)) {
        lines.push(`${bundle} (${t("plugin bundle download", "下载插件包")})`);
      }
      continue;
    }
    if (key === "@shared") {
      if (run.selection.selected.some((id) => harness(id)?.sharedRuntime)) {
        lines.push(`${t("Shared hook runtime", "共享 hook 运行时")}: ${platform.shortPath(ctx.paths.sharedRuntime)}`);
      }
      continue;
    }
    if (!has(key)) continue;
    for (const entry of groups.get(key) || []) lines.push(...planEntryLines(platform, entry));
  }
  return lines;
}

/** The Review step (install.sh:3991-4122). */
export function printPlan(ctx, run, groups) {
  const { t } = ctx;
  const conn = effectiveConnection(ctx.state.connection);
  const origin = ctx.bundle.mode === "dev" ? t("this checkout", "当前 checkout") : t("OpenViking release", "OpenViking 发布版");
  // The Windows installer says once, in the plan header, that it is a beta (build-spec §3).
  const beta = ctx.platform.isWindows ? ` · ${t("Windows (Beta)", "Windows（Beta）")}` : "";
  run.stepHeading(`${t("Review", "确认安装内容")}${beta}`);
  printSelection(ctx, run);
  ctx.info(`${t("Server:", "服务地址：")} ${conn.url || t("(existing settings)", "（沿用现有设置）")}`);
  ctx.info(`API key: ${maskSecret(t, conn.key)}`);
  if (conn.account) ctx.info(`account: ${conn.account}`);
  if (conn.user) ctx.info(`user: ${conn.user}`);
  ctx.info(`${t("Source:", "安装来源：")} ${origin}`);
  ctx.info(t("The install will change:", "安装将修改："));
  for (const line of planLines(ctx, run, groups)) run.io.stdout.write(`${ITEM_INDENT}${line}\n`);
}

/** An ov from pip, cargo or another npm prefix stays; PATH decides which runs (install.sh:4126-4132). */
export function warnOtherCli(ctx) {
  const prefix = ctx.state.cliPrefix;
  if (!prefix) return;
  const { platform, t } = ctx;
  const found = platform.which("ov");
  const ours = platform.path.join(platform.npmBinDir(prefix), "ov");
  if (!found) return;
  const same = platform.isWindows
    ? platform.samePath(platform.path.dirname(found), platform.path.dirname(ours))
    : found === ours;
  if (same) return;
  ctx.warn(t(`Another ov is already installed at ${found}. After the install there will be two, and PATH decides which one runs.`, `已有另一个 ov：${found}。安装后会有两个 ov，实际运行哪个取决于 PATH 顺序。`));
}

/**
 * Without a terminal nobody saw the connection menu, so a run that got no
 * server says what it assumed and how to change it (install.sh:4136-4147).
 */
export function warnDefaultConnection(ctx, run) {
  const { options } = ctx;
  const conn = ctx.state.connection;
  if (ctx.interactive || options.url || options.apiKey !== run.UNSET || conn.curUrl || conn.curKey) return;
  const { t } = ctx;
  const sel = run.selection;
  let bins = "";
  if (sel.claudeBinsArg) bins += ` --claude-bin ${sel.claudeBinsArg}`;
  if (sel.codexBinsArg) bins += ` --codex-bin ${sel.codexBinsArg}`;
  const bold = run.io.color ? "\u001b[1m" : "";
  const reset = run.io.color ? "\u001b[0m" : "";
  run.io.stdout.write("\n");
  ctx.warn(`${bold}${t("No server was given: the plugin is configured for http://127.0.0.1:1933 without an API key.", "未指定服务：插件将连接 http://127.0.0.1:1933，且不带 API key。")}${reset}`);
  ctx.warn(t("To use another server, re-run with its URL and API key:", "如需连接其他服务，请带上服务地址和 API key 重新运行："));
  run.io.stdout.write(`${ITEM_INDENT}${ctx.state.rerunCommand} --yes --harness ${publicNames(sel).join(",")}${bins} --url <server-url> --api-key <api-key>\n\n`);
}

/** Proceed / Cancel; `q` cancels. Cancel exits 0 with nothing written (install.sh:4149-4155). */
export async function confirmPlan(ctx) {
  const { t } = ctx;
  const choice = await ctx.ui.menu(t("Proceed with the install?", "开始安装？"), 0, [t("Proceed", "继续"), t("Cancel", "取消")], { quit: 1 });
  if (choice !== 0) {
    ctx.info(t("Cancelled; nothing was changed.", "已取消，未做任何修改。"));
    throw new InstallerExit(0, "", { quiet: true });
  }
}
