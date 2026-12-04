/**
 * Install step for Qoder CLI (qodercli and the CN build qoderclicn): a local
 * marketplace installed through `<cli> plugins ...`.
 *
 * Lifted from install.sh (104af1ba9): qoder_clis/qoder_home :582-595, :4371
 * install, :3007-3012 uninstall, :3766 validate, :4092-4097 plan, :4245-4248
 * next steps; the shared work is in ../steps/marketplace-host.mjs.
 *
 * On Windows the staged hooks use the exec form (`command` + `args`), which
 * Qoder runs without a shell; its shell form needs Git Bash there
 * (Qoder CLI changelog 0.1.32: "Updated Windows hook execution to run via
 * Git Bash"). Qoder documents `args` from 1.1.88, so a CLI that
 * reports an older version keeps the shell form.
 */

import { harness } from "../catalog.mjs";
import { runRegistration } from "../host-shell.mjs";
import {
  QODER_HOOK_ARGS_FLOOR, doctorCommand, installMarketplaceHost, marketplacePaths, marketplaceRegistrations,
  uninstallCommand, uninstallMarketplaceHost, validateMarketplaceHost,
} from "../steps/marketplace-host.mjs";
import { versionAtLeast } from "./claude.mjs";

const HOST = "qoder";
const LABEL = "Qoder CLI";
const CLIS = ["qodercli", "qoderclicn"];

/**
 * Whether one Qoder build can be started. The catalog's known install
 * locations belong to the harness, so on Windows the native
 * `.qoder\bin\qodercli\qodercli.exe` (https://qoder.com/install.ps1) also answers for
 * `qoderclicn`; a CN build that resolves only to qodercli's own file is not
 * there, or both builds would be served from one binary and one config root.
 */
function cliFound(ctx, cli) {
  if (!ctx.hasCli(cli)) return false;
  if (!ctx.platform.isWindows || cli === "qodercli") return true;
  const file = String(ctx.resolveCli(cli).file || "").toLowerCase();
  const native = ctx.platform.expandLocations(harness(HOST).cli.known || {}).map((known) => known.toLowerCase());
  return !native.includes(file);
}

/** Every Qoder build found gets the plugin; with none, qodercli is named (install.sh:582-587). */
export function qoderClis(ctx) {
  const found = CLIS.filter((cli) => cliFound(ctx, cli));
  return found.length ? found : ["qodercli"];
}

/** A CLI's config root (install.sh:589-595; catalog paths.homes). */
function qoderHome(ctx, sel, cli) {
  const { path, home } = ctx.platform;
  return sel.paths.homes?.[cli] || path.join(home, cli === "qoderclicn" ? ".qoder-cn" : ".qoder");
}

/**
 * Whether the staged hooks may use the exec form: no Qoder CLI found reports
 * a version below the floor. A version that cannot be read does not block it:
 * current releases support `args`, and the shell form fails outright on a
 * Windows machine without Git Bash.
 */
export function qoderExecAllowed(versions) {
  return versions.every((text) => !/\d+\.\d+\.\d+/u.test(String(text)) || versionAtLeast(text, QODER_HOOK_ARGS_FLOOR));
}

export default {
  ids: [HOST],

  /** win32 only: read each Qoder CLI's version (POSIX writes the template unchanged and asks nothing). */
  async prepare(ctx) {
    if (!ctx.platform.isWindows || ctx.state.qoderExecHooks !== undefined) return;
    const versions = [];
    for (const cli of CLIS.filter((name) => cliFound(ctx, name))) {
      versions.push((await ctx.runCli(cli, ["--version"], { readOnly: true })).stdout || "");
    }
    ctx.state.qoderExecHooks = qoderExecAllowed(versions);
    if (!ctx.state.qoderExecHooks) {
      ctx.warn(ctx.t(
        `Qoder CLI older than ${QODER_HOOK_ARGS_FLOOR} runs plugin hooks through Git Bash on Windows. Update Qoder CLI and re-run this installer to run them without Git Bash.`,
        `早于 ${QODER_HOOK_ARGS_FLOOR} 的 Qoder CLI 在 Windows 上通过 Git Bash 运行插件 hook。升级 Qoder CLI 后重新运行本安装脚本，即可不依赖 Git Bash。`,
      ));
    }
  },

  plan(ctx, sel) {
    for (const cli of qoderClis(ctx)) {
      ctx.plan({ harness: HOST, label: `${LABEL} (${cli})`, paths: [ctx.platform.path.join(qoderHome(ctx, sel, cli), "plugins"), ctx.paths.integration(HOST)] });
    }
  },

  install(ctx, sel) {
    return installMarketplaceHost(ctx, {
      host: HOST,
      clis: qoderClis(ctx),
      qoderExec: ctx.state.qoderExecHooks !== false,
      cliHome: (cli) => qoderHome(ctx, sel, cli),
    });
  },

  async uninstall(ctx, sel) {
    for (const cli of qoderClis(ctx)) {
      await uninstallMarketplaceHost(ctx, { host: HOST, cli, configDir: qoderHome(ctx, sel, cli) });
    }
    return { status: "done" };
  },

  validate(ctx) {
    return validateMarketplaceHost(ctx, { host: HOST, clis: qoderClis(ctx), runRegistration });
  },

  nextSteps(ctx) {
    const { runtime } = marketplacePaths(ctx.platform, HOST);
    const clis = qoderClis(ctx);
    return {
      harness: HOST,
      title: LABEL,
      next: ctx.t(`start a new ${clis.join(" or ")} session`, `新建一个 ${clis.join(" 或 ")} 会话`),
      updates: ctx.t("re-run this installer", "重新运行本安装脚本"),
      verify: doctorCommand(ctx.platform, ctx.platform.path.join(runtime, "scripts", "ov-memory-doctor.mjs")),
      uninstall: uninstallCommand(ctx, HOST),
    };
  },

  registrations(ctx) {
    const { pluginRoot } = marketplacePaths(ctx.platform, HOST);
    const hooksText = ctx.readText(ctx.platform.path.join(pluginRoot, "hooks", "hooks.json"));
    if (hooksText === null) return [];
    const mcpText = ctx.readText(ctx.platform.path.join(pluginRoot, ".mcp.json"));
    return marketplaceRegistrations({ host: HOST, platform: ctx.platform, hooksText, mcpText });
  },
};
