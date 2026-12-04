/**
 * Install step for pi.
 * Behaviour to reproduce: host-pi.md; install.sh:3559-3607 (install),
 * :3795-3818 (validate), :4254-4257 (next steps). Interface: ./index.mjs HostModule.
 *
 * pi loads the extension in-process from its auto-discovery root
 * (~/.pi/agent/extensions/openviking), so installing is copying the directory
 * with its production dependencies (npm ci); nothing is registered
 * (host-pi.md §2-§3).
 */

import { VERSION_FLOORS } from "../catalog.mjs";
import {
  BusyDirectoryError,
  bundleDir,
  nodeCommandHint,
  quitAndRerun,
  removeHint,
  replaceDir,
  rerunText,
  sharedSteps,
  validationResult,
  withoutDependencies,
  nodeCheck,
} from "./opencode.mjs";

// The vendored shared runtime the extension imports (install.sh:3577-3579).
const SHARED_FILES = ["credentials.mjs", "ov-http.mjs", "mcp-proxy-config.mjs"];
const NPM_CI = ["ci", "--omit=dev", "--ignore-scripts", "--no-audit", "--no-fund"];
const BRIDGE_IMPORT = 'await import("./lib/mcp-bridge.mjs")';

/** Whether `version` (x.y.z) is at least `floor`. */
export function versionAtLeast(version, floor) {
  const a = String(version).replace(/^v/u, "").split(".").map((n) => Number.parseInt(n, 10) || 0);
  const b = String(floor).split(".").map((n) => Number.parseInt(n, 10) || 0);
  for (let i = 0; i < 3; i += 1) {
    if ((a[i] || 0) !== (b[i] || 0)) return (a[i] || 0) > (b[i] || 0);
  }
  return true;
}

/**
 * Whether `pi list` still names the extension directory as a package. pi
 * prints the path it stored, which on Windows may use backslashes
 * (host-pi.md §4).
 */
export function listsExtensionPackage(listOutput) {
  return /extensions[\\/]openviking/u.test(String(listOutput || ""));
}

/**
 * `pi remove <extension dir>` as the user types it: `~` on POSIX (install.sh:3806);
 * a quoted full path on Windows, where PowerShell and cmd do not expand `~` for pi.
 */
export function piRemoveHint(platform, dest) {
  return platform.isWindows ? `pi remove "${dest}"` : `pi remove ${platform.shortPath(dest)}`;
}

/**
 * @param {object} [deps]
 * @param {typeof sharedSteps.syncSharedRuntime} [deps.syncSharedRuntime]
 * @param {string} [deps.nodeVersion]  version of the Node that runs npm ci and the import check
 */
export function createPiHost({ syncSharedRuntime = sharedSteps.syncSharedRuntime, nodeVersion = process.versions.node } = {}) {
  return {
    ids: ["pi"],

    plan(ctx, sel) {
      if (!ctx.hasCli("pi")) return;
      ctx.plan({ harness: sel.id, label: sel.label, paths: [sel.paths.extension] });
    },

    async install(ctx, sel) {
      const { platform } = ctx;
      const p = platform.path;
      if (!ctx.hasCli("pi")) {
        ctx.notDone(ctx.t("pi CLI not found; skipping pi extension install.", "未找到 pi 命令，跳过 pi 扩展安装。"));
        return { status: "skipped" };
      }
      if (!ctx.hasCli("npm")) {
        ctx.error(ctx.t("pi: npm is required to install the MCP client", "pi：安装 MCP 客户端需要 npm"));
        return { status: "failed", fatal: true };
      }
      if (!versionAtLeast(nodeVersion, VERSION_FLOORS.piNode)) {
        ctx.error(ctx.t(`pi: Node.js ${VERSION_FLOORS.piNode} or newer is required`, `pi：需要 Node.js ${VERSION_FLOORS.piNode} 或更新版本`));
        // The Windows launcher accepts any Node 22, so an older 22.x reaches this step.
        if (platform.isWindows) {
          ctx.error(ctx.t(
            "Update Node.js (winget upgrade OpenJS.NodeJS.LTS, or https://nodejs.org) and run the installer again.",
            "请更新 Node.js（winget upgrade OpenJS.NodeJS.LTS，或访问 https://nodejs.org）后重新运行安装程序。",
          ));
        }
        return { status: "failed", fatal: true };
      }
      const root = await ctx.bundle.ensure();
      const pluginDir = bundleDir(ctx, root, "pi-coding-agent-extension");
      if (!pluginDir) {
        ctx.warn(ctx.t("pi extension sources not found; skipping.", "未找到 pi 扩展源码，跳过。"));
        return { status: "skipped" };
      }
      // install.sh ignores a failed sync here; the file check below catches what matters.
      try { await syncSharedRuntime(ctx); } catch {}
      if (SHARED_FILES.some((name) => !ctx.exists(p.join(pluginDir, "shared", name)))) {
        ctx.warn(ctx.t(
          "pi extension shared runtime is missing; run node examples/memory-plugin-shared/sync.mjs and retry.",
          "未找到 pi 扩展的共享运行时；请先运行 node examples/memory-plugin-shared/sync.mjs 再重试。",
        ));
        return { status: "skipped" };
      }

      const dest = sel.paths.extension;
      // Staged beside extensions/, not in it: pi loads every extensions/*/index.ts,
      // so a leftover from an interrupted run must not sit there.
      const agentDir = p.dirname(p.dirname(dest));
      const staged = p.join(agentDir, `.openviking-extension.${process.pid}.tmp`);
      ctx.remove(staged);
      // install.sh stages in <dest>.tmp; one an interrupted install.sh left behind
      // would be loaded by pi as a second copy (install.sh:3584-3585 removes it too).
      ctx.remove(`${dest}.tmp`);
      ctx.copyDir(pluginDir, staged, { filter: withoutDependencies(platform) });
      // Both unredirected in install.sh (install.sh:3588-3589): npm's progress and
      // any error reach the user as they happen.
      const npm = await ctx.runCli("npm", NPM_CI, { cwd: staged, timeoutMs: 600_000, echo: true });
      const bridge = npm.status === 0
        ? await ctx.runCli(platform.execPath, ["--input-type=module", "-e", BRIDGE_IMPORT], { cwd: staged, echo: true })
        : null;
      if (!bridge || bridge.status !== 0) {
        ctx.error(ctx.t("pi: dependency installation failed; the existing extension was kept", "pi：依赖安装失败，已保留现有扩展"));
        ctx.remove(staged);
        return { status: "failed", fatal: true };
      }
      try {
        replaceDir(ctx, staged, dest, { aside: p.join(agentDir, `.openviking-extension.${process.pid}.previous`) });
      } catch (error) {
        ctx.remove(staged);
        if (!(error instanceof BusyDirectoryError)) throw error;
        ctx.notDone(quitAndRerun(ctx, "pi", dest));
        return { status: "failed" };
      }
      // Auto-discovery already loads the copy; a "packages" entry an older
      // installer added for the same path would load it twice, so it is
      // dropped. `pi remove` on a local path edits settings only (install.sh:3597-3605).
      await ctx.runCli("pi", ["remove", dest]);
      ctx.info(`${ctx.t("pi extension installed (auto-discovered):", "pi 扩展已安装（自动发现）：")} ${dest}`);
      return { status: "done" };
    },

    // install.sh's --uninstall leaves pi alone; next steps print the command (install.sh:270).
    async uninstall() {
      return { status: "skipped" };
    },

    async validate(ctx, sel) {
      const p = ctx.platform.path;
      const dest = sel.paths.extension;
      const problems = [];
      const fail = (message) => { ctx.warn(message); problems.push(message); };
      if (ctx.exists(p.join(dest, "index.ts")) || ctx.exists(p.join(dest, "index.js"))) {
        ctx.info(`pi: openviking-memory ${ctx.t("extension files present (auto-discovered)", "扩展文件已存在（自动发现）")}`);
      } else {
        fail(`pi: openviking-memory ${ctx.t("extension files not found", "未找到扩展文件")}`);
      }
      if (ctx.hasCli("pi")) {
        const list = await ctx.runCli("pi", ["list"], { readOnly: true });
        if (listsExtensionPackage(list.stdout)) {
          const remove = piRemoveHint(ctx.platform, dest);
          fail(`pi: openviking-memory ${ctx.t(
            `still registered as a package (duplicate load); run ${remove}`,
            `仍作为 package 注册（会重复加载）；请运行 ${remove}`,
          )}`);
        }
      }
      for (const file of [p.join(dest, "shared", "recall-core.mjs"), p.join(dest, "shared", "mcp-proxy-config.mjs")]) {
        if (ctx.exists(file) && !await nodeCheck(ctx, file)) problems.push(`pi: node --check ${file}`);
      }
      const bridge = ctx.exists(dest)
        ? await ctx.runCli(ctx.platform.execPath, ["--input-type=module", "-e", BRIDGE_IMPORT], { cwd: dest, readOnly: true })
        : { status: 1 };
      if (bridge.status !== 0) problems.push(`pi: ${p.join(dest, "lib", "mcp-bridge.mjs")} failed to load`);
      return validationResult(problems, false);
    },

    nextSteps(ctx, sel) {
      if (!ctx.hasCli("pi")) return null;
      return {
        harness: sel.id,
        title: "pi",
        next: ctx.t("restart pi", "重启 pi"),
        updates: rerunText(ctx),
        verify: nodeCommandHint(ctx, ctx.platform.path.join(sel.paths.extension, "scripts", "ov-memory-doctor.mjs")),
        uninstall: removeHint(ctx, [sel.paths.extension]),
      };
    },
  };
}

export default createPiHost();
