/**
 * Install step for the OpenViking CLI (ov) from npm.
 * Behaviour to reproduce: installer-spec §8 cli; install.sh:3870-3928
 * (choose_cli_prefix, install_cli), :4114-4120 (plan), :4125-4132
 * (warn_other_cli), :4275-4278 (next steps), :3053-3055 (uninstall).
 * Interface: ./index.mjs HostModule. The warning about another ov printed
 * after the plan (install.sh warn_other_cli) lives in ../plan.mjs.
 *
 * npm lays out a global prefix differently on Windows: packages in
 * `<prefix>\node_modules`, executables (`ov.cmd`) in `<prefix>` itself, and
 * the default prefix is %APPDATA%\npm
 * (https://docs.npmjs.com/cli/v11/configuring-npm/folders).
 */

import fs from "node:fs";

import { CLI_PACKAGE } from "../catalog.mjs";
import { rerunText } from "./opencode.mjs";

const NPM_FLAGS = ["--ignore-scripts", "--no-audit", "--no-fund"];

/** The directories `npm install -g --prefix P` writes to. */
export function npmGlobalDirs(platform, prefix) {
  const p = platform.path;
  return platform.isWindows
    ? [p.join(prefix, "node_modules"), prefix]
    : [p.join(prefix, "lib", "node_modules"), p.join(prefix, "bin")];
}

function inside(platform, dir, parent) {
  if (!parent) return false;
  const rel = platform.path.relative(parent, dir);
  // win32 relative() compares case-insensitively and returns an absolute path across drives.
  return !platform.path.isAbsolute(rel) && rel !== ".." && !rel.startsWith(`..${platform.sep}`);
}

/**
 * install.sh dir_writable: the directory, or the nearest one above it that
 * exists, is writable. On Windows fs.access(W_OK) reads only the read-only
 * attribute, not the ACL, so a system-wide prefix such as Program Files
 * would look writable to it; such locations count as not writable, and
 * anything in the user's own profile as writable.
 *
 * @param {(dir: string, mode: number) => void} [access] fs.accessSync stand-in
 */
export function dirWritable(platform, dir, access = fs.accessSync) {
  const p = platform.path;
  let current = dir;
  while (!platform.probe.exists(current)) {
    const parent = p.dirname(current);
    if (parent === current) return false;
    current = parent;
  }
  if (!platform.probe.isDirectory(current)) return false;
  if (platform.isWindows) {
    // nvm-windows puts a junction at C:\Program Files\nodejs that points
    // into the profile (%LOCALAPPDATA%\nvm\v<version>), so the target decides.
    const target = platform.probe.realpath(current) || current;
    if ([platform.home, platform.appData, platform.localAppData].some((root) => inside(platform, target, root))) return true;
    const system = ["ProgramFiles", "ProgramFiles(x86)", "ProgramW6432", "SystemRoot"].map((name) => platform.getEnv(name));
    if (system.some((root) => inside(platform, target, root))) return false;
  }
  try {
    access(current, fs.constants.W_OK);
    return true;
  } catch {
    return false;
  }
}

/**
 * What `npm prefix -g` printed, as install.sh's `$(npm prefix -g || true)`
 * keeps it: the output even when npm exits non-zero, trailing newlines (and
 * the \r of a Windows line end) removed.
 */
export function npmPrefixFrom(stdout) {
  return String(stdout || "").replace(/[\r\n]+$/u, "");
}

/**
 * install.sh choose_cli_prefix: npm's global prefix, unless writing there
 * needs elevation (a system Node.js); then the catalog fallback (paths.fallbackPrefix),
 * passed to npm as --prefix.
 */
export function chooseCliPrefix(platform, npmPrefix, fallback, access) {
  const prefix = npmPrefixFrom(npmPrefix);
  if (prefix && npmGlobalDirs(platform, prefix).every((dir) => dirWritable(platform, dir, access))) return prefix;
  return fallback;
}

/**
 * Whether npm gets `--prefix <prefix>`. POSIX keeps install.sh's test, the
 * prefix string equal to ~/.local (install.sh:3907), even when npm's own
 * prefix is ~/.local. Windows passes it only when npm's own prefix was
 * passed over, so the usual %APPDATA%\npm install stays a plain `npm -g`.
 */
export function passesPrefix(platform, prefix, npmPrefix, fallback) {
  if (!prefix) return false;
  return platform.isWindows ? !platform.samePath(prefix, npmPrefixFrom(npmPrefix)) : prefix === fallback;
}

/**
 * The command that removes the CLI again. POSIX prints `~/.local` as
 * install.sh does (cli_uninstall_command); Windows prints the full path,
 * quoted, because neither cmd.exe nor Windows PowerShell expands `~` in an
 * argument to npm.
 */
export function cliUninstallCommand(platform, prefix, withPrefix) {
  if (!withPrefix) return `npm uninstall -g ${CLI_PACKAGE}`;
  const shown = platform.isWindows ? `"${prefix}"` : platform.shortPath(prefix);
  return `npm uninstall -g --prefix ${shown} ${CLI_PACKAGE}`;
}

/** The ov a prefix gets: `<prefix>/bin/ov`, or `<prefix>\ov.cmd` on Windows. */
export function ovPath(platform, prefix) {
  return platform.path.join(platform.npmBinDir(prefix), platform.isWindows ? "ov.cmd" : "ov");
}

/** Whether this machine has a published @openviking/cli build (no win32-arm64 one, installer-spec §14). */
export function cliSupported(platform, spec) {
  const archs = spec.archs?.[platform.os];
  return !archs || archs.includes(platform.arch);
}

export function createCliHost({ access = fs.accessSync } = {}) {
  // Per-run facts: the prefix (also in ctx.state.cliPrefix), whether npm
  // gets it as --prefix, and whether ov now works.
  const runs = new WeakMap();
  const facts = (ctx) => {
    if (!runs.has(ctx)) runs.set(ctx, { prefix: null, passPrefix: false, installed: false, prepared: false });
    return runs.get(ctx);
  };
  const fallbackPrefix = (ctx, sel) => ctx.platform.resolvePath(sel.spec.paths.fallbackPrefix);

  const host = {
    ids: ["cli"],

    /** Pick the npm prefix before Review, read-only (install.sh:4339). */
    async prepare(ctx, sel) {
      const state = facts(ctx);
      state.prepared = true;
      if (!cliSupported(ctx.platform, sel.spec) || !ctx.hasCli("npm")) return;
      const result = await ctx.runCli("npm", ["prefix", "-g"], { readOnly: true, timeoutMs: 60_000 });
      const fallback = fallbackPrefix(ctx, sel);
      state.prefix = chooseCliPrefix(ctx.platform, result.stdout, fallback, access);
      state.passPrefix = passesPrefix(ctx.platform, state.prefix, result.stdout, fallback);
      ctx.state.cliPrefix = state.prefix;
    },

    plan(ctx, sel) {
      const { prefix } = facts(ctx);
      if (!cliSupported(ctx.platform, sel.spec)) {
        ctx.plan({ harness: sel.id, label: ctx.t("CLI (ov): skipped, no Windows on Arm build yet", "CLI (ov)：暂无 Windows on Arm 版本，跳过") });
        return;
      }
      if (!prefix) {
        ctx.plan({ harness: sel.id, label: ctx.t("CLI (ov): skipped, npm not found", "CLI (ov)：未找到 npm，跳过") });
        return;
      }
      ctx.plan({ harness: sel.id, label: `npm install -g ${CLI_PACKAGE}@latest (${ctx.platform.shortPath(ovPath(ctx.platform, prefix))})` });
      // install.sh `[ -f "$CLI_SETTINGS" ]`.
      if (!ctx.platform.probe.isFile(sel.paths.settings)) {
        ctx.plan({
          harness: sel.id,
          label: `${ctx.platform.shortPath(sel.paths.settings)} (${ctx.t("CLI display language: English", "CLI 显示语言：中文")})`,
        });
      }
    },

    async install(ctx, sel) {
      const { platform } = ctx;
      const state = facts(ctx);
      if (!cliSupported(platform, sel.spec)) {
        ctx.notDone(ctx.t(
          `The OpenViking CLI has no Windows on Arm build yet, so it was skipped; the agents use the same connection without it.`,
          `OpenViking CLI 暂无 Windows on Arm 版本，已跳过；各 Agent 不依赖它，照常使用同一份连接。`,
        ));
        return { status: "skipped" };
      }
      if (!state.prepared) await host.prepare(ctx, sel);
      const { prefix } = state;
      if (!prefix) {
        ctx.notDone(ctx.t(`npm not found; skipped the CLI. Install it later with: npm install -g ${CLI_PACKAGE}`,
          `未找到 npm，跳过 CLI。之后可以运行：npm install -g ${CLI_PACKAGE}`));
        return { status: "skipped" };
      }
      // The platform binary comes in as an optional dependency; the package's
      // own postinstall only prints a banner. npm's own prefix is not passed
      // back: npm masks anything UUID-like in what it prints, paths included.
      const args = ["install", "-g", `${CLI_PACKAGE}@latest`, ...NPM_FLAGS];
      if (state.passPrefix) args.push("--prefix", prefix);
      // install.sh lets npm print to the terminal (its progress and errors);
      // `echo` asks runCli to pass the output through as well.
      const npm = await ctx.runCli("npm", args, { timeoutMs: 600_000, echo: true });
      if (npm.status !== 0) {
        ctx.notDone(ctx.t(`npm could not install the CLI. Try again later with: npm install -g ${CLI_PACKAGE}`,
          `npm 安装 CLI 失败。之后可以重试：npm install -g ${CLI_PACKAGE}`));
        return { status: "skipped" };
      }
      const ov = ovPath(platform, prefix);
      // Until a display language is saved, ov asks for one, and without a
      // terminal it exits instead of running the command (install.sh:138-140).
      if (!platform.probe.isFile(sel.paths.settings)) await ctx.runCli(ov, ["language", ctx.t("en", "zh-CN")]);
      const versionRun = await ctx.runCli(ov, ["--version"]);
      if (versionRun.status !== 0) {
        ctx.notDone(ctx.t(`The CLI was installed but ${ov} --version failed.`, `CLI 已安装，但 ${ov} --version 运行失败。`));
        return { status: "skipped" };
      }
      state.installed = true;
      ctx.info(`${ctx.t("CLI installed:", "CLI 已安装：")} ${ov} (${npmPrefixFrom(versionRun.stdout)})`);
      const binDir = platform.shortPath(platform.npmBinDir(prefix));
      const found = platform.which("ov");
      if (!found) {
        ctx.warn(ctx.t(`${binDir} is not on PATH; add it to run ov.`, `${binDir} 不在 PATH 中，加进去后才能直接运行 ov。`));
      } else if (!isSameOv(platform, found, ov)) {
        ctx.warn(ctx.t(
          `ov on PATH is ${found}, not the one just installed; move ${binDir} ahead in PATH or remove the other.`,
          `PATH 中的 ov 是 ${found}，不是刚装的这个；请把 ${binDir} 在 PATH 中前移，或删掉另一个。`,
        ));
      }
      return { status: "done" };
    },

    // The CLI stays; the uninstall prints how to remove it (install.sh:3053-3055).
    async uninstall(ctx) {
      ctx.info(`${ctx.t("The CLI is removed with:", "CLI 用这条命令卸载：")} npm uninstall -g ${CLI_PACKAGE}`);
      return { status: "done" };
    },

    // install.sh checks `ov --version` inside the install step; nothing more here.
    async validate() {
      return { level: "ok", agentFatal: false, problems: [] };
    },

    nextSteps(ctx, sel) {
      const state = facts(ctx);
      if (!state.installed) return null;
      return {
        harness: sel.id,
        title: "CLI (ov)",
        next: ctx.t("run ov health, which uses the same credentials", "运行 ov health，它使用同一份凭据"),
        updates: rerunText(ctx),
        verify: null,
        uninstall: cliUninstallCommand(ctx.platform, state.prefix, state.passPrefix),
      };
    },
  };
  return host;
}

/** Whether the ov PATH finds is the one in `ov`'s directory (win32: ov.cmd or ov.exe there, compared as Windows does). */
function isSameOv(platform, found, ov) {
  if (!platform.isWindows) return found === ov;
  return platform.samePath(platform.path.dirname(found), platform.path.dirname(ov));
}

export default createCliHost();
