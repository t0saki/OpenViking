/**
 * Errors that carry the installer's outcome up to install.mjs.
 *
 * Steps throw these instead of calling process.exit, so a test can run a
 * step in-process and still see the exit code install.sh would have used.
 */

/**
 * Stop the run with this exit code; `message` (already localized) is printed
 * as an error when set. `usage: true` prints the usage text after it, as
 * install.sh does for an unknown argument; `quiet: true` means the message
 * was printed already (a cancel at a prompt, "Cancelled; nothing was changed.").
 */
export class InstallerExit extends Error {
  constructor(code, message = "", { usage = false, quiet = false } = {}) {
    super(message || `exit ${code}`);
    this.name = "InstallerExit";
    this.exitCode = code;
    this.userMessage = message;
    this.usage = usage;
    this.quiet = quiet;
  }
}

/**
 * A step failed the way a failing command fails under install.sh's
 * `set -e`: the run stops with the "stopped unexpectedly" report
 * (install.sh:221-238). `where` names the step, `detail` what failed.
 */
export class StepFailure extends Error {
  constructor(where, detail = "", status = 1) {
    super(`${where}${detail ? `: ${detail}` : ""}`);
    this.name = "StepFailure";
    this.where = where;
    this.detail = detail;
    this.exitCode = status;
  }
}

/**
 * Cancel at a prompt: say what stays, then exit 0. On Windows the launcher
 * may have installed Node.js (OPENVIKING_NODE_SOURCE) before the engine
 * started, and a cancel does not undo that.
 */
export function cancelRun(ctx) {
  const { t, platform } = ctx;
  const nodeDir = platform.isWindows && platform.getEnv("OPENVIKING_NODE_SOURCE") ? platform.path.dirname(platform.execPath) : "";
  ctx.info(nodeDir
    ? t(`Cancelled; nothing else was changed (Node.js was installed in ${nodeDir}).`, `已取消，除已安装的 Node.js（${nodeDir}）外未做其他修改。`)
    : t("Cancelled; nothing was changed.", "已取消，未做任何修改。"));
  throw new InstallerExit(0, "", { quiet: true });
}
