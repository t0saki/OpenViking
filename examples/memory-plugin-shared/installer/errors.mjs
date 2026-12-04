/**
 * Errors that carry the installer's outcome up to install.mjs.
 *
 * Steps throw these instead of calling process.exit, so a test can run a
 * step in-process and still see the exit code install.sh would have used
 * (installer-spec §13).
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

/** A step body that is not written yet. */
export class NotImplementedError extends Error {
  constructor(where) {
    super(`Not implemented yet: ${where}`);
    this.name = "NotImplementedError";
    this.code = "OV_NOT_IMPLEMENTED";
  }
}

export function notImplemented(where) {
  throw new NotImplementedError(where);
}
