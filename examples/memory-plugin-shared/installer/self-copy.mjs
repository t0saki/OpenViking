/** The commands the installer prints for the user to paste. */

import { isDoubleQuoteSafe, powershellArg } from "../lib/install/registrations.mjs";
import { installSite } from "./bundle.mjs";
import { WINDOWS_LAUNCHER_URL } from "./catalog.mjs";

/**
 * A path as a command the user can paste. POSIX: `~`-shortened. win32: the user is in PowerShell, which does not
 * expand `~` in a native command's argument and does expand `$` and the
 * backtick inside double quotes, so a path under the profile is written as
 * "$env:USERPROFILE\..." when the rest of it is safe there (also keeps a
 * name with a space, an apostrophe or CJK out of the text); any other path
 * is a single-quoted literal, where only a quote needs escaping.
 */
export function commandPath(platform, file) {
  if (!platform.isWindows) return platform.shortPath(file);
  const short = platform.shortPath(file);
  if (short === "~") return '"$env:USERPROFILE"';
  const rest = short.startsWith("~\\") ? short.slice(2) : null;
  if (rest !== null && isDoubleQuoteSafe(rest)) return `"$env:USERPROFILE\\${rest}"`;
  return powershellArg(file);
}

/** `node <script>` as the user types it (commandPath). */
export function nodeCommand(platform, script) {
  return `node ${commandPath(platform, script)}`;
}

/**
 * The command that runs the installer, flags following it: the published
 * launcher for this OS. Hosts append `--uninstall --yes --harness <h>` for their
 * next-steps block.
 */
export function installCommand(platform, installSiteUrl) {
  if (!platform.isWindows) return `curl -fsSL ${installSiteUrl}/install | bash -s --`;
  return `& ([scriptblock]::Create((irm ${WINDOWS_LAUNCHER_URL})))`;
}

/** What the next steps print to remove one harness: the run's install command with `--uninstall --yes --harness <h>`. */
export function uninstallCommand(ctx, harness) {
  const base = ctx.state?.installCommand || installCommand(ctx.platform, installSite(ctx.platform));
  return `${base} --uninstall --yes --harness ${harness}`;
}
