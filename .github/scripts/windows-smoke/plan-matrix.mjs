#!/usr/bin/env node
/**
 * The smoke workflow's matrix from hosts.json: one entry per host x git mode x
 * PowerShell the installer is started from. A host lists only the PowerShells
 * that change anything for it (default ["5.1"]) and the git modes it runs in
 * (default both). OVSMOKE_HOSTS (comma-separated ids) narrows the list.
 * Prints `matrix=<json>` for $GITHUB_OUTPUT.
 */
import { readFileSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const here = path.dirname(fileURLToPath(import.meta.url));
const { hosts } = JSON.parse(readFileSync(path.join(here, "hosts.json"), "utf8"));
const only = String(process.env.OVSMOKE_HOSTS || "").split(",").map((s) => s.trim()).filter(Boolean);
const include = [];
for (const host of hosts) {
  if (only.length && !only.includes(host.id)) continue;
  for (const git of host.git || ["hidden", "present"]) {
    for (const ps of host.powershell || ["5.1"]) include.push({ host: host.id, git, ps });
  }
}
if (!include.length) throw new Error("no host selected");
process.stdout.write(`matrix=${JSON.stringify({ include })}\n`);
