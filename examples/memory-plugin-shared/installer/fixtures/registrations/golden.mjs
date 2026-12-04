/**
 * How a registration golden is built: the inputs, and where each rendered file
 * lands (as a `~` path, or `<plugin>/...` inside a plugin the host installs).
 * Shared by registrations.test.mjs and the Windows replay test.
 */

import path from "node:path";
import { fileURLToPath } from "node:url";

import { renderHost } from "../../../lib/install/registrations.mjs";

const HERE = path.dirname(fileURLToPath(import.meta.url));
// The checkout's hook plugin: the renderer reads its templates from there in tests.
export const TEMPLATE_ROOT = path.resolve(HERE, "..", "..", "..", "..", "agent-hook-plugin");

export const GOLDEN_HOSTS = ["claude", "codex", "cursor", "trae", "trae-cn", "zcode", "copilot", "qoder", "codebuddy",
  "kimicode", "antigravity", "opencode"];
export const GOLDEN_OSES = ["linux", "darwin", "win32"];
export const GOLDEN_VERSION = "GOLDEN";

// A home with a space, an apostrophe and CJK, the cases that break quoting.
export const GOLDEN_INPUTS = {
  linux: { home: "/home/Jane O'Doe 张三", nodeBin: "/usr/bin/node" },
  darwin: { home: "/Users/Jane O'Doe 张三", nodeBin: "/opt/homebrew/bin/node" },
  win32: { home: "C:\\Users\\Jane O'Doe 张三", nodeBin: "C:\\Program Files\\nodejs\\node.exe" },
};

export function goldenFile(host, os) {
  return path.join(HERE, `${host}.${os}.json`);
}

function traeMcp(client, os) {
  const app = client === "trae-cn" ? "Trae CN" : "Trae";
  if (os === "darwin") return `~/Library/Application Support/${app}/User/mcp.json`;
  // %APPDATA%\Trae[ CN]\User, where TRAE keeps its user settings.
  if (os === "win32") return `~/AppData/Roaming/${app}/User/mcp.json`;
  return `~/.${client}/mcp.json`;
}

/** Where each named file of renderHost() is written, per host and OS. */
export function fileLocations(host, os) {
  const market = `~/.openviking/agent-integrations/${host}/marketplace`;
  switch (host) {
    case "cursor": return { hooks: "~/.cursor/hooks.json", mcp: "~/.cursor/mcp.json" };
    case "trae":
    case "trae-cn": return { hooks: `~/.${host}/hooks.json`, mcp: traeMcp(host, os) };
    case "copilot": return { hooks: "~/.copilot/hooks/openviking-copilot.json", mcp: "~/.copilot/mcp-config.json" };
    case "zcode": return { hooks: "~/.zcode/hooks.json", mcp: "~/.zcode/mcp.json", config: "~/.zcode/cli/config.json" };
    case "claude": return {
      pluginHooks: "<plugin>/hooks/hooks.json",
      pluginMcp: "<plugin>/.mcp.json",
      settings: "~/.claude/settings.json",
      statuslineLauncher: "~/.openviking/agent-integrations/claude-code/statusline-launch.mjs",
    };
    case "codex": return { pluginHooks: "<plugin>/hosts/codex/hooks.json", pluginMcp: "<plugin>/hosts/codex/.mcp.json" };
    case "kimicode": return { manifest: "~/.kimi-code/plugins/managed/openviking-memory/kimi.plugin.json" };
    case "qoder":
    case "codebuddy": return {
      pluginHooks: `${market}/openviking-memory/hooks/hooks.json`,
      pluginMcp: `${market}/openviking-memory/.mcp.json`,
      marketplace: `${market}/.${host}-plugin/marketplace.json`,
    };
    case "antigravity": {
      const dir = "~/.gemini/config/plugins/openviking-memory";
      return {
        hooks: `${dir}/hooks.json`,
        mcp: `${dir}/mcp_config.json`,
        "launcher:scripts/hook.mjs": `${dir}/scripts/hook.mjs`,
        "launcher:scripts/uri-guard.mjs": `${dir}/scripts/uri-guard.mjs`,
      };
    }
    case "opencode": return { config: "~/.config/opencode/opencode.json" };
    default: throw new Error(`no file locations for ${host}`);
  }
}

export function goldenInputs(os) {
  const { home, nodeBin } = GOLDEN_INPUTS[os];
  const ovHome = os === "win32" ? `${home}\\.openviking` : `${home}/.openviking`;
  return { home, ovHome, nodeBin, version: GOLDEN_VERSION };
}

/** The golden for one host and OS: `{ host, os, inputs, files, registrations }`. */
export function buildGolden(host, os) {
  const inputs = goldenInputs(os);
  const { files, registrations } = renderHost({ host, os, ...inputs, templateRoot: TEMPLATE_ROOT });
  const where = fileLocations(host, os);
  const placed = {};
  for (const [name, content] of Object.entries(files)) {
    if (!where[name]) throw new Error(`${host}: no location for ${name}`);
    placed[where[name]] = content;
  }
  return { host, os, inputs, files: placed, registrations };
}
