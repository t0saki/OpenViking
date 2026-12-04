/**
 * Install step for Cursor, and the steps every config-driven hook host shares
 * (Cursor, TRAE, TRAE CN, ZCode, GitHub Copilot).
 *
 * These hosts keep their hooks and MCP servers in JSON files the user edits
 * too. Each install assembles the hook plugin under
 * <ovHome>/agent-integrations/<client>, renders the host's hook and MCP
 * templates into those files (lib/install/host-json-config.mjs, which also
 * renders the Windows forms), and copies the skills with ownership records.
 * They differ only in where those files live, the session-start event name,
 * and a few extras (Cursor's rule, ZCode's single config.json, Copilot's
 * hooks directory), which `createConfigHost` takes as options.
 *
 * Behaviour reproduced: install.sh:2766-2903 (assemble, skills),
 * 2903-3040 (uninstall), 3060-3110 (Cursor), 3616-3649 (validate_hook_host),
 * 4062 (plan), 4220-4239 (next steps). Windows: host-cursor.md.
 */

import * as hostJsonConfig from "../../lib/install/host-json-config.mjs";
import { isDoubleQuoteSafe, powershellArg } from "../../lib/install/registrations.mjs";
import { runRegistration } from "../host-shell.mjs";
import { DEFAULT_INSTALL_SITE, DEFAULT_MARKETPLACE_NAME, HOST_SKILLS, PLUGIN_NAME, harness } from "../catalog.mjs";
import { WriteBeforeConfirmError } from "../context.mjs";
import { InstallerExit } from "../errors.mjs";
import { installHostSkills, skillsPredateOwnership, uninstallHostSkills } from "../steps/agent-integration.mjs";

/**
 * Seams a test may replace. `assemble` is the shared copy of the hook plugin into
 * <ovHome>/agent-integrations/<destName> (install.sh:2766-2821); it resolves
 * to the integration root. Imported when first used, so loading the host
 * modules (plan, uninstall) never needs the step module.
 */
export const deps = {
  async assemble(ctx, options) {
    const { assembleAgentIntegration } = await import("../steps/agent-integration.mjs");
    return assembleAgentIntegration(ctx, options);
  },
  runRegistration,
  /** Where the renderer reads the host templates: the installed integration keeps its own. */
  templateRoot: (ctx, root) => root,
};

// ---------------------------------------------------------------------------
// Pieces the host modules share
// ---------------------------------------------------------------------------

/** The plugin id Claude Code knows this plugin by (install.sh:133, 142). */
export function pluginId(platform) {
  return `${PLUGIN_NAME}@${platform.getEnv("OPENVIKING_MARKETPLACE_NAME") || DEFAULT_MARKETPLACE_NAME}`;
}

/**
 * A path as a command the user can paste. POSIX: `~`-shortened, as
 * install.sh's short_path. win32: the user is in PowerShell, which does not
 * expand `~` in a native command's argument, so a path under the profile is
 * written as "$env:USERPROFILE\..." (also keeps a name with a space, an
 * apostrophe or CJK out of the text); any other path is a single-quoted
 * literal, where only a quote needs escaping.
 */
export function commandPath(platform, file) {
  if (!platform.isWindows) return platform.shortPath(file);
  const short = platform.shortPath(file);
  if (short === "~") return '"$env:USERPROFILE"';
  const rest = short.startsWith("~\\") ? short.slice(2) : null;
  if (rest !== null && isDoubleQuoteSafe(rest)) return `"$env:USERPROFILE\\${rest}"`;
  return powershellArg(file);
}

/**
 * The command that removes one harness, as the next-steps block prints it.
 * install.mjs may set `ctx.state.installCommand`; otherwise POSIX gets
 * install.sh's INSTALL_COMMAND (install.sh:121-123) and win32 the engine copy
 * kept for offline uninstall (contracts.md §10).
 */
export function uninstallCommand(ctx, id) {
  let base = ctx.state?.installCommand;
  if (!base && ctx.platform.isWindows) {
    const entry = ctx.platform.path.join(ctx.paths.engineCopy, "memory-plugin-shared", "installer", "install.mjs");
    base = `node ${commandPath(ctx.platform, entry)}`;
  } else if (!base) {
    // ${INSTALL_SITE%/}: one trailing slash dropped.
    const site = (ctx.platform.getEnv("OPENVIKING_INSTALL_SITE") || DEFAULT_INSTALL_SITE).replace(/\/$/u, "");
    base = `curl -fsSL ${site}/install | bash -s --`;
  }
  return `${base} --uninstall --yes --harness ${id}`;
}

/** The `Verify:` line: the integration's own doctor (install.sh:4224-4238). */
export function doctorCommand(ctx, client) {
  const doctor = ctx.platform.path.join(ctx.paths.integration(client), "scripts", "ov-memory-doctor.mjs");
  return `node ${commandPath(ctx.platform, doctor)}`;
}

/** The paths a host step changes, then each skill it installs (install.sh:3970-3975). */
export function hostPlanPaths(skillsDir, paths, platform) {
  return [...paths, ...HOST_SKILLS.map((skill) => platform.path.join(skillsDir, skill))];
}

/** The integration manifest's version, as the renderer stamps it. */
function integrationVersion(ctx, root, kind) {
  try {
    return ctx.readJson(ctx.platform.path.join(root, "hosts", kind, "openviking.integration.json")).version || null;
  } catch {
    return null;
  }
}

/** Arguments every renderer call takes (contracts.md §6): the target OS and the homes it may shorten to. */
function rendererTarget(ctx) {
  return { os: ctx.platform.os, home: ctx.platform.home, ovHome: ctx.paths.ovHome };
}

/** `writeHostJsonConfigs` for this platform. */
export function writeConfigs(ctx, { kind, clientId, hooksPath, mcpPath, root }) {
  hostJsonConfig.writeHostJsonConfigs({
    kind, hooksPath, mcpPath, root, clientId,
    nodeBin: ctx.platform.nodeBin,
    sourceMode: ctx.state?.sourceMode || "",
    ...rendererTarget(ctx),
  });
}

// ---------------------------------------------------------------------------
// The host module factory
// ---------------------------------------------------------------------------

/**
 * Build a HostModule for one config-driven host.
 *
 * @param {object} def
 * @param {string[]} def.ids
 * @param {string} def.kind                       directory under agent-hook-plugin/hosts
 * @param {boolean} [def.adoptSkills]             replace untracked skill copies from before ownership tracking
 * @param {{key: string, arg: string}} def.sessionStart  host event key and hook.mjs argument for the smoke test
 * @param {(ctx, sel) => string[]} def.planPaths  files and dirs before the skills, in install.sh's order
 * @param {(ctx, sel) => {hooks: string, mcp: string}} def.configFiles  files validation reads
 * @param {(ctx, sel, root) => void} def.writeConfigs
 * @param {(ctx, sel, root) => void} [def.beforeSkills]  extras after the configs (Cursor's rule)
 * @param {(ctx, sel, root) => void} [def.afterSkills]   messages and checks after the skills
 * @param {(ctx, sel) => void} def.removeConfigs
 * @param {(ctx, sel) => string[]} [def.extraFiles]      files validation requires beyond the common ones
 * @param {(ctx, sel) => string} def.removedMessage
 * @param {(ctx, sel) => string} def.next
 */
export function createConfigHost(def) {
  const client = (sel) => sel.id;
  const label = (sel) => sel.label || harness(sel.id)?.label || sel.id;
  const integration = (ctx, sel) => ctx.paths.integration(client(sel));

  /** install.sh's set -e: a failing step stops the run with exit 1. */
  async function fatalOnError(ctx, body) {
    try {
      return await body();
    } catch (error) {
      // An InstallerExit (a bundle that failed its checksum) ends the run, as
      // install.sh's `exit` does from inside a step.
      if (error instanceof WriteBeforeConfirmError || error instanceof InstallerExit) throw error;
      // `reported`: the step already printed what went wrong. Otherwise the
      // message goes out as install.sh's Node helper prints it: bare, on stderr.
      if (!error?.reported) ctx.stderr(`${error?.message || String(error)}\n`);
      return { status: "failed", fatal: true };
    }
  }

  function registrations(ctx, sel) {
    if (typeof hostJsonConfig.renderRegistrations !== "function") return [];
    const root = integration(ctx, sel);
    return hostJsonConfig.renderRegistrations({
      kind: def.kind,
      clientId: client(sel),
      root,
      templateRoot: deps.templateRoot(ctx, root),
      nodeBin: ctx.platform.nodeBin,
      version: integrationVersion(ctx, root, def.kind),
      ...rendererTarget(ctx),
    });
  }

  /**
   * The session-start hook as the host runs it. Before the renderer can
   * describe registrations, this is install.sh's own smoke command
   * (install.sh:3643): node <root>/scripts/hook.mjs <event> <client>.
   */
  function sessionStartRegistration(ctx, sel) {
    const rendered = registrations(ctx, sel)
      .find((reg) => reg.role === "hook" && reg.event === def.sessionStart.key);
    if (rendered) return rendered;
    const hook = ctx.platform.path.join(integration(ctx, sel), "scripts", "hook.mjs");
    return {
      host: sel.id, client: client(sel), role: "hook", event: def.sessionStart.key, form: "exec",
      command: ctx.platform.nodeBin, args: [hook, def.sessionStart.arg, client(sel)],
    };
  }

  return {
    ids: def.ids,

    plan(ctx, sel) {
      ctx.plan({
        harness: sel.id,
        label: label(sel),
        paths: hostPlanPaths(sel.paths.skills, def.planPaths(ctx, sel), ctx.platform),
      });
    },

    async install(ctx, sel) {
      return fatalOnError(ctx, async () => {
        const adopt = Boolean(def.adoptSkills) && skillsPredateOwnership(ctx, client(sel));
        await ctx.bundle.ensure();
        const root = await deps.assemble(ctx, { host: def.kind, destName: client(sel) });
        def.writeConfigs(ctx, sel, root);
        def.beforeSkills?.(ctx, sel, root);
        installHostSkills(ctx, client(sel), ctx.platform.path.join(root, "skills"), sel.paths.skills, { adopt });
        def.afterSkills?.(ctx, sel, root);
        return { status: "done" };
      });
    },

    async uninstall(ctx, sel) {
      return fatalOnError(ctx, async () => {
        def.removeConfigs(ctx, sel);
        uninstallHostSkills(ctx, client(sel), sel.paths.skills);
        ctx.remove(integration(ctx, sel));
        ctx.info(def.removedMessage(ctx, sel));
        return { status: "done" };
      });
    },

    /** validate_hook_host (install.sh:3616-3649), the smoke test run the way the host runs the hook. */
    async validate(ctx, sel) {
      const { path, isWindows } = ctx.platform;
      const id = client(sel);
      const root = integration(ctx, sel);
      const problem = (message) => {
        const line = `${id}: ${message}`;
        ctx.warn(line);
        return { level: "fail", agentFatal: true, problems: [line] };
      };
      const required = [
        path.join(root, "scripts", "hook.mjs"),
        path.join(root, "scripts", "uri-guard.mjs"),
        path.join(root, "integration.json"),
        path.join(root, "lib", "agent-hook-runtime.mjs"),
        ...(def.extraFiles?.(ctx, sel) || []),
        ...HOST_SKILLS.map((skill) => path.join(sel.paths.skills, skill, "SKILL.md")),
      ];
      const { hooks, mcp } = def.configFiles(ctx, sel);
      const hooksText = safeRead(ctx, hooks);
      const mcpText = safeRead(ctx, mcp);
      // The Windows PowerShell literal carries no env prefix (build-spec §4);
      // the path marker is how ownsHook and the doctor recognise it there.
      const marker = `agent-integrations/${id}/scripts/hook.mjs`;
      const owned = hooksText.includes("OPENVIKING_INTEGRATION_ID") || (isWindows && hooksText.includes(marker));
      const complete = required.every((file) => ctx.platform.probe.isFile(file))
        && hooksText.includes("scripts/hook.mjs") && hooksText.includes("scripts/uri-guard.mjs") && owned
        && mcpText.includes("mcp-proxy.mjs");
      if (!complete) {
        return problem(ctx.t("OpenViking hook or MCP config is incomplete", "OpenViking hook 或 MCP 配置不完整"));
      }
      for (const script of ["hook.mjs", "uri-guard.mjs"]) {
        const check = await ctx.runCli(ctx.platform.nodeBin, ["--check", path.join(root, "scripts", script)]);
        if (check.status !== 0) {
          const line = `${id}: ${(check.stderr || check.error?.message || "node --check failed").trim()}`;
          ctx.error(line);
          return { level: "fail", agentFatal: true, problems: [line] };
        }
      }
      const smoke = await deps.runRegistration(sessionStartRegistration(ctx, sel), {
        platform: ctx.platform,
        stdin: "{}",
        env: { OPENVIKING_MEMORY_ENABLED: "0" },
      });
      if (smoke.code !== 0) {
        return problem(ctx.t("installed Hook runtime failed its smoke test", "已安装的 Hook 运行时 smoke test 失败"));
      }
      ctx.info(`${id}: ${ctx.t("hooks, MCP and skills are configured", "hooks、MCP 与 skill 已配置")}`);
      return { level: "ok", agentFatal: false, problems: [] };
    },

    nextSteps(ctx, sel) {
      return {
        harness: sel.id,
        title: label(sel),
        next: def.next(ctx, sel),
        updates: ctx.t("re-run this installer", "重新运行本安装脚本"),
        verify: doctorCommand(ctx, client(sel)),
        uninstall: uninstallCommand(ctx, sel.id),
      };
    },

    registrations,
  };
}

/** A config file's text for the grep-style checks; "" when absent or unreadable. */
function safeRead(ctx, file) {
  try {
    return (file && ctx.readText(file)) || "";
  } catch {
    return "";
  }
}

/** `restart <label>` (install.sh:4227). */
export function restartNext(ctx, label) {
  return ctx.t(`restart ${label}`, `重启 ${label}`);
}

// ---------------------------------------------------------------------------
// Cursor
// ---------------------------------------------------------------------------

const RULE_FILE = "openviking-memory.mdc";

/**
 * Older Claude OpenViking plugin ids Cursor may import and run beside ours
 * (install.sh:3063-3073). Silent on any read or parse problem, as install.sh.
 */
export function cursorLegacyClaudePlugins(ctx) {
  const registry = ctx.platform.resolvePath(harness("claude").paths.installedPlugins);
  try {
    const text = registry && ctx.readText(registry);
    if (!text) return "";
    const parsed = JSON.parse(text);
    const current = pluginId(ctx.platform);
    return Object.keys(parsed.plugins || {}).filter((id) => /openviking/i.test(id) && id !== current).join(", ");
  } catch {
    return "";
  }
}

const rulePath = (ctx, sel) => ctx.platform.path.join(sel.paths.rules, RULE_FILE);

export default createConfigHost({
  ids: ["cursor"],
  kind: "cursor",
  adoptSkills: true,
  sessionStart: { key: "sessionStart", arg: "sessionStart" },
  planPaths: (ctx, sel) => [sel.paths.hooks, sel.paths.mcp, rulePath(ctx, sel), ctx.paths.integration("cursor")],
  configFiles: (ctx, sel) => ({ hooks: sel.paths.hooks, mcp: sel.paths.mcp }),
  writeConfigs(ctx, sel, root) {
    writeConfigs(ctx, { kind: "cursor", clientId: "cursor", hooksPath: sel.paths.hooks, mcpPath: sel.paths.mcp, root });
  },
  beforeSkills(ctx, sel, root) {
    ctx.mkdir(sel.paths.rules);
    ctx.copyDir(ctx.platform.path.join(root, "hosts", "cursor", "rules", RULE_FILE), rulePath(ctx, sel));
  },
  afterSkills(ctx, sel) {
    const { t } = ctx;
    ctx.info(`${t("Cursor hooks installed:", "Cursor hooks 已安装：")} ${sel.paths.hooks}`);
    ctx.info(`${t("Cursor MCP installed:", "Cursor MCP 已安装：")} ${sel.paths.mcp}`);
    const dir = ctx.platform.shortPath(ctx.platform.path.dirname(sel.paths.hooks));
    ctx.info(t(`Cursor Rule and Skill installed under ${dir}.`, `Cursor Rule 与 Skill 已安装到 ${dir}。`));
    const legacy = cursorLegacyClaudePlugins(ctx);
    if (legacy) {
      ctx.warn(`${t("Cursor may also import these older Claude OpenViking plugins and run duplicate Hooks:", "Cursor 还可能导入以下旧版 Claude OpenViking 插件并重复执行 Hook：")} ${legacy}`);
      ctx.warn(t("Upgrade or remove those legacy plugin ids, then restart Cursor.", "请升级或移除这些旧插件 id，然后重启 Cursor。"));
    }
  },
  removeConfigs(ctx, sel) {
    // `os`: on win32 the rewrite retries a rename Cursor briefly blocks by holding the file open.
    hostJsonConfig.removeHostJsonConfigs({ hooksPath: sel.paths.hooks, mcpPath: sel.paths.mcp, os: ctx.platform.os });
    ctx.remove(rulePath(ctx, sel));
  },
  extraFiles: (ctx, sel) => {
    const root = ctx.paths.integration("cursor");
    return [
      ctx.platform.path.join(root, "plugin.json"),
      ctx.platform.path.join(root, "lib", "uri-guard.mjs"),
      rulePath(ctx, sel),
    ];
  },
  removedMessage: (ctx) => ctx.t("Removed the Cursor OpenViking integration.", "已移除 Cursor OpenViking 集成。"),
  next: (ctx) => restartNext(ctx, "Cursor"),
});
