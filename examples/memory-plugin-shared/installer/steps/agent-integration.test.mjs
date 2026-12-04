import assert from "node:assert/strict";
import { existsSync, mkdirSync, mkdtempSync, readFileSync, readdirSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import test from "node:test";

import { HOST_SKILLS } from "../catalog.mjs";
import { createContext } from "../context.mjs";
import { listEngineFiles, markerContent } from "../layout.mjs";
import { createPlatform } from "../platform.mjs";
import { copyEngine } from "../self-copy.mjs";
import {
  assembleAgentIntegration, installHostSkills, removeSharedRuntimeIfUnused, skillsPredateOwnership, uninstallHostSkills,
} from "./agent-integration.mjs";

function write(file, text = "x") {
  mkdirSync(dirname(file), { recursive: true });
  writeFileSync(file, text);
}

function setup(t) {
  const home = mkdtempSync(join(tmpdir(), "ov-assemble-"));
  t.after(() => rmSync(home, { recursive: true, force: true }));
  const bundle = join(home, "bundle");
  const plugin = join(bundle, "agent-hook-plugin");
  for (const rel of ["scripts/hook.mjs", "scripts/statusline.mjs", "hooks/hooks.json", ".claude-plugin/plugin.json", ".codex-plugin/plugin.json",
    ".mcp.json", "commands/ov.md", "mods/x.mjs", "hosts/cursor/rules/r.mdc", "hosts/cursor/fixtures/f.json", "hosts/trae/host.mjs",
    "node_modules/dep/index.js", "lib/node_modules/nested.js", "plugin.json"]) {
    write(join(plugin, rel));
  }
  for (const skill of HOST_SKILLS) write(join(plugin, "skills", skill, "SKILL.md"), skill);
  write(join(bundle, "memory-plugin-shared", "lib", "install", "host-json-config.mjs"), "new");
  const platform = createPlatform({ env: { ...process.env, HOME: home, USERPROFILE: home, OPENVIKING_HOME: "" } });
  const ctx = createContext({ platform, io: { stdout: { write() {} }, stderr: { write() {} }, color: false } });
  ctx.bundle = { mode: "dev", root: bundle, dir: (sub) => (existsSync(join(bundle, sub)) ? join(bundle, sub) : null) };
  return { home, ctx, platform };
}

test("assemble: one host's files, no Claude/Codex packaging, no node_modules; integration.json survives", (t) => {
  const { home, ctx } = setup(t);
  const dest = join(home, ".openviking", "agent-integrations", "cursor");
  assert.throws(() => assembleAgentIntegration(ctx, { host: "cursor", destName: "cursor" }), /before the plan is confirmed/u);
  ctx.confirm();
  write(join(dest, "integration.json"), '{"installedAt":"then"}');
  write(join(dest, "stale.txt"));
  write(join(home, ".openviking", "agent-integrations", "memory-plugin-shared", "lib", "install", "old.mjs"));
  write(join(home, ".openviking", "agent-integrations", "memory-plugin-shared", "lib", "runtime.mjs"), "kept");

  assert.equal(assembleAgentIntegration(ctx, { host: "cursor", destName: "cursor" }), dest);
  assert.deepEqual(readdirSync(join(dest, "hosts")), ["cursor"]);
  assert.ok(existsSync(join(dest, "hosts", "cursor", "rules", "r.mdc")));
  for (const gone of ["hosts/cursor/fixtures", "scripts/statusline.mjs", "hooks", ".claude-plugin", ".codex-plugin", ".mcp.json", "commands", "mods", "node_modules", "lib/node_modules", "stale.txt"]) {
    assert.ok(!existsSync(join(dest, gone)), gone);
  }
  assert.ok(existsSync(join(dest, "scripts", "hook.mjs")));
  assert.equal(readFileSync(join(dest, "integration.json"), "utf8"), '{"installedAt":"then"}');
  const shared = join(home, ".openviking", "agent-integrations", "memory-plugin-shared", "lib");
  assert.deepEqual(readdirSync(join(shared, "install")), ["host-json-config.mjs"], "install/ is replaced whole");
  assert.equal(readFileSync(join(shared, "runtime.mjs"), "utf8"), "kept", "modules beside install/ stay");

  const kimi = join(home, "kimi-bundle");
  assert.equal(assembleAgentIntegration(ctx, { host: "kimicode", destName: "kimicode", bundleRoot: kimi }), join(kimi, "agent-integrations", "kimicode"));
});

test("skills: installed with ownership records, adoption only for pre-ownership installs, removed only when ours", (t) => {
  const { home, ctx } = setup(t);
  ctx.confirm();
  const source = join(home, "bundle", "agent-hook-plugin", "skills");
  const skills = join(home, ".cursor", "skills");
  write(join(home, ".openviking", "agent-integrations", "cursor", "plugin.json"));
  assert.equal(skillsPredateOwnership(ctx, "cursor"), true);
  installHostSkills(ctx, "cursor", source, skills);
  assert.equal(skillsPredateOwnership(ctx, "cursor"), false);
  assert.equal(readFileSync(join(skills, "openviking-memory", "SKILL.md"), "utf8"), "openviking-memory");
  write(join(skills, "ov-memory-doctor", "SKILL.md"), "edited by the user");
  uninstallHostSkills(ctx, "cursor", skills);
  assert.deepEqual(readdirSync(skills), ["ov-memory-doctor"], "an edited skill stays");
});

test("the shared runtime goes once no integration directory is left", (t) => {
  const { home, ctx } = setup(t);
  ctx.confirm();
  const shared = join(home, ".openviking", "agent-integrations", "memory-plugin-shared");
  write(join(shared, "lib", "x.mjs"));
  write(join(home, ".openviking", "agent-integrations", "qoder", "x"));
  removeSharedRuntimeIfUnused(ctx);
  assert.ok(existsSync(shared));
  rmSync(join(home, ".openviking", "agent-integrations", "qoder"), { recursive: true });
  removeSharedRuntimeIfUnused(ctx);
  assert.ok(!existsSync(shared));
});

test("the engine copy holds the engine files and the marker", (t) => {
  const { home, ctx } = setup(t);
  ctx.confirm();
  const dest = copyEngine(ctx, { version: "20261204-abcdef0123" });
  assert.equal(dest, join(home, ".openviking", "installer"));
  assert.equal(readFileSync(join(dest, ".openviking-installer"), "utf8"), markerContent("20261204-abcdef0123"));
  assert.deepEqual(listEngineFiles(dest), listEngineFiles());
  assert.ok(existsSync(join(dest, "memory-plugin-shared", "installer", "install.mjs")));
  assert.ok(!listEngineFiles(dest).some((file) => file.endsWith(".test.mjs")));
});
