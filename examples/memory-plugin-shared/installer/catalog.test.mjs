import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { win32 } from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";

import {
  ACCEPTED_HARNESS_IDS, ALIASES, ENV_VARS, FLAGS, HARNESSES, INSTALL_ORDER, MENU_ORDER, UNINSTALL_IDS, harness,
} from "./catalog.mjs";
import { detectHarness, resolveHarnessPaths } from "./detect.mjs";
import { HOST_MODULES, hostModule } from "./hosts/index.mjs";
import { createPlatform, memoryProbe } from "./platform.mjs";

const installSh = readFileSync(fileURLToPath(new URL("../install.sh", import.meta.url)), "utf8");

test("every flag install.sh parses is in the catalog, and back", () => {
  const parse = installSh.slice(installSh.indexOf('while [ "$#" -gt 0 ]; do'), installSh.indexOf("# Interactive prompts read from /dev/tty"));
  const shFlags = new Set([...parse.matchAll(/^\s+((?:-[-\w]+\|?)+)\)/gmu)].flatMap((m) => m[1].split("|")));
  const catalogFlags = new Set(FLAGS.filter((f) => !f.launcherOnly).flatMap((f) => f.names));
  assert.deepEqual([...catalogFlags].sort(), [...shFlags].sort());
});

test("the harness ids match install.sh's usage line", () => {
  const line = /--harness LIST\s+Comma-separated harnesses: ([^.]+)\./u.exec(installSh)[1];
  assert.deepEqual(line.split(",").map((s) => s.trim()), [...ACCEPTED_HARNESS_IDS]);
  for (const id of ACCEPTED_HARNESS_IDS) assert.ok(harness(id) || ALIASES[id], id);
});

test("install order matches install.sh's main sequence", () => {
  const main = installSh.slice(installSh.indexOf("\nwrite_ovcli\n"));
  const order = [...main.matchAll(/contains_harness ([\w-]+)/gu)].map((m) => m[1]);
  assert.deepEqual([...new Set(order)], [...INSTALL_ORDER]);
});

test("every documented env var is known to the catalog", () => {
  const block = installSh.slice(installSh.indexOf("\nEnvironment:\n"), installSh.indexOf("\nEOF\n", installSh.indexOf("\nEnvironment:\n")));
  const documented = [...block.matchAll(/^\s{2}([A-Z][A-Z0-9_]+)\s/gmu)].map((m) => m[1]);
  const known = new Set([...Object.keys(ENV_VARS), ...FLAGS.flatMap((f) => f.env || [])]);
  for (const name of documented) assert.ok(known.has(name), name);
});

test("catalog entries are complete and every module exists with the interface", () => {
  assert.equal(new Set(MENU_ORDER).size, HARNESSES.length);
  for (const spec of HARNESSES) {
    for (const key of ["id", "label", "module", "os", "uninstall", "detect", "cli", "paths"]) assert.ok(key in spec, `${spec.id}.${key}`);
    const module = hostModule(spec);
    assert.ok(module.ids.includes(spec.id), `${spec.module} serves ${spec.id}`);
    for (const fn of ["plan", "install", "uninstall", "validate", "nextSteps"]) assert.equal(typeof module[fn], "function", `${spec.module}.${fn}`);
  }
  for (const id of UNINSTALL_IDS) assert.ok(harness(id)?.uninstall === "installer" || id === "trae-cli", id);
  assert.equal(Object.keys(HOST_MODULES).length, new Set(HARNESSES.map((h) => h.module)).size);
});

test("win32 detection finds app installs and Codex App's bundled codex.exe", () => {
  const home = "C:\\Users\\Jane Doe";
  const local = `${home}\\AppData\\Local`;
  const platform = createPlatform({
    os: "win32",
    env: { USERPROFILE: home, PATH: `${home}\\AppData\\Roaming\\npm` },
    probe: memoryProbe({
      caseInsensitive: true,
      pathFlavour: win32,
      files: [`${local}\\OpenAI\\Codex\\bin\\26.3\\codex.exe`, `${home}\\AppData\\Roaming\\npm\\claude.cmd`],
      dirs: [`${local}\\Programs\\Trae CN`, `${home}\\.copilot`],
    }),
  });
  assert.deepEqual(detectHarness(platform, harness("codex"), { bins: ["codex"] }),
    { detected: true, via: `${local}\\OpenAI\\Codex\\bin\\26.3\\codex.exe` });
  assert.equal(detectHarness(platform, harness("claude"), { bins: ["claude"] }).detected, true);
  assert.equal(detectHarness(platform, harness("trae-cn")).detected, true);
  assert.equal(detectHarness(platform, harness("trae")).detected, false);
  assert.equal(detectHarness(platform, harness("copilot")).detected, true);
  assert.equal(resolveHarnessPaths(platform, harness("trae-cn")).mcp, `${home}\\AppData\\Roaming\\Trae CN\\User\\mcp.json`);
  assert.deepEqual(resolveHarnessPaths(platform, harness("qoder")).homes, { qodercli: `${home}\\.qoder`, qoderclicn: `${home}\\.qoder-cn` });
});

test("dsh on PATH that is Desktop's launcher does not count as the npm CLI", () => {
  const home = "C:\\Users\\J";
  const bin = `${home}\\AppData\\Local\\Programs\\DeepSeek Harness\\resources\\runtime\\cli\\bin`;
  const platform = createPlatform({
    os: "win32", env: { USERPROFILE: home, PATH: bin },
    probe: memoryProbe({ caseInsensitive: true, pathFlavour: win32, files: [`${bin}\\dsh.cmd`] }),
  });
  assert.equal(detectHarness(platform, harness("dsh")).detected, false);
  assert.equal(detectHarness(platform, harness("dsh-desktop")).detected, true);
});

test("linux paths equal install.sh's", () => {
  const platform = createPlatform({ os: "linux", env: { HOME: "/home/j" }, probe: memoryProbe() });
  assert.equal(resolveHarnessPaths(platform, harness("trae")).mcp, "/home/j/.trae/mcp.json");
  assert.equal(resolveHarnessPaths(platform, harness("codex")).config, "/home/j/.codex/config.toml");
  const darwin = createPlatform({ os: "darwin", env: { HOME: "/Users/j" }, probe: memoryProbe() });
  assert.equal(resolveHarnessPaths(darwin, harness("trae-cn")).mcp, "/Users/j/Library/Application Support/Trae CN/User/mcp.json");
  assert.equal(resolveHarnessPaths(platform, harness("cli")).settings, "/home/j/.openviking/ovcli.settings.conf");
});
