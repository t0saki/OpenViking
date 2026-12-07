import assert from "node:assert/strict";
import { win32 } from "node:path";
import test from "node:test";

import { HARNESSES, MENU_ORDER, UNINSTALL_IDS, harness } from "./catalog.mjs";
import { detectHarness, resolveHarnessPaths } from "./detect.mjs";
import { HOST_MODULES, hostModule } from "./hosts/index.mjs";
import { createPlatform } from "./platform.mjs";
import { memoryProbe } from "../testing/memory-probe.mjs";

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
