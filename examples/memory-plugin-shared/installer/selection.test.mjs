import assert from "node:assert/strict";
import path from "node:path";
import test from "node:test";

import { defaultOptions } from "./args.mjs";
import { createContext } from "./context.mjs";
import { createPlatform } from "./platform.mjs";
import { memoryProbe } from "../testing/memory-probe.mjs";
import {
  addDetectedTraecodeAlias, buildSelections, detectedList, finishPicked, initialState, menuRows, preselection,
  refreshAvailable, resolveTraecodeBin, selectDshProfile, selectHarnesses, validateSelectedBins, validateSelectedHarnesses,
} from "./selection.mjs";
import { resolveHarnessPaths } from "./detect.mjs";
import { knownLocationsFor } from "./install.mjs";

const quiet = { stdout: { write() {} }, stderr: { write() {} }, color: false };

function linuxCtx({ files = [], dirs = [], env = {} } = {}) {
  const platform = createPlatform({
    os: "linux",
    env: { HOME: "/home/u", PATH: "/usr/bin", ...env },
    probe: memoryProbe({ files, dirs }),
  });
  return createContext({ platform, io: quiet });
}

function winCtx({ files = [], dirs = [], env = {} } = {}) {
  const platform = createPlatform({
    os: "win32",
    env: { USERPROFILE: "C:\\Users\\U", LOCALAPPDATA: "C:\\Users\\U\\AppData\\Local", APPDATA: "C:\\Users\\U\\AppData\\Roaming", PATH: "C:\\bin", ...env },
    probe: memoryProbe({ files, dirs, caseInsensitive: true, pathFlavour: path.win32 }),
  });
  return createContext({ platform, io: quiet, knownLocations: knownLocationsFor(platform) });
}

async function settle(ctx, overrides = {}) {
  const options = { ...defaultOptions(), yes: true, ...overrides };
  const state = initialState(ctx, options);
  refreshAvailable(ctx, state);
  addDetectedTraecodeAlias(ctx, state, options);
  refreshAvailable(ctx, state);
  await selectHarnesses(ctx, state, options);
  selectDshProfile(ctx, state, options);
  return state;
}

test("nothing detected: claude,codex plus cli; an uninstall leaves cli out", async () => {
  assert.deepEqual((await settle(linuxCtx())).selected, ["claude", "codex", "cli"]);
  assert.deepEqual((await settle(linuxCtx(), { uninstall: true })).selected, ["claude", "codex"]);
});

test("detection follows install.sh's rules and order", async () => {
  const ctx = linuxCtx({
    files: ["/usr/bin/codex", "/usr/bin/opencode", "/usr/bin/qoderclicn", "/usr/bin/kimi"],
    dirs: ["/home/u/.trae-cn", "/home/u/.copilot", "/home/u/.qoder", "/home/u/.gemini/config"],
  });
  const state = await settle(ctx);
  assert.deepEqual(detectedList(state), ["codex", "trae-cn", "opencode", "kimicode", "qoder", "antigravity", "copilot"]);
  assert.deepEqual(state.selected, [...detectedList(state), "cli"]);
});

test("TraeCode CLI: detected joins the Codex-format commands; --harness trae-cli rewrites to codex", async () => {
  const files = ["/usr/bin/traecli", "/usr/bin/codex"];
  const detected = await settle(linuxCtx({ files }));
  assert.deepEqual(detected.codexBins, ["codex", "traecli"]);
  assert.deepEqual(detected.selected, ["codex", "cli"]);

  const named = await settle(linuxCtx({ files }), { harness: "trae-cli" });
  assert.deepEqual(named.selected, ["codex"]);
  assert.deepEqual(named.codexBins, ["traecli"], "only the TraeCode command when codex was not named");
  assert.deepEqual(named.publicSelected, ["trae-cli"]);
  assert.equal(named.traecodeCliBin, "traecli");

  const both = await settle(linuxCtx({ files }), { harness: "codex,trae-cli" });
  assert.deepEqual(both.codexBins, ["codex", "traecli"]);
  assert.deepEqual(both.selected, ["codex"]);

  const missing = await settle(linuxCtx(), { harness: "trae-cli" });
  assert.deepEqual(missing.codexBins, ["trae-cli"], "default name when none is on PATH");
  assert.equal(resolveTraecodeBin(linuxCtx({ files: ["/usr/bin/traex"] })), "traex");

  const uninstall = await settle(linuxCtx({ files }), { harness: "trae-cli,cursor", uninstall: true });
  // An uninstall keeps the name: it removes the legacy TraeCode hooks (install.sh:673).
  assert.deepEqual(uninstall.selected, ["trae-cli", "cursor"]);
  assert.deepEqual(uninstall.codexBins, ["codex"], "with --harness, a detected TraeCode CLI is not added");
});

test("selections: one per Claude-/Codex-format command, in install order; trae-cli kept for an uninstall", async () => {
  const ctx = linuxCtx({ files: ["/usr/bin/codex", "/usr/bin/traex"] });
  const state = await settle(ctx, { harness: "cli,cursor,codex,claude", claudeBins: "claude,seed", codexBins: "codex,traex" });
  const sels = buildSelections(ctx, state, (spec) => resolveHarnessPaths(ctx.platform, spec));
  assert.deepEqual(sels.map((s) => [s.id, s.publicId, s.bin, s.label]), [
    ["claude", "claude", "claude", "Claude Code"],
    ["claude", "claude", "seed", "seed (Claude-format)"],
    ["codex", "codex", "codex", "Codex"],
    ["codex", "trae-cli", "traex", "TraeCode CLI 2.0"],
    ["cursor", "cursor", null, "Cursor"],
    ["cli", "cli", null, "CLI (ov)"],
  ]);
  assert.equal(sels[4].paths.hooks, "/home/u/.cursor/hooks.json");

  const un = await settle(ctx, { harness: "trae-cli", uninstall: true });
  assert.deepEqual(buildSelections(ctx, un, () => ({})).map((s) => [s.id, s.publicId]), [["codex", "trae-cli"]]);
});

test("dsh: --dsh-profile desktop routes to Desktop; a dsh session's profile is the default", async () => {
  const mac = createContext({ platform: createPlatform({ os: "darwin", env: { HOME: "/Users/u" }, probe: memoryProbe() }), io: quiet });
  const routed = await settle(mac, { harness: "dsh,cli", dshProfile: "desktop" });
  assert.deepEqual(routed.selected, ["dsh-desktop", "cli"]);
  const session = await settle(linuxCtx({ env: { DSH_SHELL: "1", DSH_PROFILE: "work" } }), { harness: "dsh" });
  assert.equal(session.dshProfile, "work");
  assert.equal((await settle(linuxCtx(), { harness: "dsh" })).dshProfile, "web");
  assert.equal((await settle(linuxCtx(), { harness: "dsh", dshProfile: "p2" })).dshProfile, "p2");
});

test("validation: unknown names and Desktop on Linux exit 2; trae-cli only in an uninstall", async () => {
  const ctx = linuxCtx();
  const exit2 = (fn) => assert.throws(fn, (error) => error.exitCode === 2);
  exit2(() => validateSelectedHarnesses(ctx, { selected: ["emacs"], dshDesktopOffered: false }, { uninstall: false }));
  exit2(() => validateSelectedHarnesses(ctx, { selected: ["dsh-desktop"], dshDesktopOffered: false }, { uninstall: false }));
  exit2(() => validateSelectedHarnesses(ctx, { selected: ["trae-cli"], dshDesktopOffered: false }, { uninstall: false }));
  validateSelectedHarnesses(ctx, { selected: ["trae-cli"], dshDesktopOffered: false }, { uninstall: true });
  validateSelectedHarnesses(ctx, { selected: ["dsh-desktop"], dshDesktopOffered: true }, { uninstall: false });

  const state = await settle(ctx, { harness: "claude,pi" });
  exit2(() => validateSelectedBins(ctx, state));
  validateSelectedBins(ctx, { ...state, selected: ["claude", "cursor"] });
});

test("the picker: rows in install.sh's order, preselection, and what it selects", async () => {
  const ctx = linuxCtx({ files: ["/usr/bin/codex"], dirs: ["/home/u/.cursor"] });
  const state = await settle(ctx, {});
  const rows = menuRows(state).map((row) => `${row.kind}:${row.bin}`);
  assert.deepEqual(rows, [
    "claude:claude", "codex:codex", "opencode:opencode", "pi:pi", "dsh:dsh", "cursor:cursor", "trae:trae",
    "trae-cn:trae-cn", "zcode:zcode", "kimicode:kimicode", "codebuddy:codebuddy", "qoder:qoder",
    "antigravity:antigravity", "copilot:copilot", "cli:cli", "add:",
  ]);
  const picked = preselection(ctx, state, { uninstall: false });
  assert.deepEqual(picked.claude, []);
  assert.deepEqual(picked.codex, ["codex"]);
  assert.deepEqual([...picked.ids].sort(), ["cli", "cursor"]);
  finishPicked(state, picked);
  assert.deepEqual(state.selected, ["codex", "cursor", "cli"]);

  const empty = await settle(linuxCtx(), {});
  const none = preselection(linuxCtx(), empty, { uninstall: true });
  assert.deepEqual([none.claude, none.codex, [...none.ids]], [["claude"], ["codex"], []], "nothing detected preselects claude and codex");
});

test("Windows: detection through known install locations and PATHEXT; Desktop offered", async () => {
  const ctx = winCtx({
    files: ["C:\\bin\\opencode.cmd", "C:\\Users\\U\\AppData\\Local\\OpenAI\\Codex\\bin\\1.2.3\\codex.exe", "C:\\bin\\pi.ps1"],
    dirs: ["C:\\Users\\U\\AppData\\Local\\Programs\\cursor", "C:\\Users\\U\\AppData\\Roaming\\Trae"],
  });
  const state = await settle(ctx);
  assert.equal(state.dshDesktopOffered, true);
  assert.deepEqual(detectedList(state), ["codex", "cursor", "trae", "opencode"], "a .ps1 shim alone is not pi");
  assert.equal(menuRows(state).some((row) => row.kind === "dsh-desktop"), true);
});
