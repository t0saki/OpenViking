import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";

import { appendUnique, collectArgv, parseArgs, splitCsv, splitHarnesses, usage } from "./args.mjs";
import { UNSET } from "./catalog.mjs";
import { InstallerExit } from "./errors.mjs";
import { createPlatform } from "./platform.mjs";

const here = dirname(fileURLToPath(import.meta.url));
const linux = (env = {}) => createPlatform({ os: "linux", env: { HOME: "/home/u", ...env } });
const win = (env = {}) => createPlatform({ os: "win32", env: { USERPROFILE: "C:\\Users\\u", ...env } });

test("every install.sh flag parses, with its value and defaults", () => {
  const { options } = parseArgs([
    "--harness", "Claude, codex", "--claude-bin", "seed", "--codex-bins", "traex", "--dsh-profile", "work",
    "--dist", "tos", "--lang", "zh", "--source", "dev", "--url", "http://h:1", "--api-key", "", "--account", "a",
    "--user", "u", "--statusline", "--uninstall", "-y",
  ], linux());
  assert.deepEqual(options, {
    harness: "Claude, codex", claudeBins: "seed", codexBins: "traex", dshProfile: "work", dist: "tos", lang: "zh",
    source: "dev", url: "http://h:1", apiKey: "", account: "a", user: "u", statusline: "yes", uninstall: true,
    yes: true, help: false, installNode: false,
  });
  const none = parseArgs([], linux()).options;
  assert.equal(none.apiKey, UNSET, "absent --api-key is unset, not empty");
  assert.equal(none.account, UNSET);
  assert.equal(parseArgs(["--no-statusline"], linux()).options.statusline, "no");
});

test("an unknown argument stops with exit 2 and asks for usage; --help stops parsing", () => {
  assert.throws(() => parseArgs(["--yes", "--bogus"], linux()), (error) => error instanceof InstallerExit
    && error.exitCode === 2 && error.usage && /Unknown argument: --bogus/u.test(error.userMessage));
  // install.sh handles --help as it reaches it, before later arguments.
  assert.equal(parseArgs(["--help", "--bogus"], linux()).options.help, true);
  assert.throws(() => parseArgs(["--bogus", "--help"], linux()), InstallerExit);
  // A value flag with nothing after it stops, as install.sh's `shift 2` does.
  assert.throws(() => parseArgs(["--api-key"], linux()), (error) => error.exitCode === 1);
});

test("env equivalents: install.sh's on every OS, the launcher's on win32 only; flags win", () => {
  const env = {
    OPENVIKING_CLAUDE_BIN: "c1", OPENVIKING_CODEX_BINS: "x1", OPENVIKING_DSH_PROFILE: "p",
    OPENVIKING_HARNESS: "cursor", OPENVIKING_URL: "http://env", OPENVIKING_API_KEY: "envkey", OPENVIKING_YES: "1",
    OPENVIKING_LANG: "zh",
  };
  const posix = parseArgs([], linux(env)).options;
  assert.equal(posix.claudeBins, "c1");
  assert.equal(posix.codexBins, "x1");
  assert.equal(posix.dshProfile, "p");
  // install.sh reads OPENVIKING_URL/API_KEY as a key the agents use, never as flags.
  assert.equal(posix.harness, "");
  assert.equal(posix.url, "");
  assert.equal(posix.apiKey, UNSET);
  assert.equal(posix.yes, false);
  assert.equal(posix.lang, "", "OPENVIKING_LANG is a language default, not --lang");

  const windows = parseArgs([], win(env)).options;
  assert.equal(windows.harness, "cursor");
  assert.equal(windows.url, "http://env");
  assert.equal(windows.apiKey, "envkey");
  assert.equal(windows.yes, true);
  assert.equal(parseArgs([], win({ OPENVIKING_YES: "0" })).options.yes, false);
  assert.equal(parseArgs(["--url", "http://flag"], win(env)).options.url, "http://flag");
  assert.equal(parseArgs(["--api-key", ""], win(env)).options.apiKey, "", "an explicit empty key wins over the env key");
  // Windows env names are case-insensitive.
  assert.equal(parseArgs([], win({ openviking_harness: "trae" })).options.harness, "trae");
});

test("the launcher's JSON argv keeps empty strings and quotes", () => {
  const argv = collectArgv(["--dist", "tos"], JSON.stringify(["--api-key", "", "--harness", "claude,codex", "--user", "a \"b\""]));
  assert.deepEqual(argv, ["--dist", "tos", "--api-key", "", "--harness", "claude,codex", "--user", "a \"b\""]);
  assert.equal(parseArgs(argv, win()).options.apiKey, "");
  assert.equal(parseArgs(argv, win()).options.user, "a \"b\"");
  assert.deepEqual(collectArgv(["--yes"], undefined), ["--yes"]);
  assert.throws(() => collectArgv([], "{\"a\":1}"), (error) => error.exitCode === 2);
  assert.throws(() => collectArgv([], "not json"), (error) => error.exitCode === 2);
});

test("list helpers trim, lower-case harnesses and keep first occurrences", () => {
  assert.deepEqual(splitHarnesses(" Claude ,,CODEX, trae-cn "), ["claude", "codex", "trae-cn"]);
  assert.deepEqual(splitCsv(" Seed ,, x "), ["Seed", "x"]);
  assert.deepEqual(appendUnique(["a", "b"], ["b", "c", "a"]), ["a", "b", "c"]);
});

test("usage lists every option and env var install.sh documents", () => {
  const sh = readFileSync(join(here, "..", "install.sh"), "utf8");
  const shUsage = sh.slice(sh.indexOf("usage() {"), sh.indexOf("INSTALLER_ARGS="));
  const ours = usage();
  for (const line of shUsage.split("\n").filter((l) => /^ {2}(--|[A-Z_]{4,})/u.test(l))) {
    const name = line.trim().split(/[ ,]/u)[0];
    assert.ok(ours.includes(name), `usage misses ${name}`);
  }
  assert.match(usage({ isWindows: true }), /^Usage: install\.ps1/u);
  assert.match(usage({ isWindows: true }), /--install-node/u);
  assert.doesNotMatch(ours, /Installer version: /u);
  assert.match(usage({ isWindows: true }), /\nInstaller version: [^\n]+\n$/u);
});
