import assert from "node:assert/strict";
import { PassThrough } from "node:stream";
import test from "node:test";

import { InstallerExit } from "./errors.mjs";
import { LineReader, createUi, splitKeys } from "./tui.mjs";

function sink() {
  const chunks = [];
  return { write: (s) => { chunks.push(s); return true; }, text: () => chunks.join("") };
}

/** A stand-in raw terminal: keys are written to it; raw mode is recorded. */
function fakeTty() {
  const input = new PassThrough();
  input.isTTY = true;
  input.rawModes = [];
  input.setRawMode = (on) => { input.rawModes.push(on); return input; };
  return input;
}

test("splitKeys separates escape sequences, Enter variants and characters", () => {
  assert.deepEqual(splitKeys("\u001b[Aj\r\n2\n \u001bOB张"), ["\u001b[A", "j", "\r", "2", "\r", " ", "\u001bOB", "张"]);
});

test("not interactive: every menu answers its default and nothing is read", async () => {
  const out = sink();
  const ui = createUi({ output: out, interactive: false });
  assert.equal(await ui.menu("Q", 1, ["a", "b"]), 1);
  assert.equal(await ui.ask("Name: "), "");
  assert.equal(out.text(), "");
});

test("line mode: numbered menus read one line per answer, bad answers keep the default", async () => {
  const input = new PassThrough();
  const out = sink();
  const ui = createUi({ input, output: out, interactive: true, raw: false, lang: "zh" });
  input.end("2\n\n9\nx\nanswer\nsecret\n");
  assert.equal(await ui.menu("选择", 0, ["一", "二"]), 1);
  assert.equal(await ui.menu("选择", 1, ["一", "二"]), 1, "Enter keeps the default");
  assert.equal(await ui.menu("选择", 0, ["一", "二"]), 0, "out of range keeps the default");
  assert.equal(await ui.menu("选择", 1, ["一", "二"]), 1, "not a number keeps the default");
  assert.equal(await ui.ask("名字: "), "answer");
  assert.equal(await ui.ask("密钥: ", { hidden: true }), "secret");
  assert.equal(await ui.ask("更多: "), null, "end of input");
  const text = out.text();
  assert.match(text, /选择\n {2}1\) 一\n {2}2\) 二\n\?\? {2}\[1-2, 默认 1\]: /u);
  assert.ok(!text.includes("secret"));
});

test("LineReader keeps CRLF input and a last line without newline", async () => {
  const input = new PassThrough();
  const reader = new LineReader(input);
  input.end("a\r\nb");
  assert.equal(await reader.readLine(), "a");
  assert.equal(await reader.readLine(), "b");
  assert.equal(await reader.readLine(), null);
});

test("raw mode: arrows and j/k move, digits only jump, Enter confirms, q quits", async () => {
  const input = fakeTty();
  const out = sink();
  const ui = createUi({ input, output: out, interactive: true, raw: true });
  const pick = ui.menu("Pick", 0, ["a", "b", "c"], { quit: 2 });
  input.write("\u001b[B");
  input.write("j");
  input.write("1");
  input.write("\r");
  assert.equal(await pick, 0, "the digit jumped back to the first row; it did not confirm");
  const quit = ui.menu("Pick", 0, ["a", "b", "c"], { quit: 2 });
  input.write("q");
  assert.equal(await quit, 2);
  const wrap = ui.menu("Pick", 0, ["a", "b", "c"]);
  input.write("k\r");
  assert.equal(await wrap, 2, "up from the first row wraps");
  assert.match(out.text(), /\(↑\/↓ to choose, Enter to confirm\)/u);
  assert.ok(out.text().endsWith("\u001b[?25h") || out.text().includes("\u001b[?25h"), "the cursor is shown again");
  assert.equal(input.rawModes.at(-1), false, "raw mode is switched off after the menu");
});

test("raw mode: hidden input echoes nothing and handles backspace; Ctrl+C exits 130", async () => {
  const input = fakeTty();
  const out = sink();
  const ui = createUi({ input, output: out, interactive: true, raw: true });
  const key = ui.ask("API key: ", { hidden: true });
  input.write("ab\u007fc\r");
  assert.equal(await key, "ac");
  assert.ok(!out.text().includes("ab") && !out.text().includes("ac"));
  const echoed = ui.ask("URL: ");
  input.write("http\r");
  assert.equal(await echoed, "http");
  assert.match(out.text(), /URL: http\n/u);
  const cancelled = ui.menu("Pick", 0, ["a"]);
  input.write("\u0003");
  await assert.rejects(cancelled, (error) => error instanceof InstallerExit && error.exitCode === 130);
});

test("raw checklist: space toggles, a checks all, Enter needs a selection", async () => {
  const input = fakeTty();
  const out = sink();
  const ui = createUi({ input, output: out, interactive: true, raw: true });
  const checked = new Set();
  const rows = () => [
    { label: "one", checked: checked.has(0) },
    { label: "two", checked: checked.has(1), note: "(detected)", noteColor: "green" },
    { kind: "add", label: "Other..." },
  ];
  const done = ui.checklist({
    title: "Select", hint: "(keys)", footer: "a: all",
    rows,
    toggle: (i) => (checked.has(i) ? checked.delete(i) : checked.add(i)),
    all: () => { checked.add(0); checked.add(1); },
    add: async () => null,
    hasSelection: () => checked.size > 0,
  });
  input.write("\r");
  input.write("\u001b[B ");
  input.write(" ");
  input.write("a");
  input.write("\r");
  await done;
  assert.deepEqual([...checked].sort(), [0, 1]);
  assert.match(out.text(), /\[ \] one/u);
  assert.match(out.text(), /\[x\] two {2}\(detected\)/u);
});
