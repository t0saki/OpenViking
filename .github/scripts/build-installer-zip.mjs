#!/usr/bin/env node
/**
 * Build memory-plugin-shared/installer.zip, the installer engine the Windows
 * launcher (install.ps1) downloads and runs with Node.js.
 *
 *   node build-installer-zip.mjs <out.zip> <version>
 *
 * The zip holds openviking-installer/ with the engine's files as listed by
 * installer/layout.mjs (ENGINE_FILES, without tests and fixtures), the marker
 * file the launcher checks, and installer/version.mjs stamped with <version>,
 * the same value build-plugin-downloads.sh stamps into install.sh.
 *
 * Written here with Node's zlib rather than the zip tool: the Windows test
 * suite builds this zip on a runner that has no zip, and the bytes must be the
 * same on every build of the same files (fixed entry order and time), as the
 * other published zips are (reproducible-zip.sh).
 */

import fs from "node:fs";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import zlib from "node:zlib";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..", "..");
const EXAMPLES = path.join(ROOT, "examples");

const VERSION_FILE = "memory-plugin-shared/installer/version.mjs";
const VERSION_LINE = 'export const INSTALLER_VERSION = "dev";';
// The version lands inside a JS string literal (stamp-installer-version.sh uses the same set).
const VERSION_PATTERN = /^[0-9A-Za-z._+-]+$/u;
// 2000-01-01 00:00:00 in MS-DOS form, the time every entry carries (ZIP_STAMP in build-plugin-downloads.sh).
const DOS_DATE = ((2000 - 1980) << 9) | (1 << 5) | 1;
const DOS_TIME = 0;

/** installer/version.mjs with the published version in place of "dev"; exactly one such line, else refuse. */
export function stampVersion(text, version) {
  if (!VERSION_PATTERN.test(String(version))) {
    throw new Error(`Refusing to stamp installer version '${version}'`);
  }
  const lines = text.split("\n");
  const hits = lines.filter((line) => line === VERSION_LINE).length;
  if (hits !== 1) {
    throw new Error(`${VERSION_FILE}: expected one ${VERSION_LINE} line, found ${hits}`);
  }
  return lines.map((line) => (line === VERSION_LINE ? `export const INSTALLER_VERSION = "${version}";` : line)).join("\n");
}

/**
 * Every entry of installer.zip, in order: `{name, data}` for files and
 * `{name}` for directories (names end in `/`), all under openviking-installer/.
 */
export async function installerEntries(version, { examples = EXAMPLES } = {}) {
  const layout = await import(pathToFileURL(path.join(examples, "memory-plugin-shared", "installer", "layout.mjs")).href);
  const top = layout.ZIP_TOP_DIR;
  const files = new Map();
  for (const relative of layout.listEngineFiles(examples)) {
    let data = fs.readFileSync(path.join(examples, ...relative.split("/")));
    if (relative === VERSION_FILE) data = Buffer.from(stampVersion(data.toString("utf8"), version), "utf8");
    files.set(`${top}/${relative}`, data);
  }
  if (!files.has(`${top}/${VERSION_FILE}`)) throw new Error(`${VERSION_FILE} is not among the engine files`);
  files.set(`${top}/${layout.ENGINE_MARKER}`, Buffer.from(layout.markerContent(version), "utf8"));

  const dirs = new Set();
  for (const name of files.keys()) {
    const parts = name.split("/");
    for (let i = 1; i < parts.length; i += 1) dirs.add(`${parts.slice(0, i).join("/")}/`);
  }
  const entries = [...dirs].map((name) => ({ name }));
  for (const [name, data] of files) entries.push({ name, data });
  // A directory sorts before what it holds: its name is a prefix of theirs.
  return entries.sort((a, b) => (a.name < b.name ? -1 : a.name > b.name ? 1 : 0));
}

const CRC_TABLE = (() => {
  const table = new Uint32Array(256);
  for (let n = 0; n < 256; n += 1) {
    let c = n;
    for (let k = 0; k < 8; k += 1) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    table[n] = c >>> 0;
  }
  return table;
})();

export function crc32(data) {
  let crc = 0xffffffff;
  for (const byte of data) crc = CRC_TABLE[(crc ^ byte) & 0xff] ^ (crc >>> 8);
  return (crc ^ 0xffffffff) >>> 0;
}

/**
 * A zip archive of `entries` ({name, data?}), deflated, with fixed times and
 * Unix modes (0644 files, 0755 directories) so tar and unzip restore plain files.
 */
export function zipBytes(entries) {
  const locals = [];
  const centrals = [];
  let offset = 0;
  for (const entry of entries) {
    const name = Buffer.from(entry.name, "utf8");
    const isDir = entry.name.endsWith("/");
    const raw = isDir ? Buffer.alloc(0) : Buffer.from(entry.data);
    const packed = isDir ? raw : zlib.deflateRawSync(raw, { level: 9 });
    const method = isDir ? 0 : 8;
    const crc = isDir ? 0 : crc32(raw);
    // Bit 11: the name is UTF-8.
    const flags = 0x0800;

    const local = Buffer.alloc(30);
    local.writeUInt32LE(0x04034b50, 0);
    local.writeUInt16LE(20, 4);
    local.writeUInt16LE(flags, 6);
    local.writeUInt16LE(method, 8);
    local.writeUInt16LE(DOS_TIME, 10);
    local.writeUInt16LE(DOS_DATE, 12);
    local.writeUInt32LE(crc, 14);
    local.writeUInt32LE(packed.length, 18);
    local.writeUInt32LE(raw.length, 22);
    local.writeUInt16LE(name.length, 26);
    local.writeUInt16LE(0, 28);
    locals.push(local, name, packed);

    const central = Buffer.alloc(46);
    central.writeUInt32LE(0x02014b50, 0);
    // Made by Unix (3), so the high half of the external attributes is a mode.
    central.writeUInt16LE((3 << 8) | 20, 4);
    central.writeUInt16LE(20, 6);
    central.writeUInt16LE(flags, 8);
    central.writeUInt16LE(method, 10);
    central.writeUInt16LE(DOS_TIME, 12);
    central.writeUInt16LE(DOS_DATE, 14);
    central.writeUInt32LE(crc, 16);
    central.writeUInt32LE(packed.length, 20);
    central.writeUInt32LE(raw.length, 24);
    central.writeUInt16LE(name.length, 28);
    central.writeUInt16LE(0, 30);
    central.writeUInt16LE(0, 32);
    central.writeUInt16LE(0, 34);
    central.writeUInt16LE(0, 36);
    const mode = isDir ? 0o40755 : 0o100644;
    central.writeUInt32LE(((mode << 16) | (isDir ? 0x10 : 0)) >>> 0, 38);
    central.writeUInt32LE(offset, 42);
    centrals.push(central, name);

    offset += local.length + name.length + packed.length;
  }
  const centralSize = centrals.reduce((sum, part) => sum + part.length, 0);
  const end = Buffer.alloc(22);
  end.writeUInt32LE(0x06054b50, 0);
  end.writeUInt16LE(entries.length, 8);
  end.writeUInt16LE(entries.length, 10);
  end.writeUInt32LE(centralSize, 12);
  end.writeUInt32LE(offset, 16);
  return Buffer.concat([...locals, ...centrals, end]);
}

/** Build installer.zip at `out`; returns the entry names. */
export async function buildInstallerZip(out, version, options = {}) {
  const entries = await installerEntries(version, options);
  fs.mkdirSync(path.dirname(path.resolve(out)), { recursive: true });
  fs.writeFileSync(out, zipBytes(entries));
  return entries.map((entry) => entry.name);
}

function isDirectRun() {
  try {
    return Boolean(process.argv[1]) && fs.realpathSync(process.argv[1]) === fs.realpathSync(fileURLToPath(import.meta.url));
  } catch {
    return false;
  }
}

if (isDirectRun()) {
  const [out, version] = process.argv.slice(2);
  if (!out || !version) {
    process.stderr.write("usage: build-installer-zip.mjs <out.zip> <version>\n");
    process.exit(2);
  }
  buildInstallerZip(out, version).then((names) => {
    process.stdout.write(`Built ${out} (${names.length} entries, installer ${version})\n`);
  }, (error) => {
    process.stderr.write(`${error.message}\n`);
    process.exit(1);
  });
}
