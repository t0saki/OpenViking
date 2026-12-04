/**
 * The UI language. Every message is an inline `t(en, zh)` pair, as in
 * install.sh (install.sh:219); this module only decides which side wins.
 */

/** `zh` for a Chinese locale string, else `en` (install.sh:432-435). */
export function langFromLocale(locale) {
  const text = String(locale || "");
  return /^zh|zh_CN|zh_TW|zh_HK/u.test(text) ? "zh" : "en";
}

/**
 * The language preselected before any question (install.sh:421-436):
 * OPENVIKING_LANG, then LC_ALL, then LANG. When those say nothing useful,
 * macOS keeps the language in the user defaults, and Windows in the user's
 * UI locale, which Node's ICU reports through Intl (LANG is rarely set on
 * Windows, installer-spec §12).
 *
 * @param {object} platform
 * @param {{appleLocale?: () => string, intlLocale?: () => string}} [sources]
 */
export function detectLangDefault(platform, {
  appleLocale = () => readAppleLocale(platform),
  intlLocale = () => Intl.DateTimeFormat().resolvedOptions().locale,
} = {}) {
  const nonEmpty = (name) => {
    const value = platform.getEnv(name);
    return value === undefined || value === "" ? "" : value;
  };
  let locale = nonEmpty("OPENVIKING_LANG") || nonEmpty("LC_ALL") || nonEmpty("LANG");
  if (locale === "" || locale === "C" || locale.startsWith("C.") || locale === "POSIX") {
    if (platform.os === "darwin") locale = safe(appleLocale);
    else if (platform.isWindows) locale = safe(intlLocale).replace(/-/gu, "_");
  }
  return langFromLocale(locale);
}

function safe(read) {
  try { return String(read() || ""); } catch { return ""; }
}

function readAppleLocale(platform) {
  const result = platform.spawnSync?.("defaults", ["read", "-g", "AppleLocale"], { encoding: "utf8" });
  return result && result.status === 0 ? String(result.stdout || "").trim() : "";
}

/** A `t(en, zh)` for one language. */
export function translator(lang) {
  return (en, zh) => (lang === "zh" ? zh : en);
}
