import { Any } from "../api";

/** All languages in which an artifact kind exists. */
export function langsOf(map: Any): string[] { return Object.keys(map || {}); }

/** Latest artifact among summary variants starting with `prefix` (variants carry a hash suffix once parameterised). */
export function pickSummary(arts: Any, prefix: string, lang: string): Any | null {
  const best: Any[] = [];
  Object.entries(arts.summary || {}).forEach(([variant, byLang]: [string, Any]) => {
    if (variant === prefix || variant.startsWith(prefix + "~")) { const a = byLang[lang]; if (a) best.push({ ...a, variant }); }
  });
  best.sort((a, b) => (b.updated_at || 0) - (a.updated_at || 0));
  return best[0] || null;
}

export function allSummaryLangs(arts: Any): string[] {
  const s = new Set<string>();
  Object.values(arts.summary || {}).forEach((byLang: Any) => Object.keys(byLang).forEach((l) => s.add(l)));
  return Array.from(s);
}

export const RTL = new Set(["ar", "he", "fa", "ur"]);
export const isRtl = (lang?: string) => !!lang && RTL.has(lang);
export const langName = (languages: Any[], code: string) => languages.find((l) => l.code === code)?.name || code;
