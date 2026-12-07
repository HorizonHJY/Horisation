import en from './en.js'
import zh from './zh.js'

const DICTS = { en, zh }
const _flat = {}
const PLURAL_LOCALE = { en: 'en-US', zh: 'zh-CN' }
const _rules = {}

/** Flatten nested dict to 'a.b.c' → value. */
export function flatten(obj, prefix = '') {
  const out = {}
  for (const [k, v] of Object.entries(obj)) {
    const key = prefix ? `${prefix}.${k}` : k
    if (v !== null && typeof v === 'object' && !Array.isArray(v)) {
      Object.assign(out, flatten(v, key))
    } else {
      out[key] = v
    }
  }
  return out
}

function getFlat(lang) {
  if (!_flat[lang]) _flat[lang] = flatten(DICTS[lang] || DICTS.en)
  return _flat[lang]
}

/** Replace {name} placeholders with vars[name]. */
function interpolate(str, vars) {
  if (!vars || !str.includes('{')) return str
  return str.replace(/\{(\w+)\}/g, (_, k) => (vars[k] != null ? String(vars[k]) : `{${k}}`))
}

/**
 * Plural form for `key` in `lang`, or undefined when the dictionary has no
 * `key_one` / `key_other` entry. Chinese has no plural forms: zh.js keeps the
 * base key and this returns undefined so the normal lookup runs.
 */
function pluralKey(lang, key, flat, count) {
  if (!Object.prototype.hasOwnProperty.call(flat, `${key}_other`)) return undefined
  const n = Number(count)
  if (!Number.isFinite(n)) return `${key}_other`
  try {
    if (!_rules[lang]) _rules[lang] = new Intl.PluralRules(PLURAL_LOCALE[lang] || lang)
    const form = _rules[lang].select(n)
    const k = `${key}_${form}`
    return Object.prototype.hasOwnProperty.call(flat, k) ? k : `${key}_other`
  } catch {
    return `${key}_other`
  }
}

/**
 * translate(lang, key, vars?) → string
 * Plural: when vars.count is set and the dictionary has key_one/key_other,
 * Intl.PluralRules picks the form; a dictionary with only the base key
 * (Chinese) uses it directly.
 * Missing key: dev → ⟦key⟧ + console.error; prod → en fallback, then key name.
 * import.meta.env?.DEV is safe in both Vite (true) and plain Node (undefined).
 */
export function translate(lang, key, vars) {
  const flat = getFlat(lang)
  const hasCount = vars != null && vars.count !== undefined
  let str = hasCount ? flat[pluralKey(lang, key, flat, vars.count) ?? key] : flat[key]
  if (str === undefined) {
    const enFlat = getFlat('en')
    str = hasCount ? enFlat[pluralKey('en', key, enFlat, vars.count) ?? key] : enFlat[key]
    if (str === undefined) {
      // eslint-disable-next-line no-undef
      if (import.meta.env?.DEV) {
        console.error(`[i18n] Missing key "${key}" (lang: ${lang})`)
        return `⟦${key}⟧`
      }
      return key
    }
    // eslint-disable-next-line no-undef
    if (import.meta.env?.DEV && lang !== 'en') {
      console.error(`[i18n] Missing key "${key}" in "${lang}", fell back to en`)
    }
  }
  return interpolate(str, vars)
}

/**
 * pick(obj, lang, field?) — one language from a server row that carries
 * `field` (English) and `field_zh`. Falls back to the English value, then ''.
 * User-generated content never goes through here; only server enums.
 */
export function pick(obj, lang, field = 'label') {
  if (!obj) return ''
  const base = obj[field]
  if (lang === 'zh') {
    const zh = obj[`${field}_zh`]
    if (zh) return zh
  }
  return base == null ? '' : String(base)
}

/**
 * errText(d, t, fallbackKey?) — the sentence to show for a failed response.
 * Order: a translated errors.<code> when the server sent a known code, then
 * the server's own English `error` text, then `fallbackKey` (a dictionary
 * key, errors.GENERIC by default) so a body with neither still reads well.
 */
export function errText(d, t, fallbackKey = 'errors.GENERIC') {
  if (typeof t !== 'function') return d?.error || 'An error occurred.'
  if (d?.code) {
    const key = `errors.${d.code}`
    if (getFlat('en')[key] !== undefined) return t(key, d.params)
  }
  return d?.error || t(fallbackKey)
}
