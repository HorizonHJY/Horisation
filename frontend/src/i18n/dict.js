import en from './en.js'
import zh from './zh.js'

const DICTS = { en, zh }
const _flat = {}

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
 * translate(lang, key, vars?) → string
 * Missing key: dev → ⟦key⟧ + console.error; prod → en fallback, then key name.
 * import.meta.env?.DEV is safe in both Vite (true) and plain Node (undefined).
 */
export function translate(lang, key, vars) {
  const flat = getFlat(lang)
  let str = flat[key]
  if (str === undefined) {
    const enFlat = getFlat('en')
    str = enFlat[key]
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
 * errText(d, t) — pick translated error from a response body.
 * Uses d.code if present, falls back to d.error (English server string).
 */
export function errText(d, t) {
  if (d?.code && typeof t === 'function') {
    const key = `errors.${d.code}`
    const flat = getFlat('en')
    if (flat[key] !== undefined) return t(key, d.params)
  }
  return d?.error || 'An error occurred.'
}
