const LSKEY   = 'archbay.lang'
const CNAME   = 'archbay_lang'
const VALID   = new Set(['en', 'zh'])

const listeners = new Set()

/** Synchronous read — safe to call before React mounts. */
export function getLang() {
  try {
    const v = localStorage.getItem(LSKEY)
    if (VALID.has(v)) return v
  } catch { /* private mode */ }
  try {
    if (typeof navigator !== 'undefined' && navigator.language?.startsWith('zh')) return 'zh'
  } catch { /* SSR guard */ }
  return 'en'
}

/** Write localStorage + cookie + document attributes. */
export function setLangExternal(lang) {
  if (!VALID.has(lang)) return
  try { localStorage.setItem(LSKEY, lang) } catch { /* private mode */ }
  try {
    document.cookie = `${CNAME}=${lang}; Path=/; Max-Age=31536000; SameSite=Lax; Secure`
  } catch { /* non-browser */ }
  setDocLang(lang)
}

/** Update only document attributes — no localStorage or cookie. */
export function setDocLang(lang) {
  if (!VALID.has(lang)) return
  try {
    document.documentElement.lang = lang
    document.documentElement.dataset.lang = lang
  } catch { /* non-browser */ }
}

/** Notify non-React subscribers (api.js, sw.js, etc.). */
export function notifyLang(lang) {
  listeners.forEach(fn => fn(lang))
}

/** Subscribe to lang changes outside React. Returns unsubscribe fn. */
export function subscribe(fn) {
  listeners.add(fn)
  return () => listeners.delete(fn)
}
