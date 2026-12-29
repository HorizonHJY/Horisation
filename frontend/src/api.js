import { translate } from './i18n/dict.js'
import { MAINTENANCE_PATH, isMaintenanceResponse, maintenanceHref } from './lib/maintenance.js'

const BASE = ''  // same origin; Vite dev proxy handles /api → Flask

// This module is not a component, so it reads the language LangProvider
// writes to <html lang> and translates the few client-made error texts.
const docLang = () => (typeof document !== 'undefined' && document.documentElement.lang === 'zh') ? 'zh' : 'en'
const msg = key => translate(docLang(), key)

// Normalize the response body. Never throws on HTTP/network problems so every
// caller can rely on the `data.ok` contract. Only malformed-catastrophe is kept.
async function parseBody(res) {
  const text = await res.text()
  if (!text) return {}                                   // 204 / empty
  try { return JSON.parse(text) } catch { return {} }    // HTML error page etc.
}

// Build a conventional result: on failure always carry .ok=false + readable .error
function failure(message, status, extra = {}) {
  const out = { ok: false, error: message || msg('api.requestFailed'), ...extra }
  if (status) out.status = status
  return out
}

/* A guest who clicks a members-only action — post, like, create, cast —
   gets 401 LOGIN_REQUIRED from the server. The app wants a sign-up prompt
   on top of the page, not a toast or a bounce to /login. AuthProvider sets
   this hook at startup; api.js only calls it, keeps no state. */
let onLoginRequired = null
export function setLoginRequiredHandler(fn) { onLoginRequired = fn }

/* A route that sends the member's own words or photo to the AI provider
   answers 428 AI_CONSENT_REQUIRED until they have agreed once. The app asks
   (components/AiConsent.jsx sets this hook, and resolves true once the
   agreement is saved) and the same request then goes out again, so no page
   has to know about it. Declined, or no hook: the 428 comes back as an
   ordinary failure. */
let onAiConsentRequired = null
export function setAiConsentHandler(fn) { onAiConsentRequired = fn }

export const needsAiConsent = (status, body) => status === 428 && body?.code === 'AI_CONSENT_REQUIRED'

async function withAiConsent(send) {
  const first = await send()
  if (!needsAiConsent(first.status, first) || !onAiConsentRequired) return first
  const agreed = await onAiConsentRequired()
  // Declined: the pages show `error` as it comes, so say it in their language.
  return agreed ? send() : { ...first, error: msg('errors.AI_CONSENT_REQUIRED') }
}

async function request(path, options = {}) {
  return withAiConsent(() => requestOnce(path, options))
}

async function requestOnce(path, options = {}) {
  let res
  try {
    res = await fetch(BASE + path, {
      credentials: 'include',
      headers: { 'Content-Type': 'application/json', ...options.headers },
      ...options,
    })
  } catch {
    // Network down / connection refused — resolve so callers can show UI error.
    return failure(msg('api.networkError'))
  }

  // A deploy restarts the backend; nginx answers 503 with the maintenance
  // page. Send the whole app there (works in a home-screen PWA too) instead
  // of surfacing a bare "503" inside the current screen. Flask's own 503s
  // (AI cap / disabled, push not configured) are JSON and stay ordinary
  // errors — they used to bounce people to the maintenance page too.
  if (typeof window !== 'undefined'
      && isMaintenanceResponse(res.status, res.headers.get('content-type'))
      && !window.location.pathname.endsWith(MAINTENANCE_PATH)) {
    const { pathname, search, hash } = window.location
    window.location.assign(maintenanceHref(pathname, search, hash))
    return failure(msg('api.updating'), 503)
  }

  try {
    const body = await parseBody(res)
    if (!res.ok) {
      if (res.status === 401 && body.code === 'LOGIN_REQUIRED' && onLoginRequired) {
        onLoginRequired(path, options.method || 'GET')
      }
      // Backend error: prefer its message, fall back to HTTP status. The rest
      // of the body rides along — an error can carry detail the caller needs
      // (tarot's `retryable`, `error_kind`, `quota`), and dropping it here
      // would hide what the server took care to say.
      return failure(body.error || `HTTP ${res.status}`, res.status, body)
    }
    // Some endpoints only set .ok in the body; ensure it's present & serializable.
    return body && typeof body === 'object' ? { ok: body.ok !== false, ...body } : { ok: true, data: body }
  } catch {
    return failure(`HTTP ${res.status}`)
  }
}

export const api = {
  get:    (path)         => request(path),
  post:   (path, body)   => request(path, { method: 'POST',   body: JSON.stringify(body) }),
  put:    (path, body)   => request(path, { method: 'PUT',    body: JSON.stringify(body) }),
  patch:  (path, body)   => request(path, { method: 'PATCH',  body: JSON.stringify(body) }),
  delete: (path, body)   => request(path, body === undefined ? { method: 'DELETE' } : { method: 'DELETE', body: JSON.stringify(body) }),

  // Multipart (file upload) — no JSON header
  upload: (path, formData) => withAiConsent(() => uploadOnce(path, formData)),
}

async function uploadOnce(path, formData) {
    let res
    try {
      res = await fetch(BASE + path, { method: 'POST', credentials: 'include', body: formData })
    } catch {
      return failure(msg('api.networkError'))
    }
    try {
      const body = await parseBody(res)
      if (!res.ok) {
        if (res.status === 401 && body.code === 'LOGIN_REQUIRED' && onLoginRequired) {
          onLoginRequired(path, 'POST')
        }
        return failure(body.error || `HTTP ${res.status}`, res.status, body)
      }
      return body && typeof body === 'object' ? { ok: body.ok !== false, ...body } : { ok: true, data: body }
    } catch {
      return failure(`HTTP ${res.status}`)
    }
}
