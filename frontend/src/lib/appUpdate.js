/* PWA update detection.

   An installed home-screen app can keep an old page alive for days: the
   service worker does not cache the shell, but the HTTP cache and the
   standalone webview happily serve the index.html they already have. The
   only reliable signal is the hashed entry script — compare the one this
   document is running with the one in a freshly fetched index.html.

   The pure helpers live here so they can be tested without a DOM; the
   browser-side wrappers are thin on purpose. UpdatePrompt re-exports them
   for the Settings page. */

const ASSET_RE = /\/assets\/index-[A-Za-z0-9_-]+\.js/
const BUILD_RE = /index-([A-Za-z0-9_-]+)\.js$/

/* Target build of the one automatic reload we allow per build. Survives the
   reload (same tab/app session) so a server still serving the old index
   cannot put us in a reload loop. */
export const PENDING_KEY = 'archbay.pendingBuild'

/* Cache-busting query on the reload navigation. A new query is a new URL,
   so the webview cannot answer it from its HTTP cache. */
export const BUST_PARAM = '_v'

export const CHECK_INTERVAL_MS = 60 * 1000

/* The hashed entry script inside an index.html (or inside a script src). */
export function assetFromHtml(html) {
  if (typeof html !== 'string') return null
  const m = html.match(ASSET_RE)
  return m ? m[0] : null
}

/* The short build id inside an asset path: /assets/index-Ab12Cd.js → Ab12Cd.
   Shown on Settings as the build, next to the package version. */
export function buildIdOf(asset) {
  const m = typeof asset === 'string' ? asset.match(BUILD_RE) : null
  return m ? m[1] : null
}

/* Only a known-vs-known mismatch counts. A failed probe (null) must never
   look like a new build, or every offline minute would trigger a reload. */
export function isNewBuild(current, latest) {
  return Boolean(current && latest && current !== latest)
}

/* What to do about the build we just saw.
     none   — nothing new, or not enough information
     reload — refresh now, this is the first attempt for this build
     hold    — new build, but the app is hidden or the user is typing;
               re-check on the next visibility/focus change
     banner — we already reloaded once for this build and are still on the
              old one, so stop reloading and let the user decide */
export function decideUpdateAction({ current, latest, pending, visible = true, typing = false }) {
  if (!isNewBuild(current, latest)) return 'none'
  if (pending && pending === latest) return 'banner'
  if (!visible || typing) return 'hold'
  return 'reload'
}

/* Inputs where a reload could eat a keystroke. Checkboxes and friends hold
   no half-finished text, so they never delay an update. */
const NON_TEXT_INPUT = new Set([
  'button', 'checkbox', 'color', 'file', 'hidden', 'image',
  'radio', 'range', 'reset', 'submit',
])

export function isEditable(el) {
  if (!el) return false
  const tag = String(el.tagName || '').toUpperCase()
  if (tag === 'TEXTAREA') return true
  if (tag === 'INPUT') return !NON_TEXT_INPUT.has(String(el.type || 'text').toLowerCase())
  return el.isContentEditable === true
}

/* Unsent text. Losing it is the only thing a refresh can actually damage. */
export function hasDraft(el) {
  if (!isEditable(el)) return false
  if (typeof el.value === 'string') return el.value.length > 0
  return String(el.textContent || '').trim().length > 0
}

/* How long after the last keystroke the user still counts as mid-sentence. */
export const TYPING_IDLE_MS = 10 * 1000

/* Focus alone is not typing: pages auto-focus their first field, and an
   empty auto-focused login box must not postpone an update forever — that
   is the stuck-on-the-old-build complaint. Hold back only for a live
   keystroke or for text the user has not sent yet. */
export function isTypingInto(el, { lastKeyAt = 0, now = Date.now() } = {}) {
  if (!isEditable(el)) return false
  if (lastKeyAt && now - lastKeyAt < TYPING_IDLE_MS) return true
  return hasDraft(el)
}

/* Unique URL for the probe, paired with cache: 'no-store' because some
   webviews honour one and not the other.

   Probes the root path rather than /index.html: the server answers the shell
   route with no-store/must-revalidate, while a literal /index.html is served
   through the plain static-file branch and can be held by a proxy or the
   webview with the long cache that hashed assets get. */
export function shellProbeUrl(now = Date.now()) {
  return `/?shell=${now}`
}

/* Same page, same path, same hash — only the cache-busting query changes. */
export function bustedHref(href, token) {
  try {
    const url = new URL(href)
    url.searchParams.set(BUST_PARAM, String(token))
    return url.toString()
  } catch {
    return href
  }
}

/* Where the refresh should navigate. Tagging the URL with the target build
   id keeps it stable across retries; if that would reproduce the current
   URL exactly, fall back to the clock so the navigation is still a new URL. */
export function nextHref(current, target, now = Date.now()) {
  const token = buildIdOf(target) || target || now
  const href = bustedHref(current, token)
  return href === current ? bustedHref(current, now) : href
}

// ── browser side ───────────────────────────────────────────────────

export function currentAsset() {
  const s = document.querySelector('script[type="module"][src*="/assets/"]')
  return assetFromHtml(s?.src || '')
}

export async function latestAsset() {
  try {
    const res = await fetch(shellProbeUrl(), { cache: 'no-store' })
    if (!res.ok) return null
    return assetFromHtml(await res.text())
  } catch {
    return null
  }
}

/* Nudge the worker so the new sw.js is picked up too. Deliberately does not
   unregister: this worker handles push and the app badge and caches no
   fetches, so dropping it would cost notifications and buy nothing. */
export async function syncServiceWorker() {
  if (!('serviceWorker' in navigator)) return
  try {
    const reg = await navigator.serviceWorker.getRegistration()
    if (reg) await reg.update()
  } catch { /* worker trouble must not block the refresh */ }
}

export function readPending() {
  try { return window.sessionStorage.getItem(PENDING_KEY) } catch { return null }
}

export function markPending(asset) {
  try { window.sessionStorage.setItem(PENDING_KEY, asset) } catch { /* private mode */ }
}

export function clearPending() {
  try { window.sessionStorage.removeItem(PENDING_KEY) } catch { /* private mode */ }
}

/* Drop every Cache API entry, nudge the worker, then navigate to the same
   page with a fresh query so the new index.html is actually fetched.
   Shared by the banner, the automatic refresh and the Settings page. */
export async function refreshApp(target = null) {
  try {
    await syncServiceWorker()
    if ('caches' in window) {
      const keys = await caches.keys()
      await Promise.all(keys.map(k => caches.delete(k).catch(() => {})))
    }
  } catch { /* fall through: a reload is still better than staying put */ }
  window.location.replace(nextHref(window.location.href, target))
}
