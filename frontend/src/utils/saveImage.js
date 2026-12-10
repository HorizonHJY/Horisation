/**
 * Save an image to the device from a PWA, with a reasonable fallback.
 *
 * iOS Safari (incl. standalone PWA): `<a download>` is ignored. The one
 * reliable path to the Photos library is Web Share API Level 2 — hand the
 * system share sheet a File and the user picks "Save Image".
 *
 * Android Chrome: `<a download>` works and lands in /Downloads, but share
 * with files is also supported and lets the user pick Photos directly,
 * so we prefer share where available.
 *
 * Desktop: share with files is unsupported in most browsers; `<a download>`
 * is already the native, familiar flow.
 */

import { translate } from '../i18n/dict.js'

// Not a component: read the language LangProvider writes to <html lang>.
const docLang = () => (typeof document !== 'undefined' && document.documentElement.lang === 'zh') ? 'zh' : 'en'
const msg = key => translate(docLang(), key)

export function isStandalone() {
  if (typeof window === 'undefined') return false
  return (
    window.matchMedia?.('(display-mode: standalone)').matches
    // iOS Safari pre-Share-API fallback flag; harmless on other platforms.
    || window.navigator?.standalone === true
  )
}

function fallbackAnchorDownload(url, filename) {
  const a = document.createElement('a')
  a.href = url
  a.download = filename || ''
  a.rel = 'noopener'
  // Older WebKit ignores programmatic clicks on detached anchors, so attach.
  document.body.appendChild(a)
  a.click()
  a.remove()
}

/**
 * Save an image.
 *
 * @param {object} args
 * @param {string} args.url        Absolute or same-origin URL to the image.
 * @param {string} [args.filename] Suggested filename. Defaults to a timestamp.
 * @param {string} [args.title]    Share-sheet title (iOS).
 * @param {string} [args.text]     Share-sheet body text (ignored by Photos).
 * @param {(msg: string, kind?: string) => void} [args.onError] Toast hook.
 * @returns {Promise<'shared' | 'downloaded' | 'cancelled'>}
 */
export async function saveImage({ url, filename, title, text, onError } = {}) {
  if (!url) {
    onError?.(msg('common.saveImageNoImage'), 'danger')
    return 'cancelled'
  }
  const safeName = filename || `image-${Date.now()}.jpg`

  const canShareFiles = typeof navigator !== 'undefined'
    && typeof navigator.canShare === 'function'
    && typeof navigator.share === 'function'

  if (canShareFiles) {
    try {
      const res = await fetch(url, { credentials: 'omit' })
      if (!res.ok) throw new Error(`fetch ${res.status}`)
      const blob = await res.blob()
      const type = blob.type || 'image/jpeg'
      const file = new File([blob], safeName, { type })
      if (navigator.canShare({ files: [file] })) {
        try {
          await navigator.share({ files: [file], title, text })
          return 'shared'
        } catch (err) {
          // User dismissed the sheet — not an error worth surfacing.
          if (err?.name === 'AbortError') return 'cancelled'
          // Share failed for another reason (permission, transient); fall through.
        }
      }
    } catch (err) {
      // Fetching the blob failed (CORS, offline, 403). Fall back to anchor.
      if (err?.name === 'AbortError') return 'cancelled'
    }
  }

  try {
    fallbackAnchorDownload(url, safeName)
    return 'downloaded'
  } catch {
    onError?.(msg('common.saveImageFailed'), 'danger')
    return 'cancelled'
  }
}
