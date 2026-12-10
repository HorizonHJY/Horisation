import { useEffect, useRef, useState } from 'react'
import {
  CHECK_INTERVAL_MS, buildIdOf, clearPending, currentAsset, decideUpdateAction,
  isTypingInto, latestAsset, markPending, readPending, refreshApp, syncServiceWorker,
} from '../lib/appUpdate'
import { translate } from '../i18n/dict.js'

/* PWA update prompt.
   Checks every minute, and on every visibility/focus change, whether the
   deployed entry script still matches the one this document is running. On a
   mismatch it refreshes by itself — once per build, guarded by
   sessionStorage — so the installed app never needs a full quit. The banner
   stays as the fallback for when the automatic refresh did not take. */

/* This banner mounts above every provider so it works even when sign-in
   fails, so it reads the language from <html lang> instead of the hook. */
const docLang = () => (typeof document !== 'undefined' && document.documentElement.lang === 'zh') ? 'zh' : 'en'

/* Re-exported for the Settings page's version card, which runs the same
   check on demand. */
export { currentAsset, latestAsset, buildIdOf, refreshApp }

export default function UpdatePrompt() {
  const [latest, setLatest] = useState(null)
  const [dismissedFor, setDismissedFor] = useState(null)
  const [busy, setBusy] = useState(false)
  const mine = useRef(null)

  useEffect(() => {
    const asset = currentAsset()
    mine.current = asset
    // Dev server: the entry is /src/main.jsx, there is nothing to compare.
    if (!asset) return

    // We are running the build a previous reload was aiming at, so that
    // reload worked; release the guard for the next deployment.
    if (readPending() === asset) clearPending()

    let cancelled = false
    let reloading = false
    let lastKeyAt = 0
    const onKey = () => { lastKeyAt = Date.now() }
    window.addEventListener('keydown', onKey, { capture: true, passive: true })

    const check = async () => {
      if (cancelled || reloading) return
      const found = await latestAsset()
      if (cancelled || !found) return
      if (found === mine.current) { setLatest(null); return }

      // A new build is live: make sure the newest worker is picked up too.
      await syncServiceWorker()
      if (cancelled || reloading) return

      const action = decideUpdateAction({
        current: mine.current,
        latest: found,
        pending: readPending(),
        visible: document.visibilityState === 'visible',
        typing: isTypingInto(document.activeElement, { lastKeyAt }),
      })
      if (action === 'none') return
      setLatest(found)
      if (action !== 'reload') return   // hold / banner: wait for the user or the next focus

      reloading = true
      markPending(found)
      await refreshApp(found)
    }

    check()
    const timer = window.setInterval(check, CHECK_INTERVAL_MS)
    const onVisible = () => { if (document.visibilityState === 'visible') check() }
    document.addEventListener('visibilitychange', onVisible)
    window.addEventListener('focus', check)
    return () => {
      cancelled = true
      window.clearInterval(timer)
      window.removeEventListener('keydown', onKey, { capture: true })
      document.removeEventListener('visibilitychange', onVisible)
      window.removeEventListener('focus', check)
    }
  }, [])

  async function refresh() {
    setBusy(true)
    if (latest) markPending(latest)
    await refreshApp(latest)
  }

  if (!latest || dismissedFor === latest) return null

  const t = key => translate(docLang(), key)
  return (
    <div className="app-update" role="status" aria-live="polite">
      <i className="fas fa-arrows-rotate" aria-hidden="true" />
      <span className="app-update__text">{t('shell.updateReady')}</span>
      <button type="button" className="app-update__btn" onClick={refresh} disabled={busy}>
        {busy ? t('shell.refreshing') : t('shell.refresh')}
      </button>
      <button type="button" className="app-update__close" aria-label={t('shell.later')} onClick={() => setDismissedFor(latest)}>
        <i className="fas fa-xmark" aria-hidden="true" />
      </button>
    </div>
  )
}
