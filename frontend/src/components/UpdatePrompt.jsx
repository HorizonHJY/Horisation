import { useEffect, useRef, useState } from 'react'

/* PWA update prompt.
   Home-screen PWAs can keep an old page alive for days. The service worker
   does not cache the shell, but the HTTP cache and the standalone webview
   still serve the old index.html. Compare the hashed entry script the page
   is running with the one in a freshly fetched index.html; if they differ,
   offer a refresh. The refresh clears caches and reloads once. */

export function currentAsset() {
  const s = document.querySelector('script[type="module"][src*="/assets/"]')
  const m = s?.src?.match(/\/assets\/index-[A-Za-z0-9_-]+\.js/)
  return m ? m[0] : null
}

export async function latestAsset() {
  try {
    const res = await fetch(`/index.html?ts=${Date.now()}`, { cache: 'no-store' })
    if (!res.ok) return null
    const html = await res.text()
    const m = html.match(/\/assets\/index-[A-Za-z0-9_-]+\.js/)
    return m ? m[0] : null
  } catch {
    return null
  }
}

/* The short build id inside an asset path: /assets/index-Ab12Cd.js → Ab12Cd.
   Shown on Settings as the build, next to the package version. */
export function buildIdOf(asset) {
  const m = asset?.match(/index-([A-Za-z0-9_-]+)\.js$/)
  return m ? m[1] : null
}

/* Drop the service worker's caches and reload once. Shared by the banner
   and the Settings page so both refresh the same way. */
export async function refreshApp() {
  try {
    if ('serviceWorker' in navigator) {
      const regs = await navigator.serviceWorker.getRegistrations()
      await Promise.all(regs.map(r => r.update().catch(() => {})))
    }
    if ('caches' in window) {
      const keys = await caches.keys()
      await Promise.all(keys.map(k => caches.delete(k)))
    }
  } finally {
    window.location.reload()
  }
}

export default function UpdatePrompt() {
  const [available, setAvailable] = useState(false)
  const [dismissed, setDismissed] = useState(false)
  const [busy, setBusy] = useState(false)
  const current = useRef(null)

  useEffect(() => {
    const mine = currentAsset()
    current.current = mine
    if (!mine) return
    let cancelled = false

    const check = async () => {
      const latest = await latestAsset()
      if (!cancelled && latest && latest !== current.current) setAvailable(true)
    }

    check()
    const timer = window.setInterval(check, 5 * 60 * 1000)
    const onVisible = () => { if (document.visibilityState === 'visible') check() }
    document.addEventListener('visibilitychange', onVisible)
    window.addEventListener('focus', check)
    return () => {
      cancelled = true
      window.clearInterval(timer)
      document.removeEventListener('visibilitychange', onVisible)
      window.removeEventListener('focus', check)
    }
  }, [])

  async function refresh() {
    setBusy(true)
    await refreshApp()
  }

  if (!available || dismissed) return null

  return (
    <div className="app-update" role="status" aria-live="polite">
      <i className="fas fa-arrows-rotate" aria-hidden="true" />
      <span className="app-update__text">有新版本可用 · A new version is ready</span>
      <button type="button" className="app-update__btn" onClick={refresh} disabled={busy}>
        {busy ? '刷新中…' : 'Refresh'}
      </button>
      <button type="button" className="app-update__close" aria-label="Later" onClick={() => setDismissed(true)}>
        <i className="fas fa-xmark" aria-hidden="true" />
      </button>
    </div>
  )
}
