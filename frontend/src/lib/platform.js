/** Runtime shell flag; role/permission gates remain separate. */
export function isNativeApp() {
  return typeof window !== 'undefined' && window.Capacitor?.isNativePlatform?.() === true
}

/**
 * Status-bar text colour inside the iOS App. iOS picks it from the system
 * appearance, but the site has its own light/dark toggle, so a dark page on a
 * light-mode phone would get dark clock text on a dark bar. Called through the
 * bridge the shell injects (Capacitor's built-in SystemBars plugin), so the web
 * bundle carries no Capacitor dependency. Does nothing in a browser.
 * Returns the style sent, or null when nothing was sent.
 */
export function syncNativeStatusBar(isDark) {
  if (!isNativeApp()) return null
  const style = isDark ? 'DARK' : 'LIGHT' // DARK = light text for a dark page
  try {
    const sent = window.Capacitor.nativePromise?.('SystemBars', 'setStyle', { style })
    sent?.catch?.(() => {})
  } catch {
    return null
  }
  return style
}
