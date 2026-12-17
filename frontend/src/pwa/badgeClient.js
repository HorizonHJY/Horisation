// Tiny helper for talking to the Arch Bay service worker.
// Pages call setUnread(n) when they know the new count; the SW sets the
// OS-level app badge. Falls back to a no-op where PWA isn't supported.

import { isNativeApp } from '../lib/platform'

export async function registerServiceWorker() {
  if (isNativeApp()) return null;
  if (!('serviceWorker' in navigator)) return null;
  try {
    const reg = await navigator.serviceWorker.register('/sw.js', { scope: '/' });
    return reg;
  } catch (err) {
    console.warn('[pwa] SW registration failed:', err);
    return null;
  }
}

export async function setUnread(count) {
  const n = Math.max(0, Number(count) || 0);
  // In a browser tab (not installed PWA) setAppBadge mostly no-ops but
  // Chrome still honors it in the current window — try both channels.
  if ('setAppBadge' in navigator) {
    try { await (n > 0 ? navigator.setAppBadge(n) : navigator.clearAppBadge()); } catch {}
  }
  if ('serviceWorker' in navigator && navigator.serviceWorker.controller) {
    try { navigator.serviceWorker.controller.postMessage({ type: 'SET_BADGE', count: n }); } catch {}
  }
}

export async function clearUnread() {
  return setUnread(0);
}
