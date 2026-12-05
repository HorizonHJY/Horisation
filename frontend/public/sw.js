// Arch Bay service worker.
// Phase 1 (MVP): install + take control, handle push with badge + notification,
// and expose a message channel the page can use to set the badge.

const CACHE_VERSION = 'archbay-sw-v1';

self.addEventListener('install', (event) => {
  // Take over as soon as this version is installed.
  self.skipWaiting();
});

self.addEventListener('activate', (event) => {
  event.waitUntil(self.clients.claim());
});

// Let pages set/clear the badge without each page having to ask for the
// Badging permission check itself.
self.addEventListener('message', (event) => {
  const data = event.data || {};
  if (data.type === 'SET_BADGE') {
    const count = Number(data.count) || 0;
    if (count > 0 && 'setAppBadge' in self.navigator) {
      self.navigator.setAppBadge(count).catch(() => {});
    } else if ('clearAppBadge' in self.navigator) {
      self.navigator.clearAppBadge().catch(() => {});
    }
  } else if (data.type === 'CLEAR_BADGE') {
    if ('clearAppBadge' in self.navigator) {
      self.navigator.clearAppBadge().catch(() => {});
    }
  }
});

// Real push payload comes from the web-push backend later. For now, be
// resilient to no-payload "ping" pushes the browser may deliver.
self.addEventListener('push', (event) => {
  let payload = {};
  try { payload = event.data ? event.data.json() : {}; } catch { payload = {}; }
  const title = payload.title || 'Arch Bay';
  const body  = payload.body  || 'You have a new message.';
  const url   = payload.url   || '/';
  const count = Number(payload.unread) || 0;

  event.waitUntil((async () => {
    if (count > 0 && 'setAppBadge' in self.navigator) {
      self.navigator.setAppBadge(count).catch(() => {});
    }
    await self.registration.showNotification(title, {
      body,
      icon: '/android-chrome-192x192.png',
      badge: '/favicon.png',
      data: { url },
      tag: payload.tag || 'archbay-msg',
    });
  })());
});

self.addEventListener('notificationclick', (event) => {
  event.notification.close();
  const url = (event.notification.data && event.notification.data.url) || '/';
  event.waitUntil((async () => {
    const all = await self.clients.matchAll({ type: 'window', includeUncontrolled: true });
    for (const c of all) {
      if ('focus' in c) { c.focus(); c.navigate(url).catch(() => {}); return; }
    }
    if (self.clients.openWindow) await self.clients.openWindow(url);
  })());
});
