// Web Push subscription helpers. The UI calls enablePush() from a user
// gesture (iOS and Safari require this); everything else stays silent.

import { api } from '../api'

/** Push + Notification support probe. */
export function pushSupported() {
  if (typeof window === 'undefined') return false
  return 'serviceWorker' in navigator
    && 'PushManager' in window
    && 'Notification' in window
}

/** Current permission string: granted | denied | default | unsupported. */
export function pushPermission() {
  if (!pushSupported()) return 'unsupported'
  return Notification.permission
}

/** Base64url → Uint8Array (applicationServerKey expects raw bytes). */
function urlBase64ToUint8Array(base64String) {
  const padding = '='.repeat((4 - (base64String.length % 4)) % 4)
  const base64 = (base64String + padding).replace(/-/g, '+').replace(/_/g, '/')
  const raw = atob(base64)
  const out = new Uint8Array(raw.length)
  for (let i = 0; i < raw.length; i++) out[i] = raw.charCodeAt(i)
  return out
}

/** Already subscribed? Returns the PushSubscription or null. */
export async function currentSubscription() {
  if (!pushSupported()) return null
  const reg = await navigator.serviceWorker.ready
  return reg.pushManager.getSubscription()
}

/** Ask permission (must be called from a click), subscribe, store server-side. */
export async function enablePush() {
  if (!pushSupported()) throw new Error('unsupported')
  const perm = await Notification.requestPermission()
  if (perm !== 'granted') throw new Error('permission_denied')

  const { public_key } = await api.get('/api/push/public-key')
  if (!public_key) throw new Error('not_configured')

  const reg = await navigator.serviceWorker.ready
  let sub = await reg.pushManager.getSubscription()
  if (!sub) {
    sub = await reg.pushManager.subscribe({
      userVisibleOnly: true,
      applicationServerKey: urlBase64ToUint8Array(public_key),
    })
  }
  await api.post('/api/push/subscribe', sub.toJSON())
  return sub
}

/** Unsubscribe the browser and forget on the server. */
export async function disablePush() {
  if (!pushSupported()) return
  const reg = await navigator.serviceWorker.ready
  const sub = await reg.pushManager.getSubscription()
  if (!sub) return
  const endpoint = sub.endpoint
  try { await sub.unsubscribe() } catch {}
  try { await api.post('/api/push/unsubscribe', { endpoint }) } catch {}
}
