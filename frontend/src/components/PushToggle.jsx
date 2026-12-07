import React, { useEffect, useState } from 'react'
import {
  pushSupported, pushPermission,
  currentSubscription, enablePush, disablePush,
} from '../pwa/push'

/**
 * A two-state switch for the user to enable or disable desktop push
 * notifications. Disabled on platforms that have no Push API at all. Written
 * so permission is only asked after the user clicks — iOS/Safari require
 * the request to originate from a user gesture.
 */
export default function PushToggle() {
  const [supported, setSupported] = useState(false)
  const [perm, setPerm] = useState('default')
  const [enabled, setEnabled] = useState(false)
  const [busy, setBusy] = useState(true)
  const [error, setError] = useState('')

  useEffect(() => {
    let alive = true
    ;(async () => {
      const ok = pushSupported()
      if (!alive) return
      setSupported(ok)
      if (!ok) { setBusy(false); return }
      setPerm(pushPermission())
      try {
        const sub = await currentSubscription()
        if (alive) setEnabled(!!sub)
      } catch {
        if (alive) setError('Could not read notification settings.')
      } finally {
        if (alive) setBusy(false)
      }
    })()
    return () => { alive = false }
  }, [])


  async function toggle() {
    setError('')
    setBusy(true)
    try {
      if (enabled) {
        await disablePush()
        setEnabled(!!(await currentSubscription()))
      } else {
        await enablePush()
        setEnabled(true)
        setPerm('granted')
      }
    } catch (e) {
      const msg = String((e && e.message) || e)
      if (msg === 'permission_denied') {
        setError('Permission denied. Enable notifications in your browser settings, then try again.')
      } else if (msg === 'not_configured') {
        setError('Push is not configured on the server yet.')
      } else {
        setError('Could not change the subscription. ' + msg)
      }
    } finally {
      setBusy(false)
    }
  }

  return (
    <section className='card p-4' aria-label='Notifications'>
      <label className='profile-notification-label d-flex align-items-center justify-content-between gap-3' htmlFor='enable-notifications'>
        <span className='fw-semibold'>Enable notifications</span>
        <input id='enable-notifications' type='checkbox' role='switch' className='profile-notification-switch'
          checked={enabled} onChange={toggle} disabled={busy || !supported || perm === 'denied'} />
      </label>
      {!supported && <div className='small text-muted mt-2'>Notifications are not supported in this browser.</div>}
      {perm === 'denied' && <div className='small text-danger mt-2'>Allow notifications in your browser settings.</div>}
      {error && <div role='alert' className='small text-danger mt-2'>{error}</div>}
    </section>
  )
}
