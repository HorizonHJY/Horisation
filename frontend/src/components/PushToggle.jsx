import React, { useEffect, useState } from 'react'
import {
  pushSupported, pushPermission,
  currentSubscription, enablePush, disablePush,
} from '../pwa/push'

/**
 * A two-state switch for the user to enable or disable desktop push
 * notifications. Hidden on platforms that have no Push API at all. Written
 * so permission is only asked after the user clicks — iOS/Safari require
 * the request to originate from a user gesture.
 */
export default function PushToggle() {
  const [supported, setSupported] = useState(false)
  const [perm, setPerm] = useState('default')
  const [enabled, setEnabled] = useState(false)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')

  useEffect(() => {
    let alive = true
    ;(async () => {
      const ok = pushSupported()
      if (!alive) return
      setSupported(ok)
      if (!ok) return
      setPerm(pushPermission())
      const sub = await currentSubscription()
      if (alive) setEnabled(!!sub)
    })()
    return () => { alive = false }
  }, [])

  if (!supported) return null

  async function toggle() {
    setError('')
    setBusy(true)
    try {
      if (enabled) {
        await disablePush()
        setEnabled(false)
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

  const label = enabled ? 'Disable desktop notifications' : 'Enable desktop notifications'
  const hint  = enabled
    ? 'You will see an alert on this device when a new message arrives, even if the app is closed.'
    : 'Get an alert and a red badge on the app icon when someone messages you.'

  return (
    <div className='card border-0 shadow-sm p-4 mb-4'>
      <h5 className='fw-bold mb-2'>Desktop notifications</h5>
      <p className='text-muted small mb-3'>{hint}</p>
      <button type='button' className='btn btn-outline-primary align-self-start'
              onClick={toggle} disabled={busy || perm === 'denied'}>
        {busy ? <span className='spinner-border spinner-border-sm me-2' /> : null}
        {label}
      </button>
      {perm === 'denied' && (
        <div className='small text-danger mt-2'>
          Notifications are blocked in your browser settings. Allow them for this site, then come back.
        </div>
      )}
      {error && <div className='small text-danger mt-2'>{error}</div>}
    </div>
  )
}
