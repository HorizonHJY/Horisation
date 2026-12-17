import React, { useEffect, useState } from 'react'
import {
  pushSupported, pushPermission,
  currentSubscription, enablePush, disablePush,
} from '../pwa/push'
import { useI18n } from '../i18n'
import { isNativeApp } from '../lib/platform'

/**
 * A two-state switch for the user to enable or disable desktop push
 * notifications. Disabled on platforms that have no Push API at all. Written
 * so permission is only asked after the user clicks — iOS/Safari require
 * the request to originate from a user gesture.
 */
export default function PushToggle() {
  const { t } = useI18n()
  const [supported, setSupported] = useState(false)
  const [perm, setPerm] = useState('default')
  const [enabled, setEnabled] = useState(false)
  const [busy, setBusy] = useState(true)
  const [error, setError] = useState('')

  useEffect(() => {
    if (isNativeApp()) return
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
        if (alive) setError(t('push.readFailed'))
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
        setError(t('push.denied'))
      } else if (msg === 'not_configured') {
        setError(t('push.notConfigured'))
      } else {
        setError(t('push.changeFailed', { msg }))
      }
    } finally {
      setBusy(false)
    }
  }

  if (isNativeApp()) return null

  return (
    <section className='card p-4' aria-label={t('push.sectionAria')}>
      <label className='profile-notification-label d-flex align-items-center justify-content-between gap-3' htmlFor='enable-notifications'>
        <span className='fw-semibold'>{t('push.toggle')}</span>
        <input id='enable-notifications' type='checkbox' role='switch' className='profile-notification-switch'
          checked={enabled} onChange={toggle} disabled={busy || !supported || perm === 'denied'} />
      </label>
      {!supported && <div className='small text-muted mt-2'>{t('push.unsupported')}</div>}
      {perm === 'denied' && <div className='small text-danger mt-2'>{t('push.allowInSettings')}</div>}
      {error && <div role='alert' className='small text-danger mt-2'>{error}</div>}
    </section>
  )
}
