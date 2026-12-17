import React, { useEffect, useState } from 'react'
import {
  pushSupported, pushPermission,
  currentSubscription, enablePush,
} from '../pwa/push'
import { useAuth } from '../App'
import { useI18n } from '../i18n'
import { isNativeApp } from '../lib/platform'

/**
 * A one-row banner we show at the top of the app the first time a user is
 * signed in and hasn't made a choice about desktop notifications yet. Shows
 * a tiny animated preview of what the badged app icon looks like, so the
 * question is "want this?" instead of a wall of text.
 *
 * Re-prompt policy:
 *   - User taps Enable + grants permission  → never shown again.
 *   - User taps Later                       → hidden for 7 days.
 *   - Browser permission is already denied  → not shown (would spam a dead
 *                                              path; Profile toggle is still
 *                                              there for a manual reset).
 */
const SNOOZE_KEY   = 'archbay.push_prompt.snoozed_until'
const SNOOZE_DAYS  = 7
const SNOOZE_MS    = SNOOZE_DAYS * 24 * 60 * 60 * 1000

export default function PushPromptBanner() {
  const { user } = useAuth()
  const { t } = useI18n()
  const [shown, setShown] = useState(false)
  const [busy, setBusy]   = useState(false)
  const [error, setError] = useState('')

  useEffect(() => {
    if (isNativeApp()) return
    let alive = true
    async function check() {
      const why = (reason) => {
        // eslint-disable-next-line no-console
        if (typeof window !== 'undefined' && window.__ARCHBAY_PUSH_DEBUG) console.log('[push-banner] not showing:', reason)
      }
      if (!user) return why('no user')
      if (!pushSupported()) return why('Push API unsupported')

      // 'denied' is a dead end — the browser will refuse to reprompt from
      // code, so the banner can't help. 'default' and 'granted' both mean
      // we might be able to subscribe (granted can happen when the user
      // disabled Arch Bay's subscription from Profile; the permission
      // itself is still open, we just lost the PushSubscription).
      if (pushPermission() === 'denied') return why('permission denied')

      const snoozedUntil = parseInt(localStorage.getItem(SNOOZE_KEY) || '0', 10)
      if (snoozedUntil && Date.now() < snoozedUntil) {
        return why(`snoozed until ${new Date(snoozedUntil).toLocaleString()}`)
      }

      const sub = await currentSubscription()
      if (!alive) return
      if (sub) return why('already subscribed')
      setShown(true)
    }
    check()
    return () => { alive = false }
  }, [user])

  if (isNativeApp() || !shown) return null

  async function onEnable() {
    setError('')
    setBusy(true)
    try {
      await enablePush()
      localStorage.removeItem(SNOOZE_KEY)
      setShown(false)
    } catch (e) {
      const msg = String((e && e.message) || e)
      if (msg === 'permission_denied') {
        setError(t('push.permissionDenied'))
        // Permission is now terminally denied for this origin — don't keep
        // offering it on every login. Snooze a long time; a manual retry
        // in Profile is still available.
        localStorage.setItem(SNOOZE_KEY, String(Date.now() + SNOOZE_MS * 4))
      } else {
        setError(msg)
      }
    } finally {
      setBusy(false)
    }
  }

  function onLater() {
    localStorage.setItem(SNOOZE_KEY, String(Date.now() + SNOOZE_MS))
    setShown(false)
  }

  return (
    <div className="push-prompt" role="region" aria-label={t('push.bannerAria')}>
      {/* The animated icon-with-badge preview — this IS the explanation. */}
      <div className="push-prompt__preview" aria-hidden="true">
        <svg viewBox="0 0 64 64" width="44" height="44" className="push-prompt__icon">
          <rect width="64" height="64" rx="12" fill="#F7F7F7" stroke="#304E42" strokeWidth="1.5" />
          <path d="M14 48 C14 48 14 24 32 20 C50 24 50 48 50 48" fill="none" stroke="#304E42" strokeWidth="6" strokeLinecap="round" strokeLinejoin="round"/>
          <ellipse cx="32" cy="48" rx="10" ry="4" fill="#304E42"/>
        </svg>
        <span className="push-prompt__badge">3</span>
      </div>

      <div className="push-prompt__text">
        <strong>{t('push.title')}</strong>
        {error && <div className="push-prompt__error">{error}</div>}
      </div>

      <div className="push-prompt__actions">
        <button className="btn btn-sm btn-outline-secondary" type="button"
                onClick={onLater} disabled={busy}>{t('push.later')}</button>
        <button className="btn btn-sm btn-primary" type="button"
                onClick={onEnable} disabled={busy}>
          {busy ? <span className="spinner-border spinner-border-sm me-2" /> : null}
          {t('push.enable')}
        </button>
      </div>
    </div>
  )
}
