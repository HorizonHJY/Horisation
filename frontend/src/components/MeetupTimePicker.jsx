import React, { useState } from 'react'
import Modal from './Modal'
import { APP_TZ } from '../utils'
import { useI18n } from '../i18n'
import { enumLabel } from '../lib/marketEnums'

/**
 * One meetup time picker for the whole app: the chat "+" menu, the accepted
 * card's "Propose new time", and the Market agenda's "Reschedule" all open
 * this. The caller only decides what to do with the chosen UTC instant.
 *
 * `datetime-local` works in the device's wall time; the stored value is UTC.
 * Default: now + 1 h, to the minute. Range: one minute from now up to
 * `maxDays` ahead (the server enforces MAX_MEETUP_DAYS = 30 as well).
 */

const pad = (n) => String(n).padStart(2, '0')
export const toLocalInput = (d) =>
  `${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())}T${pad(d.getHours())}:${pad(d.getMinutes())}`

export const defaultMeetupAt = (fromMs = Date.now()) => {
  const d = new Date(fromMs + 60 * 60 * 1000)
  d.setSeconds(0, 0)
  return toLocalInput(d)
}

const AT_FMT = new Intl.DateTimeFormat('en-US', {
  timeZone: APP_TZ, month: 'short', day: 'numeric', hour: '2-digit', minute: '2-digit',
})
/** The meetup instant in the circle's timezone (Chicago). With the
 *  language formatter from useI18n() it reads "Dec 8, 15:30" in the chosen language;
 *  without one (chat cards not yet migrated) it keeps "Dec 8, 03:30 PM". */
export const fmtMeetupAt = (at, fmt) => {
  if (fmt) return fmt.dayTime(at)
  try { return AT_FMT.format(new Date(at)) } catch { return at || '' }
}

/** Status chip text by code from market.enum.meetupStatus.<code>; an
 *  unknown code (newer server) renders as itself. */
export const meetupStatusLabel = (t, status) => enumLabel(t, 'meetupStatus', status)
/** badge-pill tone per status; the same chip in chat cards and the agenda. */
export const MEETUP_STATUS_TONE = {
  pending: 'badge-pill--warn', accepted: 'badge-pill--good',
  declined: 'badge-pill--muted', cancelled: 'badge-pill--muted', superseded: 'badge-pill--muted',
}

export default function MeetupTimePicker({
  title: titleProp,
  intro: introProp,
  confirmLabel: confirmProp,
  maxDays = 30,
  onSubmit,          // (atUtcIso) => Promise; the picker closes itself on resolve
  onClose,
}) {
  const { t } = useI18n()
  const title        = titleProp   ?? t('market.meetup.pickerTitle')
  const intro        = introProp   ?? t('market.meetup.pickerIntro')
  const confirmLabel = confirmProp ?? t('market.meetup.propose')
  const [at, setAt]     = useState(defaultMeetupAt)
  const [busy, setBusy] = useState(false)

  const submit = async () => {
    if (!at || busy) return
    setBusy(true)
    try {
      const ok = await onSubmit(new Date(at).toISOString())
      if (ok !== false) onClose()
    } finally {
      setBusy(false)
    }
  }

  return (
    <Modal onClose={busy ? () => {} : onClose} title={title} scrollable={false} dismissOnBackdrop={!busy}>
      <div className="modal-body">
        <p style={{ fontSize: '.88rem', color: 'var(--text-muted)', marginBottom: 12 }}>{intro}</p>
        <label htmlFor="meetup-at-input" style={{ fontSize: '.82rem', fontWeight: 600, display: 'block', marginBottom: 4 }}>
          {t('market.meetup.timeLabel')}
        </label>
        <input
          id="meetup-at-input"
          type="datetime-local"
          className="form-control"
          value={at}
          min={toLocalInput(new Date(Date.now() + 60000))}
          max={toLocalInput(new Date(Date.now() + maxDays * 24 * 3600 * 1000))}
          onChange={e => setAt(e.target.value)}
          style={{ marginBottom: 16 }}
        />
      </div>
      <div className="modal-footer">
        <button type="button" className="btn btn-outline-secondary" onClick={onClose} disabled={busy}>{t('common.cancel')}</button>
        <button type="button" className="btn btn-primary" disabled={!at || busy} onClick={submit}>
          {busy ? t('common.sending') : confirmLabel}
        </button>
      </div>
    </Modal>
  )
}
