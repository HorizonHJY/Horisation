import React, { useState, useEffect, useCallback, useMemo } from 'react'
import { useNavigate } from 'react-router-dom'
import { api } from '../api'
import HandLoader from '../components/HandLoader'
import { ConfirmDialog } from '../components/Modal'
import MeetupTimePicker, { fmtMeetupAt, meetupStatusLabel, MEETUP_STATUS_TONE } from '../components/MeetupTimePicker'
import { useI18n, errText } from '../i18n'

/**
 * Market → Meetup: my meetup agenda. Every meetup where I am seller or buyer,
 * in three groups: Upcoming (accepted, soonest first), Pending (awaiting an
 * answer, mine or theirs), History (collapsed: past, declined, cancelled,
 * superseded). Row actions call the same endpoints the chat cards use; the
 * server posts the matching [sys:meetup*] card into the chat.
 *
 * UI copy lives under market.meetups.* / common.*; listing titles and user
 * names are shown as stored. Times go through `fmt` so the month name and
 * clock follow the chosen language (always Chicago time).
 */

function groupMeetups(rows, nowMs) {
  const upcoming = [], pending = [], history = []
  for (const m of rows) {
    const t = new Date(m.at).getTime()
    if (m.status === 'accepted' && t > nowMs)       upcoming.push(m)
    else if (m.status === 'pending' && t > nowMs)   pending.push(m)
    else                                            history.push(m)   // past or terminal
  }
  upcoming.sort((a, b) => new Date(a.at) - new Date(b.at))
  pending.sort((a, b) => new Date(a.at) - new Date(b.at))
  history.sort((a, b) => new Date(b.at) - new Date(a.at))
  return { upcoming, pending, history }
}

function StatusChip({ status, past }) {
  const { t } = useI18n()
  const label = past && status === 'accepted' ? t('common.done')
              : past && status === 'pending'  ? t('market.meetups.expired')
              : meetupStatusLabel(t, status)
  const tone  = past && (status === 'accepted' || status === 'pending') ? 'badge-pill--muted' : (MEETUP_STATUS_TONE[status] || '')
  return <span className={`badge-pill ${tone}`}>{label}</span>
}

function MeetupRow({ m, me, past, onOpenChat, onReschedule, onCancel, onRespond, busy, selecting, selected, onSelect }) {
  const { t, fmt } = useI18n()
  const live = !past && (m.status === 'accepted' || m.status === 'pending')
  const iProposed = m.proposed_by === me
  const canAnswer = live && m.status === 'pending' && !iProposed
  const when = fmtMeetupAt(m.at, fmt)
  return (
    <li className={`meetup-row${live ? '' : ' is-muted'}`}>
      <div className="meetup-row__main">
        <div className="meetup-row__when">
          {selecting && (
            <label className="d-flex align-items-center gap-2" htmlFor={`meetup-select-${m.id}`}>
              <input id={`meetup-select-${m.id}`} type="checkbox" className="form-check-input m-0"
                     checked={selected} disabled={busy} onChange={() => onSelect(m.id)} />
              <span className="visually-hidden">
                {t('market.meetups.selectRow', { title: m.listing_title || t('market.meetups.listing'), name: m.other_display || t('common.member'), time: when })}
              </span>
            </label>
          )}
          <i className="fas fa-clock" aria-hidden="true" />
          <time dateTime={m.at}>{when}</time>
          <span className="meetup-row__tz">{t('market.meetups.tz')}</span>
          <StatusChip status={m.status} past={past} />
        </div>
        <div className="meetup-row__what">
          <span className="meetup-row__title">{m.listing_title || t('market.meetups.listingRemoved')}</span>
          <span className="meetup-row__with">{t('market.meetups.with', { name: m.other_display || t('common.member') })}</span>
          {m.status === 'pending' && live && (
            <span className="meetup-row__note">{iProposed ? t('market.meetups.waitingTheirs') : t('market.meetups.waitingYours')}</span>
          )}
        </div>
      </div>
      <div className="meetup-row__actions">
        {canAnswer && (
          <>
            <button type="button" className="btn btn-sm btn-primary" disabled={busy}
                    onClick={() => onRespond(m, 'accept')}>
              <i className="fas fa-check me-1" aria-hidden="true" />{t('market.meetups.accept')}
            </button>
            <button type="button" className="btn btn-sm btn-outline-secondary" disabled={busy}
                    onClick={() => onRespond(m, 'decline')}>{t('market.meetups.decline')}</button>
          </>
        )}
        <button type="button" className="btn btn-sm btn-outline-secondary" onClick={() => onOpenChat(m)}>
          <i className="fas fa-comment-dots me-1" aria-hidden="true" />{t('market.meetups.openChat')}
        </button>
        {m.status === 'accepted' && !past && (
          <a className="btn btn-sm btn-outline-success" href={`/api/market/meetup/${m.id}.ics`} download>
            <i className="fas fa-calendar-plus me-1" aria-hidden="true" />{t('market.meetups.addCalendar')}
          </a>
        )}
        {live && (
          <button type="button" className="btn btn-sm btn-outline-secondary" disabled={busy}
                  onClick={() => onReschedule(m)}>
            <i className="fas fa-clock-rotate-left me-1" aria-hidden="true" />{t('market.meetups.reschedule')}
          </button>
        )}
        {live && (m.status === 'accepted' || iProposed) && (
          <button type="button" className="btn btn-sm btn-outline-danger" disabled={busy}
                  onClick={() => onCancel(m)}>
            <i className="fas fa-ban me-1" aria-hidden="true" />{m.status === 'pending' ? t('market.meetups.withdraw') : t('common.cancel')}
          </button>
        )}
      </div>
    </li>
  )
}

export default function MarketMeetups({ user, showToast }) {
  const { t, fmt } = useI18n()
  const navigate = useNavigate()
  const me = user?.username
  const [rows, setRows]       = useState(null)       // null = loading
  const [error, setError]     = useState('')
  const [busyId, setBusyId]   = useState(null)
  const [reschedule, setReschedule] = useState(null)  // meetup row
  const [cancelTarget, setCancelTarget] = useState(null)
  const [cancelBusy, setCancelBusy] = useState(false)
  const [selecting, setSelecting] = useState(false)
  const [selectedIds, setSelectedIds] = useState([])
  const [deleteTarget, setDeleteTarget] = useState(null)
  const [deleteBusy, setDeleteBusy] = useState(false)

  const load = useCallback(async () => {
    const d = await api.get('/api/market/meetups/mine')
    if (d.ok) { setRows(d.meetups || []); setError('') }
    else { setRows([]); setError(errText(d, t, 'market.meetups.loadFailed')) }
  }, [t])

  useEffect(() => { if (me) load() }, [me, load])
  useEffect(() => {
    const onVisible = () => { if (document.visibilityState === 'visible') load() }
    document.addEventListener('visibilitychange', onVisible)
    return () => document.removeEventListener('visibilitychange', onVisible)
  }, [load])

  const groups = useMemo(() => groupMeetups(rows || [], Date.now()), [rows])
  const say = (msg, type) => showToast ? showToast(msg, type) : null
  const selectedHistory = groups.history.filter(m => selectedIds.includes(m.id))
  const toggleSelected = (id) => setSelectedIds(ids => ids.includes(id) ? ids.filter(x => x !== id) : [...ids, id])
  const cancelSelection = () => { setSelecting(false); setSelectedIds([]) }

  const confirmDelete = async () => {
    if (!deleteTarget?.length || deleteBusy) return
    setDeleteBusy(true)
    try {
      const r = await api.post('/api/market/meetups/delete', { ids: deleteTarget })
      if (!Array.isArray(r.ok)) { say(errText(r, t, 'market.meetups.deleteFailed'), 'danger'); return }
      const skipped = r.skipped?.length || 0
      const msg = t('market.meetups.deleted', { count: r.ok.length, n: fmt.number(r.ok.length) })
        + (skipped ? t('market.meetups.skipped', { count: skipped, n: fmt.number(skipped) }) : '')
      say(msg, skipped ? 'warning' : 'success')
      setDeleteTarget(null)
      cancelSelection()
      await load()
    } finally { setDeleteBusy(false) }
  }

  const openChat = (m) => {
    // Friends keys the room by `username` (never shown) and renders the
    // header from `display_name` / `avatar_url`. Account ids are never shown
    // to people, so a missing display name falls back to a neutral label.
    navigate('/friends', { state: { openChat: {
      username:     m.other_user,
      display_name: m.other_display || t('common.member'),
      avatar_url:   m.other_avatar || null,
    } } })
  }

  const respond = async (m, action) => {
    setBusyId(m.id)
    try {
      const r = await api.post(`/api/market/meetup/${encodeURIComponent(m.id)}/respond`, { action })
      if (!r.ok) { say(errText(r, t, 'market.meetups.respondFailed'), 'danger'); return }
      say(action === 'accept' ? t('market.meetups.accepted') : t('market.meetups.declined'), 'success')
      await load()
    } finally { setBusyId(null) }
  }

  // Same endpoint as the chat "+" menu: the server retires the old slot as
  // `superseded` and posts both cards into the chat.
  const submitReschedule = async (atUtc) => {
    const m = reschedule
    const r = await api.post('/api/market/meetup', { listing_id: m.listing_id, at: atUtc, buyer: m.buyer })
    if (!r.ok) { say(errText(r, t, 'market.meetups.proposeFailed'), 'danger'); return false }
    say(t('market.meetups.proposed'), 'success')
    await load()
    return true
  }

  const confirmCancel = async () => {
    const m = cancelTarget
    if (!m) return
    setCancelBusy(true)
    try {
      const r = await api.post(`/api/market/meetup/${encodeURIComponent(m.id)}/cancel`, {})
      if (!r.ok) { say(errText(r, t, 'market.meetups.cancelFailed'), 'danger'); return }
      say(m.status === 'pending' ? t('market.meetups.withdrawn') : t('market.meetups.cancelled'), 'success')
      setCancelTarget(null)
      await load()
    } finally { setCancelBusy(false) }
  }

  if (rows === null) return <div className="py-5 d-flex justify-content-center"><HandLoader /></div>

  const rowProps = { me, onOpenChat: openChat, onReschedule: setReschedule, onCancel: setCancelTarget, onRespond: respond }
  const empty = !groups.upcoming.length && !groups.pending.length && !groups.history.length

  return (
    <section className="meetup-agenda" aria-label={t('market.meetups.aria')}>
      {error && <p className="text-danger small">{error}</p>}
      {empty && !error && (
        <div className="meetup-agenda__empty">
          <i className="fas fa-calendar-check" aria-hidden="true" />
          <p>{t('market.meetups.empty')}</p>
          <p className="meetup-agenda__hint">
            {t('market.meetups.emptyHint1')}<strong>+</strong>{t('market.meetups.emptyHint2')}<strong>{t('market.browse.tabs.meetup')}</strong>{t('market.meetups.emptyHint3')}
          </p>
        </div>
      )}

      {groups.upcoming.length > 0 && (
        <div className="meetup-agenda__group">
          <h2 className="meetup-agenda__h">{t('market.meetups.upcoming')} <span className="meetup-agenda__count tnum">{fmt.number(groups.upcoming.length)}</span></h2>
          <ul className="meetup-agenda__list">
            {groups.upcoming.map(m => <MeetupRow key={m.id} m={m} busy={busyId === m.id} {...rowProps} />)}
          </ul>
        </div>
      )}

      {groups.pending.length > 0 && (
        <div className="meetup-agenda__group">
          <h2 className="meetup-agenda__h">{t('market.meetups.pending')} <span className="meetup-agenda__count tnum">{fmt.number(groups.pending.length)}</span></h2>
          <ul className="meetup-agenda__list">
            {groups.pending.map(m => <MeetupRow key={m.id} m={m} busy={busyId === m.id} {...rowProps} />)}
          </ul>
        </div>
      )}

      {groups.history.length > 0 && (
        <details className="meetup-agenda__group meetup-agenda__history">
          <summary className="meetup-agenda__h">
            {t('market.meetups.history')} <span className="meetup-agenda__count tnum">{fmt.number(groups.history.length)}</span>
            <i className="fas fa-chevron-down meetup-agenda__chev" aria-hidden="true" />
          </summary>
          <div className="d-flex flex-wrap align-items-center gap-2 mb-2">
            {selecting ? (
              <>
                <button type="button" className="btn btn-sm btn-outline-secondary" disabled={deleteBusy}
                        onClick={() => setSelectedIds(groups.history.map(m => m.id))}>{t('common.selectAll')}</button>
                <button type="button" className="btn btn-sm btn-outline-secondary" disabled={deleteBusy}
                        onClick={cancelSelection}>{t('common.cancel')}</button>
                <button type="button" className="btn btn-sm btn-outline-danger" disabled={deleteBusy || !selectedHistory.length}
                        onClick={() => setDeleteTarget(selectedHistory.map(m => m.id))}>
                  {t('market.meetups.deleteSelected', { n: fmt.number(selectedHistory.length) })}
                </button>
              </>
            ) : (
              <button type="button" className="btn btn-sm btn-outline-secondary"
                      onClick={() => setSelecting(true)}>{t('common.select')}</button>
            )}
          </div>
          <ul className="meetup-agenda__list">
            {groups.history.map(m => <MeetupRow key={m.id} m={m} past {...rowProps}
              selecting={selecting} selected={selectedIds.includes(m.id)} onSelect={toggleSelected} busy={deleteBusy} />)}
          </ul>
        </details>
      )}

      {deleteTarget && (
        <ConfirmDialog
          title={t('market.meetups.deleteTitle', { count: deleteTarget.length, n: fmt.number(deleteTarget.length) })}
          message={t('market.meetups.deleteMessage')}
          confirmLabel={t('market.meetups.deleteConfirm')}
          busy={deleteBusy}
          onConfirm={confirmDelete}
          onClose={() => setDeleteTarget(null)}
        />
      )}

      {reschedule && (
        <MeetupTimePicker
          title={t('market.meetups.rescheduleTitle')}
          intro={t('market.meetups.rescheduleIntro', { title: reschedule.listing_title || t('market.meetups.thisListing'), name: reschedule.other_display || t('common.member') })}
          confirmLabel={t('market.meetups.rescheduleConfirm')}
          onSubmit={submitReschedule}
          onClose={() => setReschedule(null)}
        />
      )}

      {cancelTarget && (
        <ConfirmDialog
          title={cancelTarget.status === 'pending' ? t('market.meetups.withdrawTitle') : t('market.meetups.cancelTitle')}
          itemName={`${fmtMeetupAt(cancelTarget.at, fmt)} · ${cancelTarget.listing_title || t('market.meetups.listing')}`}
          message={cancelTarget.status === 'pending'
            ? t('market.meetups.withdrawMessage', { name: cancelTarget.other_display || t('common.member') })
            : t('market.meetups.cancelMessage', { name: cancelTarget.other_display || t('common.member') })}
          confirmLabel={cancelTarget.status === 'pending' ? t('market.meetups.withdraw') : t('market.meetups.cancelConfirm')}
          cancelLabel={t('market.meetups.keep')}
          busy={cancelBusy}
          onConfirm={confirmCancel}
          onClose={() => setCancelTarget(null)}
        />
      )}
    </section>
  )
}
