import React, { useState, useEffect, useCallback, useMemo } from 'react'
import { useNavigate } from 'react-router-dom'
import { api } from '../api'
import HandLoader from '../components/HandLoader'
import { ConfirmDialog } from '../components/Modal'
import MeetupTimePicker, { fmtMeetupAt, meetupStatusLabel, MEETUP_STATUS_TONE } from '../components/MeetupTimePicker'
import { useI18n } from '../i18n'

/**
 * Market → Meetup: my meetup agenda. Every meetup where I am seller or buyer,
 * in three groups: Upcoming (accepted, soonest first), Pending (awaiting an
 * answer, mine or theirs), History (collapsed: past, declined, cancelled,
 * superseded). Row actions call the same endpoints the chat cards use; the
 * server posts the matching [sys:meetup*] card into the chat.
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
  const label = meetupStatusLabel(t, status)
  const tone  = past && (status === 'accepted' || status === 'pending') ? 'badge-pill--muted' : (MEETUP_STATUS_TONE[status] || '')
  return <span className={`badge-pill ${tone}`}>{past && status === 'accepted' ? 'Done' : past && status === 'pending' ? 'Expired' : label}</span>
}

function MeetupRow({ m, me, past, onOpenChat, onReschedule, onCancel, onRespond, busy, selecting, selected, onSelect }) {
  const live = !past && (m.status === 'accepted' || m.status === 'pending')
  const iProposed = m.proposed_by === me
  const canAnswer = live && m.status === 'pending' && !iProposed
  return (
    <li className={`meetup-row${live ? '' : ' is-muted'}`}>
      <div className="meetup-row__main">
        <div className="meetup-row__when">
          {selecting && (
            <label className="d-flex align-items-center gap-2" htmlFor={`meetup-select-${m.id}`}>
              <input id={`meetup-select-${m.id}`} type="checkbox" className="form-check-input m-0"
                     checked={selected} disabled={busy} onChange={() => onSelect(m.id)} />
              <span className="visually-hidden">Select {m.listing_title || 'Listing'} with @{m.other_user} at {fmtMeetupAt(m.at)}</span>
            </label>
          )}
          <i className="fas fa-clock" aria-hidden="true" />
          <time dateTime={m.at}>{fmtMeetupAt(m.at)}</time>
          <span className="meetup-row__tz">Chicago</span>
          <StatusChip status={m.status} past={past} />
        </div>
        <div className="meetup-row__what">
          <span className="meetup-row__title">{m.listing_title || 'Listing removed'}</span>
          <span className="meetup-row__with">with @{m.other_user}</span>
          {m.status === 'pending' && live && (
            <span className="meetup-row__note">{iProposed ? 'Waiting for their answer' : 'Waiting for your answer'}</span>
          )}
        </div>
      </div>
      <div className="meetup-row__actions">
        {canAnswer && (
          <>
            <button type="button" className="btn btn-sm btn-primary" disabled={busy}
                    onClick={() => onRespond(m, 'accept')}>
              <i className="fas fa-check me-1" aria-hidden="true" />Accept
            </button>
            <button type="button" className="btn btn-sm btn-outline-secondary" disabled={busy}
                    onClick={() => onRespond(m, 'decline')}>Decline</button>
          </>
        )}
        <button type="button" className="btn btn-sm btn-outline-secondary" onClick={() => onOpenChat(m)}>
          <i className="fas fa-comment-dots me-1" aria-hidden="true" />Open chat
        </button>
        {m.status === 'accepted' && !past && (
          <a className="btn btn-sm btn-outline-success" href={`/api/market/meetup/${m.id}.ics`} download>
            <i className="fas fa-calendar-plus me-1" aria-hidden="true" />Add to Calendar
          </a>
        )}
        {live && (
          <button type="button" className="btn btn-sm btn-outline-secondary" disabled={busy}
                  onClick={() => onReschedule(m)}>
            <i className="fas fa-clock-rotate-left me-1" aria-hidden="true" />Reschedule
          </button>
        )}
        {live && (m.status === 'accepted' || iProposed) && (
          <button type="button" className="btn btn-sm btn-outline-danger" disabled={busy}
                  onClick={() => onCancel(m)}>
            <i className="fas fa-ban me-1" aria-hidden="true" />{m.status === 'pending' ? 'Withdraw' : 'Cancel'}
          </button>
        )}
      </div>
    </li>
  )
}

export default function MarketMeetups({ user, showToast }) {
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
    else { setRows([]); setError(d.error || 'Could not load meetups.') }
  }, [])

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
      if (!Array.isArray(r.ok)) { say(r.error || 'Could not delete history.', 'danger'); return }
      say(`${r.ok.length} deleted.${r.skipped.length ? ` ${r.skipped.length} skipped (unavailable or no longer history).` : ''}`, r.skipped.length ? 'warning' : 'success')
      setDeleteTarget(null)
      cancelSelection()
      await load()
    } finally { setDeleteBusy(false) }
  }

  const openChat = (m) => {
    const username = m.other_user
    navigate('/friends', { state: { openChat: { username, display_name: username, avatar_url: null } } })
  }

  const respond = async (m, action) => {
    setBusyId(m.id)
    try {
      const r = await api.post(`/api/market/meetup/${encodeURIComponent(m.id)}/respond`, { action })
      if (!r.ok) { say(r.error || 'Could not respond.', 'danger'); return }
      say(action === 'accept' ? 'Meetup accepted.' : 'Meetup declined.', 'success')
      await load()
    } finally { setBusyId(null) }
  }

  // Same endpoint as the chat "+" menu: the server retires the old slot as
  // `superseded` and posts both cards into the chat.
  const submitReschedule = async (atUtc) => {
    const m = reschedule
    const r = await api.post('/api/market/meetup', { listing_id: m.listing_id, at: atUtc, buyer: m.buyer })
    if (!r.ok) { say(r.error || 'Could not propose a new time.', 'danger'); return false }
    say('New time proposed. The other party can accept it in chat.', 'success')
    await load()
    return true
  }

  const confirmCancel = async () => {
    const m = cancelTarget
    if (!m) return
    setCancelBusy(true)
    try {
      const r = await api.post(`/api/market/meetup/${encodeURIComponent(m.id)}/cancel`, {})
      if (!r.ok) { say(r.error || 'Could not cancel.', 'danger'); return }
      say(m.status === 'pending' ? 'Proposal withdrawn.' : 'Meetup cancelled.', 'success')
      setCancelTarget(null)
      await load()
    } finally { setCancelBusy(false) }
  }

  if (rows === null) return <div className="py-5 d-flex justify-content-center"><HandLoader /></div>

  const rowProps = { me, onOpenChat: openChat, onReschedule: setReschedule, onCancel: setCancelTarget, onRespond: respond }
  const empty = !groups.upcoming.length && !groups.pending.length && !groups.history.length

  return (
    <section className="meetup-agenda" aria-label="My meetups">
      {error && <p className="text-danger small">{error}</p>}
      {empty && !error && (
        <div className="meetup-agenda__empty">
          <i className="fas fa-calendar-check" aria-hidden="true" />
          <p>No meetups yet.</p>
          <p className="meetup-agenda__hint">Propose one from a listing chat: open the chat, tap <strong>+</strong>, then <strong>Meetup</strong>.</p>
        </div>
      )}

      {groups.upcoming.length > 0 && (
        <div className="meetup-agenda__group">
          <h2 className="meetup-agenda__h">Upcoming <span className="meetup-agenda__count tnum">{groups.upcoming.length}</span></h2>
          <ul className="meetup-agenda__list">
            {groups.upcoming.map(m => <MeetupRow key={m.id} m={m} busy={busyId === m.id} {...rowProps} />)}
          </ul>
        </div>
      )}

      {groups.pending.length > 0 && (
        <div className="meetup-agenda__group">
          <h2 className="meetup-agenda__h">Pending <span className="meetup-agenda__count tnum">{groups.pending.length}</span></h2>
          <ul className="meetup-agenda__list">
            {groups.pending.map(m => <MeetupRow key={m.id} m={m} busy={busyId === m.id} {...rowProps} />)}
          </ul>
        </div>
      )}

      {groups.history.length > 0 && (
        <details className="meetup-agenda__group meetup-agenda__history">
          <summary className="meetup-agenda__h">
            History <span className="meetup-agenda__count tnum">{groups.history.length}</span>
            <i className="fas fa-chevron-down meetup-agenda__chev" aria-hidden="true" />
          </summary>
          <div className="d-flex flex-wrap align-items-center gap-2 mb-2">
            {selecting ? (
              <>
                <button type="button" className="btn btn-sm btn-outline-secondary" disabled={deleteBusy}
                        onClick={() => setSelectedIds(groups.history.map(m => m.id))}>Select all</button>
                <button type="button" className="btn btn-sm btn-outline-secondary" disabled={deleteBusy}
                        onClick={cancelSelection}>Cancel</button>
                <button type="button" className="btn btn-sm btn-outline-danger" disabled={deleteBusy || !selectedHistory.length}
                        onClick={() => setDeleteTarget(selectedHistory.map(m => m.id))}>
                  Delete selected ({selectedHistory.length})
                </button>
              </>
            ) : (
              <button type="button" className="btn btn-sm btn-outline-secondary"
                      onClick={() => setSelecting(true)}>Select</button>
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
          title={`Delete ${deleteTarget.length} history meetup${deleteTarget.length === 1 ? '' : 's'}?`}
          message="This permanently removes these meetup records for both participants. Chat messages stay. This cannot be undone."
          confirmLabel="Delete selected"
          busy={deleteBusy}
          onConfirm={confirmDelete}
          onClose={() => setDeleteTarget(null)}
        />
      )}

      {reschedule && (
        <MeetupTimePicker
          title="Propose a new time"
          intro={`New time for “${reschedule.listing_title || 'this listing'}” with @${reschedule.other_user}. The current slot is replaced once you send; they accept the new one in chat.`}
          confirmLabel="Propose new time"
          onSubmit={submitReschedule}
          onClose={() => setReschedule(null)}
        />
      )}

      {cancelTarget && (
        <ConfirmDialog
          title={cancelTarget.status === 'pending' ? 'Withdraw this proposal?' : 'Cancel this meetup?'}
          itemName={`${fmtMeetupAt(cancelTarget.at)} · ${cancelTarget.listing_title || 'Listing'}`}
          message={cancelTarget.status === 'pending'
            ? `@${cancelTarget.other_user} will see the proposal as withdrawn.`
            : `@${cancelTarget.other_user} will see it as cancelled and the reminder will not fire. You can propose a new time afterwards.`}
          confirmLabel={cancelTarget.status === 'pending' ? 'Withdraw' : 'Cancel meetup'}
          cancelLabel="Keep"
          busy={cancelBusy}
          onConfirm={confirmCancel}
          onClose={() => setCancelTarget(null)}
        />
      )}
    </section>
  )
}
