import React, { useState, useEffect, useRef } from 'react'
import { api } from '../api'
import { useAuth } from '../App'
import { useI18n } from '../i18n'
import { memberRows, isInUse } from '../lib/billMembers'
import { isImeEnter } from '../lib/enterSubmit'
import BillMembersTable from './BillMembersTable'
import InviteFriends from './InviteFriends'

/* Who is on a bill. Shared by Bill Split and the travel planner, whose trips
   each have a bill: same table, same routes, same rules. */

// ── Friend picker ─────────────────────────────────────────────────────────────
/* Adding friends does two things the manual name input cannot: it links real
   accounts, and it hands those accounts access to the ledger. Several can go
   in at once, and one who cannot be added does not hold up the rest. The list
   shows my remark for the friend, else their display name (a username is a
   login, not a label), and a blank display name reads as a neutral "member". */
function FriendPicker({ bill, busy, setBusy, onRefresh, onClose, showToast }) {
  const { t } = useI18n()
  const [friends, setFriends]   = useState([])
  const [selected, setSelected] = useState([])       // usernames, in the order picked
  const [state, setState]       = useState('loading')   // loading | ready | error
  const [refused, setRefused]   = useState([])       // one sentence per reason
  const refusedRef = useRef(null)

  // The Add button is disabled again after a partial add, so focus moves on.
  useEffect(() => { if (refused.length) refusedRef.current?.focus() }, [refused])

  /* Mounted only while open, so every open reads the list again: a friendship
     made in another tab should show up. */
  useEffect(() => {
    let cancelled = false
    api.get('/api/friends/list').then(d => {
      if (cancelled) return
      if (d.ok) { setFriends(d.friends || []); setState('ready') }
      else setState('error')
    })
    return () => { cancelled = true }
  }, [])

  /* Someone with a name on the ledger is not an option. Whoever joined from a
     link is on the list but has no name to split on yet: they are offered
     here, friend or not. */
  const accounts = memberRows(bill).filter(r => r.kind === 'account')
  const onLedger = new Set(accounts.map(r => r.username))
  const eligible = [...accounts.filter(r => !r.participant_name),
    ...friends.filter(f => !onLedger.has(f.username))]
  const chosen = eligible.filter(f => selected.includes(f.username))

  /* `display_name_raw` is the stored name, blank included; `display_name`
     still carries the server's legacy username fallback, so reading it would
     label this row with a login. `??` keeps a tab served by an older build
     working. */
  const labelOf = (f) => (friends.find(x => x.username === f?.username)?.remark || (f?.display_name_raw ?? f?.display_name) || '').trim() || t('common.member')

  function toggle(username) {
    setRefused([])
    setSelected(prev => prev.includes(username)
      ? prev.filter(u => u !== username) : [...prev, username])
  }

  async function add() {
    if (!chosen.length || busy) return
    setBusy(true)
    setRefused([])
    const d = await api.post(`/api/bill/bills/${bill.id}/participants/friend`,
      { usernames: chosen.map(f => f.username) })
    setBusy(false)
    if (!d.ok) { showToast(t('bill.members.friendFailed'), 'danger'); return }

    const added = d.added || []
    const failed = d.failed || []
    if (added.length) {
      onRefresh()
      showToast(added.length === 1
        ? t('bill.members.friendAdded', { name: added[0].participant })
        : t('bill.members.friendsAdded', { n: added.length }))
    }
    if (!failed.length) { onClose(); return }
    /* Whoever was left out is named here, and stays named until the next
       try: a toast is gone before a list of people has been read. */
    const names = (nameTaken) => failed.filter(f => (f.code === 'PARTICIPANT_NAME_TAKEN') === nameTaken)
      .map(f => labelOf(chosen.find(p => p.username === f.username)))
      .join(t('common.listSep'))
    setSelected([])
    setRefused([
      names(true) && t('bill.members.friendNameTaken', { names: names(true) }),
      names(false) && t('bill.members.friendNotFriend', { names: names(false) }),
    ].filter(Boolean))
  }

  return (
    <div className="bill-friends__panel" id="bill-friends-panel">
      {state === 'loading' && (
        <p className="bill-friends__msg" role="status">{t('bill.members.friendsLoading')}</p>
      )}
      {state === 'error' && (
        <p className="bill-friends__msg" role="alert">{t('bill.members.friendsError')}</p>
      )}
      {state === 'ready' && eligible.length === 0 && (
        <p className="bill-friends__msg" role="status">{t('bill.members.friendsEmpty')}</p>
      )}
      {state === 'ready' && eligible.length > 0 && (
        <fieldset className="bill-friends__pick" disabled={busy}>
          <legend className="bill-friends__legend">{t('bill.members.pickFriends')}</legend>
          <ul className="bill-friends__list">
            {eligible.map(f => (
              <li key={f.username}>
                <label className="bill-friends__row">
                  <input type="checkbox" checked={selected.includes(f.username)}
                    onChange={() => toggle(f.username)} />
                  <img className="bill-friends__avatar" src={f.avatar_url || '/avatars/fox.svg'} alt="" />
                  <span className="bill-friends__name">{labelOf(f)}</span>
                </label>
              </li>
            ))}
          </ul>
        </fieldset>
      )}
      {refused.length > 0 && (
        <div className="bill-friends__refused" role="alert" tabIndex={-1} ref={refusedRef}>
          {refused.map(line => <p key={line}>{line}</p>)}
        </div>
      )}
      <p className="bill-friends__hint">{t('bill.members.friendHint')}</p>
      <div className="bill-friends__actions">
        <button type="button" className="btn btn-outline-secondary" disabled={busy} onClick={onClose}>
          {t('common.cancel')}
        </button>
        <button type="button" className="btn btn-primary" disabled={!chosen.length || busy} onClick={add}>
          {chosen.length
            ? t('bill.members.addSelected', { n: chosen.length })
            : t('bill.members.add')}
        </button>
      </div>
    </div>
  )
}

// ── Members panel ─────────────────────────────────────────────────────────────
/* One section for everyone on the bill: the two ways to add somebody, then
   the table of who is already here. There is no second list of "who can open
   this" above it — that was the same people said twice, in a different
   vocabulary, and nobody could tell the two apart. The Type column answers it
   instead, row by row. */
export default function BillMembersPanel({ bill, onRefresh, showToast }) {
  const { t } = useI18n()
  const { user } = useAuth()
  const [name, setName] = useState('')
  const [loading, setLoading] = useState(false)
  const [picking, setPicking] = useState(false)
  const [linking, setLinking] = useState(false)   // friends are being added
  const pickRef = useRef(null)
  const wasPicking = useRef(false)
  // Closing the picker removes the focused button; go back to what opened it.
  useEffect(() => {
    if (wasPicking.current && !picking) pickRef.current?.focus()
    wasPicking.current = picking
  }, [picking])
  const rows = memberRows(bill)
  const closed = !!bill.closed_at

  async function add() {
    const n = name.trim()
    if (!n || loading) return
    if (rows.some(r => [r.display_name, r.participant_name]
      .some(v => v?.toLowerCase() === n.toLowerCase()))) {
      showToast(t('bill.members.nameTaken'), 'danger')
      return
    }
    setLoading(true)
    const d = await api.post(`/api/bill/bills/${bill.id}/participants`, { name: n })
    setLoading(false)
    if (!d.ok) { showToast(t('bill.members.addFailed'), 'danger'); return }
    setName('')
    onRefresh()
    showToast(t('bill.members.guestAdded', { name: n }))
  }

  /* A rename is not a label change: the expenses and the settlement split on
     this name, so the server moves them in one transaction. The page only
     reports what happened. */
  async function rename(row, next) {
    const d = await api.patch(
      `/api/bill/bills/${bill.id}/participants/${encodeURIComponent(row.participant_name)}`,
      { name: next })
    if (d.ok) {
      onRefresh()
      showToast(t('bill.members.renamed', { name: row.display_name, next }))
      return true
    }
    showToast(t(d.code === 'PARTICIPANT_NAME_TAKEN' ? 'bill.members.nameTaken'
      : d.code === 'ACCOUNT_NAME_READONLY' ? 'bill.members.accountReadonly'
      : d.code === 'NOT_BILL_OWNER' ? 'bill.members.notOwner'
      : 'bill.members.renameFailed'), 'danger')
    return false
  }

  /* An account row is removed by its username and a guest row by its ledger
     name. The two are different keys on purpose: a share-link account and a
     hand-typed guest can render as the same string, and a name alone cannot
     say which of them this row is. */
  async function remove(row) {
    const question = row.kind === 'account'
      ? t(row.username === user?.username ? 'bill.members.leaveConfirm'
                                          : 'bill.members.removeAccountConfirm',
        { name: row.display_name })
      : t('bill.members.removeGuestConfirm', { name: row.display_name })
    if (!window.confirm(question)) return
    const path = row.kind === 'account'
      ? `/api/bill/bills/${bill.id}/members/${encodeURIComponent(row.username)}`
      : `/api/bill/bills/${bill.id}/participants/${encodeURIComponent(row.participant_name)}`
    const d = await api.delete(path)
    if (d.ok) {
      onRefresh()
      showToast(t('bill.members.removed', { name: row.display_name }))
      return
    }
    showToast(t(d.code === 'PARTICIPANT_IN_USE' ? 'bill.members.inUse'
      : d.code === 'MEMBER_IS_OWNER' ? 'bill.members.ownerLocked'
      : d.code === 'ACCOUNT_DELETE_BY_USERNAME' ? 'bill.members.accountByUsername'
      : d.code === 'NOT_BILL_OWNER' ? 'bill.members.notOwner'
      : 'bill.members.removeFailed', { name: row.display_name }), 'danger')
  }

  return (
    <div className="bill-members">
      <div className="bill-members__head">
        <h6 className="bill-members__heading">
          {t('bill.members.heading', { n: rows.length })}
        </h6>
        {!closed && rows.some(r => r.username === user?.username) && (
          <InviteFriends className="btn btn-outline-primary" url={`/api/bill/bills/${bill.id}/invites`}
            people={rows.filter(r => r.kind === 'account').map(r => r.username)} />
        )}
      </div>
      {closed ? (
        <div className="alert alert-secondary py-2 small mb-3">{t('bill.members.closedNotice')}</div>
      ) : (
        <div className="bill-members__add">
          <input className="form-control" placeholder={t('bill.members.addPlaceholder')}
            aria-label={t('bill.members.addPlaceholder')}
            value={name} onChange={e => setName(e.target.value)}
            onKeyDown={e => { if (e.key === 'Enter' && !isImeEnter(e)) add() }} />
          <button type="button" className="btn btn-primary" onClick={add} disabled={loading}>
            <i className="fas fa-plus" aria-hidden="true" />{t('bill.members.addName')}
          </button>
          <button type="button" className="btn btn-outline-primary" ref={pickRef}
            aria-expanded={picking} aria-controls="bill-friends-panel" disabled={linking}
            onClick={() => setPicking(o => !o)}>
            <i className="fas fa-user-group" aria-hidden="true" />{t('bill.members.fromFriends')}
          </button>
          {picking && (
            <FriendPicker bill={bill} busy={linking} setBusy={setLinking}
              onRefresh={onRefresh} showToast={showToast} onClose={() => setPicking(false)} />
          )}
        </div>
      )}
      <BillMembersTable rows={rows} closed={closed}
        viewer={user?.username} createdBy={bill.created_by}
        inUse={(participantName) => isInUse(bill, participantName)}
        onRename={rename} onDelete={remove} />
    </div>
  )
}
