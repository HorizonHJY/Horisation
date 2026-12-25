import React, { useState, useEffect, useCallback, useMemo, useRef } from 'react'
import { PageIcon } from '../components/PageShell'
import { pageIcon } from '../nav'
import { api } from '../api'
import { roundCents } from '../lib/roundCents'
import { RANGES, groupKey, inRange } from '../lib/billGroups'
import { isImeEnter } from '../lib/enterSubmit'
import ExpenseForm from '../components/ExpenseForm'
import BillMembersTable from '../components/BillMembersTable'
import ExpenseDateGroups from '../components/ExpenseDateGroups'
import ExpensePie from '../components/ExpensePie'
import SettlementList from '../components/SettlementList'
import Modal from '../components/Modal'
import { memberRows, isInUse } from '../lib/billMembers'
import { useAuth } from '../App'
import { useI18n } from '../i18n'

/* A date-only string is noon UTC, not midnight, so the local calendar day is
   the same day everywhere. */
const dayISO = (s) => (/^\d{4}-\d{2}-\d{2}$/.test(s || '') ? `${s}T12:00:00Z` : s)

// ── Settlement algorithm ──────────────────────────────────────────────────────
function calcSettlement(participants, expenses) {
  // Derive actual participants from expenses (whoever paid or was split among)
  const actualSet = new Set()
  expenses.forEach(({ paidBy, splitAmong }) => {
    if (paidBy) actualSet.add(paidBy)
    splitAmong.forEach(p => actualSet.add(p))
  })
  // Only compute for participants who actually appear in expenses
  const active = participants.filter(p => actualSet.has(p))
  const net = {}
  active.forEach(p => (net[p] = 0))
  expenses.forEach(({ paidBy, amount, splitAmong }) => {
    const amt = parseFloat(amount) || 0
    const among = splitAmong.filter(p => active.includes(p))
    if (!among.length) return
    const share = amt / among.length
    if (paidBy in net) net[paidBy] += amt
    among.forEach(p => { net[p] = (net[p] || 0) - share })
  })
  const creditors = []
  const debtors   = []
  Object.entries(net).forEach(([name, bal]) => {
    const b = roundCents(bal)
    if (b > 0)  creditors.push({ name, bal: b })
    if (b < 0) debtors.push({ name, bal: b })
  })
  creditors.sort((a, b) => b.bal - a.bal)
  debtors.sort((a, b) => a.bal - b.bal)
  const txns = []
  let ci = 0, di = 0
  while (ci < creditors.length && di < debtors.length) {
    const c = creditors[ci], d = debtors[di]
    const transfer = Math.min(c.bal, -d.bal)
    txns.push({ from: d.name, to: c.name, amount: roundCents(transfer) })
    c.bal = roundCents(c.bal - transfer); d.bal = roundCents(d.bal + transfer)
    if (Math.abs(c.bal) < 0.01) ci++
    if (Math.abs(d.bal) < 0.01) di++
  }
  return txns
}

// ── Helpers ───────────────────────────────────────────────────────────────────
function Toast({ msg, type }) {
  if (!msg) return null
  return (
    <div className={`alert alert-${type} position-fixed end-0 m-3 shadow`}
      style={{ top: 'calc(60px + env(safe-area-inset-top, 0px))', zIndex: 9999, minWidth: 220, maxWidth: 'calc(100vw - 2rem)', overflowWrap: 'anywhere', fontSize: '.875rem' }}>
      {msg}
    </div>
  )
}

function CurrencyBadge({ amount, positive }) {
  return (
    <span style={{ fontFamily: 'monospace', color: positive ? '#10b981' : '#ef4444', fontWeight: 700 }}>
      {positive ? '+' : ''}{roundCents(amount).toFixed(2)}
    </span>
  )
}

// ── Friend picker ─────────────────────────────────────────────────────────────
/* Adding friends does two things the manual name input cannot: it links real
   accounts, and it hands those accounts access to the ledger. Several can go
   in at once, and one who cannot be added does not hold up the rest. The list
   shows the friend's display name only — a username is a login, not
   a label — and a blank display name reads as a neutral "member". */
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

  // Someone already on the ledger is not an option; the member list is the
  // one that says who has access, so it is what we filter on.
  const linked = new Set((bill.members || []).map(m => m.username))
  const eligible = friends.filter(f => !linked.has(f.username))
  const chosen = eligible.filter(f => selected.includes(f.username))

  /* `display_name_raw` is the stored name, blank included; `display_name`
     still carries the server's legacy username fallback, so reading it would
     label this row with a login. `??` keeps a tab served by an older build
     working. */
  const labelOf = (f) => ((f?.display_name_raw ?? f?.display_name) || '').trim() || t('common.member')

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
function MembersPanel({ bill, onRefresh, showToast }) {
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

// ── Expenses panel ────────────────────────────────────────────────────────────
/* `range` only decides which rows the list shows. The total, the charts and
   the settlement always read bill.expenses, never `shown`. */
function ExpensesPanel({ bill, onRefresh, range, setRange, toggled, setToggled }) {
  const { t, fmt } = useI18n()
  const [adding, setAdding] = useState(false)
  const [editing, setEditing] = useState(null)

  // A saved entry must be visible: unfold its month, and show All if the filter would hide it.
  const reveal = (payload) => {
    if (!inRange(payload, range)) setRange('all')
    setToggled(prev => ({ ...prev, [groupKey(payload, 'month')]: true }))
  }

  async function deleteExpense(id) {
    await api.delete(`/api/bill/bills/${bill.id}/expenses/${id}`)
    onRefresh()
  }

  const total = bill.expenses.reduce((s, e) => s + (parseFloat(e.amount) || 0), 0)
  const shown = useMemo(() => bill.expenses.filter(e => inRange(e, range)), [bill.expenses, range])

  return (
    <div>
      <div className="exp-pies">
        <ExpensePie expenses={bill.expenses} by="category" title={t('bill.pie.byCategory')} />
        <ExpensePie expenses={bill.expenses} by="paidBy" title={t('bill.pie.byPayer')} />
      </div>
      {bill.closed_at && (
        <div className="alert alert-secondary py-2 small mb-3">
          <i className="fas fa-lock me-1" />{t('bill.expenses.closedOn', { date: fmt.date(bill.closed_at) })}
        </div>
      )}
      {bill.participants.length < 2 && (
        <div className="alert alert-warning py-2 small mb-3">{t('bill.expenses.needTwo')}</div>
      )}
      <div className="d-flex justify-content-between align-items-center mb-3">
        <span className="text-muted small exp-total">
          {t('bill.expenses.countTotal', {
            items: t('bill.items', { count: bill.expenses.length, n: bill.expenses.length }),
            total: fmt.money(total),
          })}
        </span>
        {!bill.closed_at && bill.participants.length >= 2 && !adding && (
          <button className="btn btn-sm btn-primary" onClick={() => { setEditing(null); setAdding(true) }}>
            <i className="fas fa-plus me-1" />{t('bill.expenses.add')}
          </button>
        )}
      </div>
      {adding && (
        <ExpenseForm participants={bill.participants}
          onSubmit={async (payload) => {
            const d = await api.post(`/api/bill/bills/${bill.id}/expenses`, payload)
            if (d.ok) { setAdding(false); reveal(payload); onRefresh() }
            return d
          }}
          onCancel={() => setAdding(false)} />
      )}
      {editing && (
        <ExpenseForm key={editing.id} participants={bill.participants} expense={editing}
          onSubmit={async (payload) => {
            const d = await api.put(`/api/bill/bills/${bill.id}/expenses/${editing.id}`, payload)
            if (d.ok) { setEditing(null); reveal(payload); onRefresh() }
            return d
          }}
          onCancel={() => setEditing(null)} />
      )}
      {bill.expenses.length > 0 && (
        <div className="exp-range">
          <div className="cat-chips" role="group" aria-label={t('bill.expenses.rangeLabel')}>
            {RANGES.map(r => (
              <button key={r} type="button" className={`cat-chip${range === r ? ' is-on' : ''}`}
                aria-pressed={range === r} onClick={() => setRange(r)}>
                {t(`bill.expenses.range.${r}`)}
              </button>
            ))}
          </div>
          {/* Always mounted: a live region is only read out when its text changes. */}
          <p className="exp-range__hint" role="status">
            {range !== 'all' && t('bill.expenses.rangeHint', { shown: shown.length, n: bill.expenses.length })}
          </p>
        </div>
      )}
      {bill.expenses.length === 0 ? (
        <p className="text-muted small">{t('bill.expenses.empty')}</p>
      ) : shown.length === 0 ? (
        <div className="exp-range__empty">
          <p>{t('bill.expenses.rangeEmpty')}</p>
          <button type="button" className="btn btn-sm btn-outline-secondary" onClick={() => setRange('all')}>
            {t('bill.expenses.showAll')}
          </button>
        </div>
      ) : (
        <ExpenseDateGroups by="month" toggled={toggled} setToggled={setToggled} expenses={shown} renderRow={e => {
            const share = roundCents(parseFloat(e.amount) / (e.splitAmong.length || 1)).toFixed(2)
            return (
              <div key={e.id} className="card border-0 shadow-sm" style={{ borderRadius: 10 }}>
                <div className="card-body py-2 px-3 d-flex align-items-start gap-3">
                  <div style={{ flex: 1 }}>
                    <strong style={{ fontSize: '.9rem' }}>{e.desc}</strong>
                    <div className="text-muted small mt-1">
                      {e.spentAt && <span className="me-2"><i className="fas fa-calendar me-1" />{fmt.date(dayISO(e.spentAt))}</span>}
                      <span className="me-2"><i className="fas fa-user me-1" />{t('bill.expenses.paidBy', { name: e.paidBy })}</span>
                      <span><i className="fas fa-users me-1" />{t('bill.expenses.splitAmong', {
                        names: e.splitAmong.join(t('common.listSep')),
                        each: fmt.money(share),
                      })}</span>
                    </div>
                  </div>
                  <div className="d-flex flex-column align-items-end">
                    <strong style={{ fontSize: '1rem', color: '#3b82f6' }}>{fmt.money(parseFloat(e.amount))}</strong>
                    {!bill.closed_at && (
                      <div className="d-flex align-items-center gap-2">
                        <button className="btn btn-link btn-sm p-0 text-secondary" style={{ fontSize: '.75rem' }}
                          onClick={() => { setAdding(false); setEditing(e) }} aria-label={t('bill.expenses.editOne')}>
                          <i className="fas fa-pen" />
                        </button>
                        <button className="btn btn-link btn-sm p-0 text-danger" style={{ fontSize: '.75rem' }}
                          onClick={() => deleteExpense(e.id)} aria-label={t('bill.expenses.deleteOne')}>
                          <i className="fas fa-trash" />
                        </button>
                      </div>
                    )}
                  </div>
                </div>
              </div>
            )
        }} />
      )}
    </div>
  )
}

// ── Per-person breakdown ──────────────────────────────────────────────────────
/* A balance is one number with two parts behind it: what this person paid and
   what their share of the expenses comes to. Clicking a balance shows both,
   expense by expense, so the number stops being a mystery. */
function personBreakdown(bill, name) {
  let paid = 0
  let share = 0
  const rows = []
  for (const e of bill.expenses || []) {
    const amt = parseFloat(e.amount) || 0
    const among = e.splitAmong || []
    const isPayer = e.paidBy === name
    const inSplit = among.includes(name)
    if (!isPayer && !inSplit) continue
    const each = inSplit && among.length ? amt / among.length : 0
    if (isPayer) paid += amt
    if (inSplit) share += each
    rows.push({
      id: e.id, desc: e.desc, spentAt: e.spentAt, category: e.category,
      amount: amt, isPayer, inSplit, each,
    })
  }
  return { paid: roundCents(paid), share: roundCents(share), net: roundCents(paid - share), rows }
}

function BalanceDetail({ bill, name, onClose }) {
  const { t, fmt } = useI18n()
  if (!name) return null
  const { paid, share, net, rows } = personBreakdown(bill, name)
  const heading = t('bill.balance.title', { name })
  return (
    <Modal onClose={onClose} title={heading}>
      {({ titleId }) => <>
      <div className="modal-header">
        <h2 id={titleId} className="modal-title fs-5">{heading}</h2>
        <button type="button" className="btn ms-auto" onClick={onClose} aria-label={t('common.close')}>×</button>
      </div>
      <div className="modal-body bal-detail" style={{ maxHeight: '80vh', overflowY: 'auto' }}>
        <div className="bal-detail__sum">
          <div><span>{t('bill.balance.paid')}</span><strong>{fmt.money(paid)}</strong></div>
          <div><span>{t('bill.balance.share')}</span><strong>−{fmt.money(share)}</strong></div>
          <div className={net >= 0 ? 'is-credit' : 'is-debt'}>
            <span>{t(net >= 0 ? 'bill.settle.owed' : 'bill.settle.owes')}</span>
            <strong>{fmt.money(Math.abs(net))}</strong>
          </div>
        </div>
        <p className="bal-detail__note">{t('bill.balance.note')}</p>
        {rows.length === 0 ? (
          <p className="text-muted small mb-0">{t('bill.balance.empty')}</p>
        ) : (
          <div className="bal-detail__rows">
            {rows.map(r => (
              <div key={r.id} className="bal-detail__row">
                <div className="bal-detail__main">
                  <span className="bal-detail__desc">{r.desc}</span>
                  {r.spentAt && <span className="bal-detail__date">{fmt.date(dayISO(r.spentAt))}</span>}
                </div>
                <div className="bal-detail__nums">
                  {r.isPayer && <span className="is-pay">{t('bill.balance.paidRow', { amount: fmt.money(roundCents(r.amount)) })}</span>}
                  {r.inSplit && <span className="is-share">{t('bill.balance.shareRow', { amount: fmt.money(roundCents(r.each)) })}</span>}
                </div>
              </div>
            ))}
          </div>
        )}
      </div>
      </>}
    </Modal>
  )
}

// ── Settlement panel ──────────────────────────────────────────────────────────
function SettlementPanel({ bill, onRefresh, showToast }) {
  const { t } = useI18n()
  const [showAll, setShowAll] = useState(false)
  const [detailName, setDetailName] = useState(null)

  if (bill.expenses.length === 0) {
    return <p className="text-muted small">{t('bill.settle.needExpenses')}</p>
  }
  const txns = calcSettlement(bill.participants, bill.expenses)
  // Derive actual participants the same way as calcSettlement
  const actualSet = new Set()
  bill.expenses.forEach(({ paidBy, splitAmong }) => {
    if (paidBy) actualSet.add(paidBy)
    splitAmong.forEach(p => actualSet.add(p))
  })
  const displayParticipants = showAll ? bill.participants : bill.participants.filter(p => actualSet.has(p))

  return (
    <div>
      <div className="d-flex align-items-center justify-content-between mb-2">
        <h6 className="fw-semibold mb-0" style={{ fontSize: '.85rem', color: '#64748b', textTransform: 'uppercase', letterSpacing: '.06em' }}>
          {t('bill.settle.balancesHeading')}
        </h6>
        <label className="small d-flex align-items-center gap-1" style={{ cursor: 'pointer', color: '#64748b' }}>
          <input type="checkbox" checked={showAll} onChange={() => setShowAll(!showAll)} />
          {t('bill.settle.showAll')}
        </label>
      </div>
      <p className="text-muted small mb-2" style={{ marginTop: -2 }}>
        {t('bill.settle.balanceHint')}
      </p>
      <div className="d-flex flex-wrap gap-2 mb-4">
        {displayParticipants.map(p => {
          const { net: bal } = personBreakdown(bill, p)
          const isInactive = !actualSet.has(p)
          return (
            <button key={p} type="button" className="card border-0 shadow-sm text-center bal-card"
              onClick={() => setDetailName(p)}
              aria-label={t('bill.settle.cardAria', { name: p })}
              style={{ borderRadius: 10, minWidth: 100, padding: '8px 14px', opacity: isInactive ? 0.4 : 1 }}>
              <div style={{ fontSize: '.8rem', color: '#64748b' }}>{p}</div>
              <CurrencyBadge amount={Math.abs(bal)} positive={bal >= 0} />
              <div style={{ fontSize: '.7rem', color: '#94a3b8' }}>
                {t(isInactive
                  ? 'bill.settle.notInvolved'
                  : Math.abs(bal) < 0.01 ? 'bill.settle.even'
                  : bal > 0 ? 'bill.settle.owed' : 'bill.settle.owes')}
              </div>
            </button>
          )
        })}
      </div>
      <h6 className="fw-semibold mb-2" style={{ fontSize: '.85rem', color: '#64748b', textTransform: 'uppercase', letterSpacing: '.06em' }}>
        {t('bill.settle.planHeading', { count: txns.length, n: txns.length })}
      </h6>
      {txns.length === 0 && (
        <div className="alert alert-success py-2 small">
          <i className="fas fa-check-circle me-1" />{t('bill.settle.allEven')}
        </div>
      )}
      <SettlementList bill={bill} base={`/api/bill/bills/${bill.id}`}
        onChanged={onRefresh} showToast={showToast} />
      <BalanceDetail bill={bill} name={detailName} onClose={() => setDetailName(null)} />
    </div>
  )
}

// ── Main page ─────────────────────────────────────────────────────────────────
export default function BillSplit() {
  const { t, fmt } = useI18n()
  const [bills, setBills]         = useState([])
  const [selectedId, setSelected] = useState(null)
  const [bill, setBill]           = useState(null)
  const [tab, setTab]             = useState('expenses')
  const [range, setRange]         = useState('all')   // expense list filter, per opened bill
  const [toggled, setToggled]     = useState({})      // months folded or unfolded by hand, per opened bill
  const [newName, setNewName]     = useState('')
  const [joinCode, setJoinCode]   = useState('')
  const [creating, setCreating]   = useState(false)
  const [joining, setJoining]     = useState(false)
  const [loading, setLoading]     = useState(false)
  const [toast, setToast]         = useState(null)
  const [copied, setCopied]       = useState(false)
  const [editingName, setEditingName] = useState(false)
  const [editNameVal, setEditNameVal] = useState('')

  const showToast = useCallback((msg, type = 'success') => {
    setToast({ msg, type })
    setTimeout(() => setToast(null), 2500)
  }, [])

  const loadMyBills = useCallback(async () => {
    const d = await api.get('/api/bill/my')
    if (d.ok) setBills(d.bills)
  }, [])

  const loadBill = useCallback(async (id) => {
    const d = await api.get(`/api/bill/bills/${id}`)
    if (d.ok) setBill(d.bill)
  }, [])

  useEffect(() => { loadMyBills() }, [loadMyBills])
  useEffect(() => { setRange('all'); setToggled({}) }, [selectedId])
  useEffect(() => {
    if (selectedId) loadBill(selectedId)
    else setBill(null)
  }, [selectedId, loadBill])

  async function createBill() {
    const name = newName.trim()
    if (!name) return
    setLoading(true)
    const d = await api.post('/api/bill/bills', { name })
    setLoading(false)
    if (d.ok) {
      await loadMyBills()
      setSelected(d.bill.id)
      setBill(d.bill)
      setNewName('')
      setCreating(false)
      setTab('participants')
      showToast(t('bill.list.created', { name }))
    }
  }

  async function joinBill() {
    const code = joinCode.trim().toUpperCase()
    if (!code) return
    setLoading(true)
    const d = await api.get(`/api/bill/bills/${code}`)
    setLoading(false)
    if (d.ok) {
      setSelected(d.bill.id)
      setBill(d.bill)
      setJoinCode('')
      setJoining(false)
      setTab('expenses')
    } else {
      showToast(t('bill.list.notFoundCode'), 'danger')
    }
  }

  async function deleteBill(id) {
    if (!window.confirm(t('bill.list.deleteConfirm'))) return
    await api.delete(`/api/bill/bills/${id}`)
    await loadMyBills()
    if (selectedId === id) setSelected(null)
  }

  function copyCode(id) {
    const url = window.location.origin + '/bill-split?join=' + id
    navigator.clipboard.writeText(url).then(() => {
      setCopied(true)
      setTimeout(() => setCopied(false), 2000)
    })
  }

  // Auto-load if URL contains ?join=CODE
  useEffect(() => {
    const code = new URLSearchParams(window.location.search).get('join')
    if (code) {
      const upper = code.toUpperCase()
      window.history.replaceState({}, '', window.location.pathname)
      // Opening a share link joins the bill, so it also lands in my own list.
      api.post(`/api/bill/bills/${upper}/join`, {}).then(d => {
        if (d.ok) {
          setSelected(d.bill.id); setBill(d.bill); setTab('expenses')
          loadMyBills()
          showToast(t('bill.list.joined'), 'success')
        } else {
          showToast(t('bill.list.notFoundLink'), 'danger')
        }
      })
    }
  }, []) // eslint-disable-line react-hooks/exhaustive-deps

  async function saveName() {
    const name = editNameVal.trim()
    if (!name) { setEditingName(false); return }
    const d = await api.put(`/api/bill/bills/${bill.id}`, { name })
    if (d.ok) {
      setBill(b => ({ ...b, name }))
    } else {
      showToast(d.error || t('bill.detail.renameFailed'), 'danger')
    }
    setEditingName(false)
  }

  // ── Bill list view ──────────────────────────────────────────────────────────
  if (!selectedId || !bill) {
    return (
      <div className="page-shell page-shell--narrow" style={{ '--page-body-max': '640px' }}>
        <Toast {...(toast || { msg: null, type: 'success' })} />

        <div className="page-head">
          <h1 className="page-title"><PageIcon icon={pageIcon('/bill-split')} /><span>{t('nav.billSplit')}</span></h1>
          <div className="page-head__actions">
            <button className="btn btn-outline-secondary btn-sm" onClick={() => setJoining(j => !j)}>
              <i className="fas fa-link me-1" />{t('bill.list.enterCode')}
            </button>
            <button className="btn btn-primary btn-sm" onClick={() => setCreating(c => !c)}>
              <i className="fas fa-plus me-1" />{t('bill.list.newBill')}
            </button>
          </div>
        </div>

        {joining && (
          <div className="card border-0 shadow-sm mb-3" style={{ borderRadius: 12 }}>
            <div className="card-body d-flex gap-2 align-items-center">
              <input className="form-control form-control-sm" placeholder={t('bill.list.codePlaceholder')}
                value={joinCode} onChange={e => setJoinCode(e.target.value.toUpperCase())}
                onKeyDown={e => e.key === 'Enter' && joinBill()}
                style={{ maxWidth: 200, fontFamily: 'monospace', letterSpacing: '.1em' }} autoFocus />
              <button className="btn btn-primary btn-sm" onClick={joinBill} disabled={loading}>{t('bill.list.load')}</button>
              <button className="btn btn-outline-secondary btn-sm" onClick={() => setJoining(false)}>{t('common.cancel')}</button>
            </div>
          </div>
        )}

        {creating && (
          <div className="card border-0 shadow-sm mb-3" style={{ borderRadius: 12 }}>
            <div className="card-body d-flex gap-2">
              <input className="form-control form-control-sm" placeholder={t('bill.list.namePlaceholder')}
                value={newName} onChange={e => setNewName(e.target.value)}
                onKeyDown={e => e.key === 'Enter' && createBill()} autoFocus />
              <button className="btn btn-primary btn-sm" onClick={createBill} disabled={loading}>{t('bill.list.create')}</button>
              <button className="btn btn-outline-secondary btn-sm" onClick={() => setCreating(false)}>{t('common.cancel')}</button>
            </div>
          </div>
        )}

        {bills.length === 0 ? (
          <div className="text-center py-5 text-muted">
            <i className="fas fa-receipt fa-2x mb-3 d-block opacity-25" />
            <p className="small">{t('bill.list.empty')}</p>
          </div>
        ) : (
          <div className="d-flex flex-column gap-2">
            {bills.map(b => {
              const total = b.expenses.reduce((s, e) => s + (parseFloat(e.amount) || 0), 0)
              const txns  = calcSettlement(b.participants, b.expenses)
              return (
                <div key={b.id} className="card border-0 shadow-sm"
                  style={{ borderRadius: 12, cursor: 'pointer' }}
                  onClick={() => { setSelected(b.id); setBill(b); setTab('expenses') }}>
                  <div className="card-body d-flex align-items-center gap-3 py-3">
                    <div className="d-flex align-items-center justify-content-center rounded-3"
                      style={{ width: 40, height: 40, background: '#dbeafe', flexShrink: 0 }}>
                      <i className="fas fa-file-invoice-dollar" style={{ color: '#3b82f6' }} />
                    </div>
                    <div style={{ flex: 1 }}>
                      <div className="fw-semibold">{b.name}</div>
                      <div className="text-muted small">
                        {t('bill.list.summary', {
                          people: t('bill.people', { count: b.participants.length, n: b.participants.length }),
                          items: t('bill.items', { count: b.expenses.length, n: b.expenses.length }),
                          total: fmt.money(total),
                        })}
                        {txns.length > 0 && (
                          <span className="ms-2 badge bg-warning text-dark" style={{ fontSize: '.65rem' }}>
                            {t('bill.list.pending', { count: txns.length, n: txns.length })}
                          </span>
                        )}
                        {txns.length === 0 && b.expenses.length > 0 && (
                          <span className="ms-2 badge bg-success" style={{ fontSize: '.65rem' }}>{t('bill.list.balanced')}</span>
                        )}
                      </div>
                    </div>
                    <button className="btn btn-link btn-sm text-danger p-0"
                      onClick={ev => { ev.stopPropagation(); deleteBill(b.id) }}>
                      <i className="fas fa-trash" />
                    </button>
                  </div>
                </div>
              )
            })}
          </div>
        )}
      </div>
    )
  }

  // ── Bill detail view ────────────────────────────────────────────────────────
  const tabs = [
    { key: 'participants', labelKey: 'bill.tab.members',    icon: 'fa-users' },
    { key: 'expenses',     labelKey: 'bill.tab.expenses',   icon: 'fa-list-ul' },
    { key: 'settlement',   labelKey: 'bill.tab.settlement', icon: 'fa-balance-scale' },
  ]

  return (
    <div className="page-shell page-shell--narrow" style={{ '--page-body-max': '640px' }}>
      <Toast {...(toast || { msg: null, type: 'success' })} />

      {/* Header */}
      <div className="d-flex align-items-center gap-2 mb-3">
        <button className="btn btn-link btn-sm p-0 text-secondary" onClick={() => { setSelected(null); loadMyBills() }}>
          <i className="fas fa-arrow-left" />
        </button>
        <div style={{ flex: 1 }}>
          {editingName ? (
            <input className="form-control form-control-sm fw-bold" style={{ fontSize: '1.4rem', maxWidth: 300 }}
              value={editNameVal}
              onChange={e => setEditNameVal(e.target.value)}
              onKeyDown={e => { if (e.key === 'Enter' && !isImeEnter(e)) saveName(); if (e.key === 'Escape') setEditingName(false) }}
              onBlur={saveName}
              autoFocus />
          ) : (
            <h2 className="fw-bold mb-0" style={{ fontSize: '1.4rem', cursor: 'pointer' }}
              onClick={() => { setEditNameVal(bill.name); setEditingName(true) }}>
              {bill.name} <i className="fas fa-pen text-muted" style={{ fontSize: '.7rem', opacity: 0.4 }} />
            </h2>
          )}
          <span className="text-muted small">
            {t('bill.detail.meta', {
              people: t('bill.people', { count: bill.participants.length, n: bill.participants.length }),
              items: t('bill.items', { count: bill.expenses.length, n: bill.expenses.length }),
            })}{' '}
            <strong style={{ fontFamily: 'monospace', letterSpacing: '.1em', color: '#3b82f6' }}>{bill.id}</strong>
            <button type="button" className="btn btn-link btn-sm p-0 ms-1 align-baseline text-decoration-none"
              style={{ fontSize: '.72rem' }} onClick={() => copyCode(bill.id)}>
              {copied ? t('bill.detail.copied') : t('common.copyLink')}
            </button>
          </span>
        </div>
      </div>

      {/* Tabs */}
      <div className="d-flex gap-1 mb-3 p-1 rounded-3" style={{ background: 'var(--bg-subtle)' }}>
        {tabs.map(tb => (
          <button key={tb.key}
            className={`btn btn-sm flex-fill ${tab === tb.key ? 'btn-white shadow-sm' : ''}`}
            style={{ borderRadius: 8, fontWeight: tab === tb.key ? 600 : 400, background: tab === tb.key ? 'var(--bg-surface)' : 'transparent', border: 'none' }}
            onClick={() => setTab(tb.key)}>
            <i className={`fas ${tb.icon} me-1`} />{t(tb.labelKey)}
          </button>
        ))}
      </div>

      {tab === 'participants' && <MembersPanel bill={bill} onRefresh={() => loadBill(bill.id)} showToast={showToast} />}
      {tab === 'expenses'     && <ExpensesPanel     bill={bill} onRefresh={() => loadBill(bill.id)} range={range} setRange={setRange}
                                                           toggled={toggled} setToggled={setToggled} />}
      {tab === 'settlement'   && <SettlementPanel   bill={bill} onRefresh={() => loadBill(bill.id)} showToast={showToast} />}
    </div>
  )
}
