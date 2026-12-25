import React, { useState, useEffect, useMemo, useRef } from 'react'
import { api } from '../api'
import { useLocation, useNavigate } from 'react-router-dom'
import BirthdayPane from '../components/BirthdayPane'
import { useI18n, usePageTitle, errText } from '../i18n'
import HandLoader from '../components/HandLoader'
import Modal, { ConfirmDialog } from '../components/Modal'
import RepeatModal from '../components/RepeatModal'
import { isImeEnter } from '../lib/enterSubmit'
import { groupByDue, isSectionedView, localISO, addDays } from '../lib/memoGroups'
import { readRepeat, repeatPayload, repeatSummary, syncRepeatWithDate, EMPTY_REPEAT } from '../lib/memoRepeat'

// Fixed type list: the slug is stored, the label comes from the dictionary
// (memo.types.<slug>), the icon from here. Order is the <select> order.
const TYPES = ['general', 'study', 'fitness', 'work', 'errand', 'grocery', 'bill', 'health', 'social', 'idea', 'reminder']
const TYPE_ICON = {
  general: 'fa-circle', study: 'fa-book', fitness: 'fa-dumbbell', work: 'fa-briefcase',
  errand: 'fa-shopping-bag', grocery: 'fa-shopping-cart', bill: 'fa-file-invoice-dollar', health: 'fa-heartbeat',
  social: 'fa-user-friends', idea: 'fa-lightbulb', reminder: 'fa-bell',
}
const PRIORITIES = ['low', 'normal', 'high']

// Left rail: the calendar views the backend already answers natively (today /
// tomorrow / week / planned / inbox / completed), plus each user list.
const SMART_VIEWS = [
  { key: 'inbox',     icon: 'fa-inbox',       labelKey: 'memo.view.inbox' },
  { key: 'today',     icon: 'fa-sun',         labelKey: 'memo.view.today' },
  { key: 'tomorrow',  icon: 'fa-calendar-day',labelKey: 'memo.view.tomorrow' },
  { key: 'week',      icon: 'fa-calendar-week',labelKey: 'memo.view.week' },
  { key: 'planned',   icon: 'fa-calendar',    labelKey: 'memo.view.planned' },
  { key: 'completed', icon: 'fa-check-circle',labelKey: 'memo.view.completed' },
]

// due_date is a date, not a datetime: the backend's today / tomorrow / week
// views compare the stored string against YYYY-MM-DD, so a value with a time
// part would sort after today and fall out of those views. The optional time
// of day lives in its own field (due_time, 'HH:MM') and is only appended to
// the label; `full` is the complete value for the title attribute.
function fmtDue(d, time, t) {
  if (!d) return null
  const day = String(d).slice(0, 10)
  const hm = time ? String(time).slice(0, 5) : ''
  const withTime = (text) => (hm ? `${text} ${hm}` : text)
  const full = withTime(day)
  const todayISO = localISO()
  if (day < todayISO) return { text: withTime(day.slice(5)), full, overdue: true }
  if (day === todayISO) return { text: withTime(t('memo.view.today')), full, overdue: false }
  if (day === addDays(todayISO, 1)) return { text: withTime(t('memo.view.tomorrow')), full, overdue: false }
  return { text: withTime(day.slice(5)), full, overdue: false }
}

const typeOf = (m) => (TYPES.includes(m?.type) ? m.type : 'general')
const prioOf = (m) => (PRIORITIES.includes(m?.priority) ? m.priority : 'normal')

const EMPTY_FORM = { content: '', type: 'general', priority: 'normal', due_date: '', due_time: '', ...EMPTY_REPEAT }

// Changing the date keeps a weekday rule valid; clearing the date also clears
// the repeat, because a repeating memo without a date is rejected by the API.
function withDue(form, due) {
  if (!due) return { ...form, due_date: '', ...EMPTY_REPEAT }
  return syncRepeatWithDate({ ...form, due_date: due }, due)
}
// Picking a repeat without a date defaults the date to today.
function withRepeat(form, next) {
  const due = form.due_date || (next.repeat_kind !== 'none' ? localISO() : '')
  return syncRepeatWithDate({ ...form, ...next, due_date: due }, due)
}

// ── Due chip: visible label + popover with the native picker and shortcuts ──
function DueChip({ value, onChange, size = '' }) {
  const { t } = useI18n()
  const [open, setOpen] = useState(false)
  const wrapRef = useRef(null)
  const btnRef = useRef(null)
  useEffect(() => {
    if (!open) return
    const onDoc = (e) => { if (wrapRef.current && !wrapRef.current.contains(e.target)) setOpen(false) }
    const onKey = (e) => { if (e.key === 'Escape') { e.stopPropagation(); setOpen(false); btnRef.current?.focus() } }
    document.addEventListener('mousedown', onDoc)
    document.addEventListener('keydown', onKey, true)
    return () => { document.removeEventListener('mousedown', onDoc); document.removeEventListener('keydown', onKey, true) }
  }, [open])
  const pick = (v) => { onChange(v); setOpen(false); btnRef.current?.focus() }
  const todayISO = localISO()
  const label = value ? fmtDue(value, null, t).text : t('memo.due')
  return (
    <div className="hm-due" ref={wrapRef}>
      <button
        ref={btnRef} type="button"
        className={`hm-chip hm-due-chip ${size} ${value ? 'is-set' : ''} ${value && value < todayISO ? 'is-overdue' : ''}`}
        onClick={() => setOpen(o => !o)}
        aria-expanded={open} aria-haspopup="dialog"
        aria-label={value ? `${t('memo.due')}: ${value}` : t('memo.due')}
        title={value || t('memo.due')}>
        <i className="fas fa-calendar-alt" aria-hidden="true" />
        <span className="hm-chip__text">{label}</span>
      </button>
      {open && (
        <div className="hm-pop" role="dialog" aria-label={t('memo.pickDate')}>
          <input
            type="date" className="hm-pop__date" value={value || ''} autoFocus
            onChange={e => onChange(e.target.value)}
            aria-label={t('memo.due')} />
          <div className="hm-pop__row">
            <button type="button" className="hm-pop__btn" onClick={() => pick(todayISO)}>{t('memo.dueToday')}</button>
            <button type="button" className="hm-pop__btn" onClick={() => pick(addDays(todayISO, 1))}>{t('memo.dueTomorrow')}</button>
            <button type="button" className="hm-pop__btn hm-pop__btn--clear" onClick={() => pick('')} disabled={!value}>{t('memo.dueClear')}</button>
          </div>
        </div>
      )}
    </div>
  )
}

// ── Repeat chip: summary + the RepeatModal (the only place a rule is edited) ─
function RepeatChip({ form, onChange, size = '' }) {
  const { t, fmt } = useI18n()
  const [open, setOpen] = useState(false)
  const r = readRepeat(form)
  const summary = repeatSummary(t, fmt, r)
  return (
    <>
      <button
        type="button"
        className={`hm-chip hm-repeat-chip ${size} ${r.repeat_kind !== 'none' ? 'is-set' : ''}`}
        onClick={() => setOpen(true)}
        aria-label={`${t('memo.repeat.title')}: ${summary}`} title={summary}>
        <i className="fas fa-repeat" aria-hidden="true" />
        <span className="hm-chip__text">{summary}</span>
      </button>
      {open && (
        <RepeatModal
          value={r} dueDate={form.due_date}
          onSave={(next) => { onChange(next); setOpen(false) }}
          onClose={() => setOpen(false)} />
      )}
    </>
  )
}

// ── One-field modal for naming / renaming a project ──────────────────────────
function NameModal({ title, initial = '', busy = false, onSave, onClose }) {
  const { t } = useI18n()
  const [name, setName] = useState(initial)
  const ok = name.trim() && name.trim() !== initial
  const submit = (e) => { e.preventDefault(); if (ok && !busy) onSave(name.trim()) }
  return (
    <Modal onClose={onClose} title={title} scrollable={false}>
      {({ titleId }) => (
        <form onSubmit={submit}>
          <div className="modal-header">
            <h5 className="modal-title fw-semibold" id={titleId} style={{ fontSize: '1rem' }}>{title}</h5>
            <button type="button" className="btn-close" aria-label={t('common.close')} onClick={onClose} />
          </div>
          <div className="modal-body">
            <input className="form-control" value={name} onChange={e => setName(e.target.value)}
                   aria-label={t('memo.listName')} placeholder={t('memo.newProject')} autoFocus maxLength={120} />
          </div>
          <div className="modal-footer">
            <button type="button" className="btn btn-secondary" onClick={onClose}>{t('common.cancel')}</button>
            <button type="submit" className="btn btn-primary" disabled={!ok || busy}>{t('common.save')}</button>
          </div>
        </form>
      )}
    </Modal>
  )
}

// ── One titled section of the left rail ──────────────────────────────────────
// The items sit in their own box so that, stacked on a phone, they scroll
// sideways while the title stays put. `half` lets two short sections share a
// line there.
function NavSection({ id, title, half = false, children }) {
  return (
    <div className={`hm-nav__group ${half ? 'hm-nav__group--half' : ''}`} role="group" aria-labelledby={`hm-nav-${id}`}>
      <div className="hm-nav__group-label" id={`hm-nav-${id}`}>{title}</div>
      <div className="hm-nav__items">{children}</div>
    </div>
  )
}

export default function Hormemo() {
  const { t, fmt } = useI18n()
  const location = useLocation()
  const navigate = useNavigate()
  const birthdayRoute = location.pathname === '/hormemo/birthdays'
  usePageTitle(birthdayRoute ? 'birthday.title' : 'nav.memo')
  const [memos, setMemos]     = useState([])
  const [lists, setLists]     = useState([])
  // view: one of SMART_VIEWS keys, or null when a project/list is selected
  const [view, setView]       = useState(birthdayRoute ? 'birthdays' : 'inbox')
  const [listId, setListId]   = useState(null)   // null = not filtering by list
  const [typeFilter, setTypeFilter] = useState('')
  const [loading, setLoading] = useState(true)
  const [editing, setEditing] = useState(null)
  const [form, setForm]       = useState(EMPTY_FORM)
  const [adding, setAdding]   = useState(false)
  const [toast, setToast]     = useState(null)
  const [confirm, setConfirm] = useState(null)   // { kind: 'memo' | 'list', item }
  const [renaming, setRenaming] = useState(null) // list being renamed
  const [newListOpen, setNewListOpen] = useState(false)
  const navRef = useRef(null)
  const loadSeq = useRef(0)
  const addInputRef = useRef(null)
  const focusAfterEdit = useRef(null)            // memo id whose edit button gets focus back
  const toastTimer = useRef(null)

  // One timer at a time: a quick second action must not have the first
  // action's timeout wipe its toast early.
  const showToast = (msg, type = 'success') => {
    clearTimeout(toastTimer.current)
    setToast({ msg, type })
    toastTimer.current = setTimeout(() => setToast(null), 2500)
  }
  useEffect(() => () => clearTimeout(toastTimer.current), [])

  const shopping = view === 'grocery' && listId === null
  // The shopping list has one type, so it has no filter; the inbox never holds
  // grocery rows, so that choice is neither offered nor applied there.
  const inInbox = view === 'inbox' && listId === null
  const filterTypes = inInbox ? TYPES.filter(ty => ty !== 'grocery') : TYPES
  const activeType = shopping || !filterTypes.includes(typeFilter) ? '' : typeFilter

  const loadMemos = async () => {
    const seq = ++loadSeq.current
    if (birthdayRoute || view === 'birthdays') return
    setLoading(true)
    const params = new URLSearchParams()
    if (listId !== null) params.set('list_id', listId)
    else if (view) params.set('view', view)
    if (activeType) params.set('type', activeType)
    const d = await api.get('/api/memos/?' + params.toString())
    if (seq !== loadSeq.current) return   // a newer view was opened meanwhile
    if (d.ok) setMemos(d.memos || [])
    setLoading(false)
  }
  const loadLists = async () => { const d = await api.get('/api/memos/lists'); if (d.ok) setLists(d.lists || []) }

  useEffect(() => { loadMemos() }, [view, listId, typeFilter, birthdayRoute])
  useEffect(() => {
    setView(v => birthdayRoute ? 'birthdays' : v === 'birthdays' ? 'inbox' : v)
    if (birthdayRoute) setListId(null)
  }, [birthdayRoute])
  useEffect(() => { loadLists() }, [])

  // Stacked, a nav row scrolls sideways: keep the selected chip in sight.
  useEffect(() => {
    const chip = navRef.current?.querySelector('.hm-nav__item.is-active')
    const strip = chip?.closest('.hm-nav__items')
    if (!strip || strip.scrollWidth <= strip.clientWidth) return
    const c = chip.getBoundingClientRect(), s = strip.getBoundingClientRect(), pad = 16
    if (c.left < s.left + pad) strip.scrollLeft -= s.left + pad - c.left
    else if (c.right > s.right - pad) strip.scrollLeft += c.right - s.right + pad
  }, [view, listId, birthdayRoute, lists])

  // Focus returns to the row's edit button once the edit row closes.
  useEffect(() => {
    if (editing === null && focusAfterEdit.current) {
      document.getElementById(`hm-edit-${focusAfterEdit.current}`)?.focus()
      focusAfterEdit.current = null
    }
  }, [editing, memos])

  // The inbox does not show shopping items, so say where one went.
  const leavesInbox = (type) => type === 'grocery' && inInbox

  const createMemo = async () => {
    if (!form.content.trim()) { showToast(t('memo.contentRequired'), 'danger'); return }
    setAdding(true)
    const type = shopping ? 'grocery' : form.type
    const payload = { content: form.content.trim(), type, priority: form.priority, ...repeatPayload(form) }
    if (form.due_date) payload.due_date = form.due_date
    if (form.due_time) payload.due_time = form.due_time
    if (listId !== null) payload.list_id = listId
    const d = await api.post('/api/memos/', payload)
    if (d.ok) { setForm(EMPTY_FORM); showToast(t(leavesInbox(type) ? 'memo.movedToShopping' : 'memo.added')); loadMemos() }
    else showToast(errText(d, t), 'danger')
    setAdding(false)
    addInputRef.current?.focus()
  }
  const toggleComplete = async (m) => {
    if (m.status === 'completed') {
      const d = await api.put('/api/memos/' + m.id, { status: 'active' })
      if (!d.ok) showToast(errText(d, t), 'danger')
    } else {
      const d = await api.post('/api/memos/' + m.id + '/complete', {})
      if (!d.ok) showToast(errText(d, t), 'danger')
      else if (d.next_memo?.due_date) showToast(t('memo.completedNext', { date: fmtDue(d.next_memo.due_date, null, t).text }))
    }
    loadMemos()
  }
  const deleteMemo = async (m) => {
    const d = await api.delete('/api/memos/' + m.id)
    setConfirm(null)
    if (d.ok) showToast(t('memo.deleted')); else showToast(errText(d, t), 'danger')
    loadMemos()
  }
  const openEdit = (m) => { focusAfterEdit.current = m.id; setEditing({ ...m, due_date: m.due_date ? String(m.due_date).slice(0, 10) : '', due_time: m.due_time || '', ...readRepeat(m) }) }
  const cancelEdit = () => setEditing(null)
  const saveEdit = async () => {
    if (!editing) return
    if (!editing.content.trim()) { showToast(t('memo.contentRequired'), 'danger'); return }
    const d = await api.put('/api/memos/' + editing.id, {
      content: editing.content.trim(), type: editing.type, priority: editing.priority,
      due_date: editing.due_date || null, due_time: editing.due_time || null,
      ...repeatPayload(editing),
    })
    if (!d.ok) { showToast(errText(d, t), 'danger'); return }
    const leftShopping = shopping && editing.type !== 'grocery'
    showToast(t(leavesInbox(editing.type) ? 'memo.movedToShopping' : leftShopping ? 'memo.movedFromShopping' : 'memo.updated')); setEditing(null); loadMemos()
  }

  const selectView = (v) => {
    setView(v); setListId(null)
    if (v === 'birthdays') navigate('/hormemo/birthdays')
    else if (birthdayRoute) navigate('/hormemo')
  }
  const selectList = (id) => {
    setListId(id); setView(null)
    if (birthdayRoute) navigate('/hormemo')
  }

  const [newList, setNewList]           = useState('')
  const [creatingList, setCreatingList] = useState(false)
  const createList = async (name) => {
    name = (name ?? newList).trim()
    if (!name) return
    setCreatingList(true)
    const d = await api.post('/api/memos/lists', { name })
    setCreatingList(false)
    if (d.ok) {
      setNewList(''); setNewListOpen(false)
      setLists(ls => [...ls, d.list])
      selectList(d.list.id)
    } else {
      showToast(errText(d, t, 'memo.createListFailed'), 'danger')
    }
  }
  const renameList = async (l, name) => {
    const d = await api.put('/api/memos/lists/' + l.id, { name })
    setRenaming(null)
    if (d.ok) setLists(ls => ls.map(x => x.id === l.id ? { ...x, name } : x))
    else showToast(errText(d, t, 'memo.renameFailed'), 'danger')
  }
  const removeList = async (l) => {
    const d = await api.delete('/api/memos/lists/' + l.id)
    setConfirm(null)
    if (d.ok) {
      setLists(ls => ls.filter(x => x.id !== l.id))
      if (listId === l.id) selectView('inbox')
      else loadMemos()
    } else {
      showToast(errText(d, t, 'memo.deleteFailed'), 'danger')
    }
  }

  const heading = useMemo(() => {
    if (listId !== null) { const l = lists.find(x => x.id === listId); return l?.name || t('memo.list') }
    if (view === 'grocery') return t('memo.shoppingList')
    const v = SMART_VIEWS.find(x => x.key === view); return v ? t(v.labelKey) : t('memo.memos')
  }, [view, listId, lists, t])

  // Counts follow the current view (and type filter), not the whole account.
  const activeCount = memos.filter(m => m.status !== 'completed').length
  const doneCount   = memos.length - activeCount

  const todayISO = localISO()
  const sectioned = isSectionedView(listId !== null ? 'list' : view)
  const groups = useMemo(
    () => (sectioned ? groupByDue(memos, todayISO) : [{ key: null, items: memos }]),
    [memos, sectioned, todayISO],
  )
  const emptyKey = activeType ? 'filtered' : listId !== null ? 'list' : (view || 'inbox')

  const onAddKey = (e) => {
    if (e.key === 'Enter' && !isImeEnter(e)) { e.preventDefault(); createMemo() }
  }
  const onEditKey = (e) => {
    if (e.key === 'Enter' && !isImeEnter(e)) { e.preventDefault(); saveEdit() }
    else if (e.key === 'Escape') { e.preventDefault(); cancelEdit() }
  }

  const renderTask = (m) => {
    const due = fmtDue(m.due_date, m.due_time, t)
    const done = m.status === 'completed'
    const type = typeOf(m)
    const prio = prioOf(m)
    const typeLabel = t(`memo.types.${type}`)
    const rep = readRepeat(m)
    const repText = rep.repeat_kind !== 'none' ? repeatSummary(t, fmt, rep) : null
    return (
      <li key={m.id} className={`hm-task hm-task--${prio} ${done ? 'is-done' : ''}`}>
        <button
          className={`hm-task__check ${done ? 'is-done' : ''}`}
          onClick={() => toggleComplete(m)}
          aria-pressed={done}
          aria-label={done ? t('memo.markActive') : t('memo.complete')}>
          <i className="fas fa-check" />
        </button>

        {editing?.id === m.id ? (
          <div className="hm-task__edit" onKeyDown={onEditKey}>
            <input className="form-control form-control-sm hm-task__edit-text" value={editing.content} autoFocus
                   onChange={e => setEditing(ed => ({ ...ed, content: e.target.value }))} aria-label={t('memo.addTask')} />
            <div className="hm-task__edit-meta">
              <select className="form-select form-select-sm" value={editing.type} onChange={e => setEditing(ed => ({ ...ed, type: e.target.value }))} aria-label={t('memo.typeLabel')}>
                {TYPES.map(ty => <option key={ty} value={ty}>{t(`memo.types.${ty}`)}</option>)}
              </select>
              <select className={`form-select form-select-sm hm-prio-sel hm-prio-sel--${prioOf(editing)}`} value={editing.priority} onChange={e => setEditing(ed => ({ ...ed, priority: e.target.value }))} aria-label={t('memo.priorityLabel')}>
                {PRIORITIES.map(p => <option key={p} value={p}>{t(`memo.priorities.${p}`)}</option>)}
              </select>
              <DueChip size="hm-chip--sm" value={editing.due_date} onChange={v => setEditing(ed => withDue(ed, v))} />
              <input
                type="time"
                className="form-control form-control-sm hm-task__edit-time"
                value={editing.due_time}
                onChange={e => setEditing(ed => ({ ...ed, due_time: e.target.value }))}
                aria-label={t('memo.dueTime')}
                title={t('memo.dueTime')}
              />
              <RepeatChip size="hm-chip--sm" form={editing} onChange={next => setEditing(ed => withRepeat(ed, next))} />
              <button className="btn btn-success btn-sm" onClick={saveEdit}>{t('common.save')}</button>
              <button className="btn btn-outline-secondary btn-sm" onClick={cancelEdit}>{t('common.cancel')}</button>
            </div>
          </div>
        ) : (
          <>
            <span className="hm-task__content">{m.content}</span>
            <div className="hm-task__meta">
              <span className={`hm-task__type hm-task__type--${type}`} title={typeLabel} aria-label={typeLabel}>
                <i className={`fas ${TYPE_ICON[type]}`} aria-hidden="true" />
                <span className="hm-task__type-text">{typeLabel}</span>
              </span>
              {prio !== 'normal' && (
                <span className={`hm-task__prio hm-task__prio--${prio}`}>{t(`memo.priorities.${prio}`)}</span>
              )}
              {due && (
                <span className={`hm-task__due ${due.overdue ? 'is-overdue' : ''}`} title={due.full}>
                  <i className="fas fa-calendar-alt" aria-hidden="true" /> {due.text}
                </span>
              )}
              {repText && (
                <span className="hm-task__repeat" title={repText} aria-label={repText}>
                  <i className="fas fa-repeat" aria-hidden="true" />
                </span>
              )}
            </div>
            <div className="hm-task__actions">
              <button id={`hm-edit-${m.id}`} className="hm-task__act" onClick={() => openEdit(m)} aria-label={t('common.edit')}>
                <i className="fas fa-edit" />
              </button>
              <button className="hm-task__act" onClick={() => setConfirm({ kind: 'memo', item: m })} aria-label={t('common.delete')}>
                <i className="fas fa-trash" />
              </button>
            </div>
          </>
        )}
      </li>
    )
  }

  return (
    <>
      {toast && <div className={`alert alert-${toast.type} app-toast`} role="alert" aria-live="assertive">{toast.msg}</div>}

      <div className="hm-shell">
        {/* ── Left rail ─────────────────────────────────────────── */}
        <aside className="hm-rail" aria-label={t('memo.views')}>
          <div className="hm-rail__brand">
            <span className="hm-rail__title">{t('nav.memo')}</span>
          </div>

          <nav className="hm-nav" ref={navRef}>
            <NavSection id="tasks" title={t('memo.sections.tasks')}>
              {SMART_VIEWS.map(v => (
                <button key={v.key}
                  className={`hm-nav__item ${view === v.key && listId === null ? 'is-active' : ''}`}
                  onClick={() => selectView(v.key)}>
                  <i className={`fas ${v.icon}`} aria-hidden="true" />
                  <span>{t(v.labelKey)}</span>
                </button>
              ))}
            </NavSection>

            <NavSection id="dates" title={t('memo.sections.dates')} half>
              <button type="button" className={`hm-nav__item ${birthdayRoute ? 'is-active' : ''}`}
                      aria-current={birthdayRoute ? 'page' : undefined} onClick={() => selectView('birthdays')}>
                <i className="fas fa-birthday-cake" aria-hidden="true" />
                <span>{t('birthday.title')}</span>
              </button>
            </NavSection>

            <NavSection id="shopping" title={t('memo.sections.shopping')} half>
              <button type="button" className={`hm-nav__item ${shopping ? 'is-active' : ''}`}
                      aria-current={shopping ? 'page' : undefined} onClick={() => selectView('grocery')}>
                <i className="fas fa-shopping-cart" aria-hidden="true" />
                <span>{t('memo.shoppingList')}</span>
              </button>
            </NavSection>

            <NavSection id="projects" title={t('memo.projects')}>
              {lists.map(l => (
                <div key={l.id} className="hm-nav__row">
                  <button
                    className={`hm-nav__item hm-nav__item--project ${listId === l.id ? 'is-active' : ''}`}
                    onClick={() => selectList(l.id)}>
                    <span className="hm-nav__dot" style={{ background: l.color || 'var(--accent)' }} />
                    <span>{l.name}</span>
                  </button>
                  <div className="hm-nav__row-acts">
                    <button className="hm-nav__row-act" title={t('memo.rename')} aria-label={t('memo.renameAria', { name: l.name })}
                            onClick={() => setRenaming(l)}><i className="fas fa-pen" /></button>
                    <button className="hm-nav__row-act" title={t('common.delete')} aria-label={t('memo.deleteAria', { name: l.name })}
                            onClick={() => setConfirm({ kind: 'list', item: l })}><i className="fas fa-trash" /></button>
                  </div>
                </div>
              ))}
              {/* Desktop: inline new-project field. Stacked (phone/tablet): a chip that opens the same action in a modal. */}
              <form className="hm-nav__new" onSubmit={e => { e.preventDefault(); createList() }}>
                <input
                  className="hm-nav__new-input"
                  value={newList}
                  onChange={e => setNewList(e.target.value)}
                  placeholder={t('memo.newProject')}
                  aria-label={t('memo.newProjectAria')} />
                <button type="submit" className="hm-nav__new-btn"
                        disabled={creatingList || !newList.trim()}
                        aria-label={t('memo.createProject')}>
                  <i className="fas fa-plus" />
                </button>
              </form>
              <button type="button" className="hm-nav__item hm-nav__add" onClick={() => setNewListOpen(true)} aria-label={t('memo.createProject')}>
                <i className="fas fa-plus" aria-hidden="true" />
                <span>{t('memo.addProject')}</span>
              </button>
            </NavSection>
          </nav>
        </aside>

        {/* ── Main pane ────────────────────────────────────────── */}
        <section className="hm-main">
          {birthdayRoute ? <BirthdayPane /> : <>
          {/* Header + summary + type filter */}
          <header className="hm-head">
            <h1 className="hm-head__title">{heading}</h1>
            <div className="hm-head__tools">
              <div className="hm-summary">
                <span className="hm-summary__item"><strong>{activeCount}</strong> {t('memo.active')}</span>
                <span className="hm-summary__item"><strong>{doneCount}</strong> {t('memo.done')}</span>
              </div>
              {!shopping && (
                <select className={`hm-type-filter ${activeType ? 'is-set' : ''}`} value={activeType}
                        onChange={e => setTypeFilter(e.target.value)} aria-label={t('memo.typeFilter')}>
                  <option value="">{t('memo.allTypes')}</option>
                  {filterTypes.map(ty => <option key={ty} value={ty}>{t(`memo.types.${ty}`)}</option>)}
                </select>
              )}
              {activeType && (
                <button type="button" className="hm-head__clear" onClick={() => setTypeFilter('')}>{t('memo.clearFilter')}</button>
              )}
            </div>
          </header>

          {/* Add row */}
          <div className="hm-add">
            <button className="hm-add__circle" onClick={createMemo} disabled={adding} aria-label={t('memo.addMemo')}>
              <i className="fas fa-plus" />
            </button>
            <input
              ref={addInputRef}
              className="hm-add__input"
              value={form.content}
              onChange={e => setForm(f => ({ ...f, content: e.target.value }))}
              onKeyDown={onAddKey}
              placeholder={t(shopping ? 'memo.addShoppingItem' : 'memo.addTask')}
              aria-label={t(shopping ? 'memo.addShoppingItem' : 'memo.addTask')}
            />
            <div className={`hm-add__meta ${shopping ? 'hm-add__meta--no-type' : ''}`}>
              {!shopping && (
                <select className="hm-add__sel hm-add__type" value={form.type} onChange={e => setForm(f => ({ ...f, type: e.target.value }))} aria-label={t('memo.typeLabel')}>
                  {TYPES.map(ty => <option key={ty} value={ty}>{t(`memo.types.${ty}`)}</option>)}
                </select>
              )}
              <select className={`hm-add__sel hm-add__prio hm-prio-sel hm-prio-sel--${prioOf(form)}`} value={form.priority} onChange={e => setForm(f => ({ ...f, priority: e.target.value }))} aria-label={t('memo.priorityLabel')}>
                {PRIORITIES.map(p => <option key={p} value={p}>{t(`memo.priorities.${p}`)}</option>)}
              </select>
              <DueChip value={form.due_date} onChange={v => setForm(f => withDue(f, v))} />
              <input
                type="time"
                className="hm-add__sel hm-add__time"
                value={form.due_time}
                onChange={e => setForm(f => ({ ...f, due_time: e.target.value }))}
                aria-label={t('memo.dueTime')}
                title={t('memo.dueTime')}
              />
              <RepeatChip form={form} onChange={next => setForm(f => withRepeat(f, next))} />
            </div>
          </div>

          {/* List */}
          {loading ? (
            <div className="text-center p-5"><HandLoader /></div>
          ) : memos.length === 0 ? (
            <div className="hm-empty">
              <i className="fas fa-inbox" />
              <div>{t(`memo.empty.${emptyKey}`)}</div>
            </div>
          ) : (
            groups.map(g => (
              <section key={g.key ?? 'all'} className="hm-group">
                {g.key && (
                  <h2 className={`hm-group-h hm-group-h--${g.key}`}>
                    {t(`memo.group.${g.key}`)} <span className="hm-group-h__n">{g.items.length}</span>
                  </h2>
                )}
                <ul className="hm-list">{g.items.map(renderTask)}</ul>
              </section>
            ))
          )}
          </>}
        </section>
      </div>

      {confirm?.kind === 'memo' && (
        <ConfirmDialog
          title={t('memo.deleteMemo')}
          itemName={confirm.item.content}
          message={readRepeat(confirm.item).repeat_kind !== 'none' ? t('memo.deleteRepeatConfirm') : t('memo.deleteMemoConfirm')}
          onConfirm={() => deleteMemo(confirm.item)}
          onClose={() => setConfirm(null)}
        />
      )}
      {confirm?.kind === 'list' && (
        <ConfirmDialog
          title={t('memo.deleteList')}
          itemName={confirm.item.name}
          message={t('memo.deleteListConfirm')}
          onConfirm={() => removeList(confirm.item)}
          onClose={() => setConfirm(null)}
        />
      )}
      {renaming && (
        <NameModal title={t('memo.renameList')} initial={renaming.name}
                   onSave={(name) => renameList(renaming, name)} onClose={() => setRenaming(null)} />
      )}
      {newListOpen && (
        <NameModal title={t('memo.createProject')} busy={creatingList}
                   onSave={(name) => createList(name)} onClose={() => setNewListOpen(false)} />
      )}
    </>
  )
}
