import React, { useState, useEffect, useRef } from 'react'
import { pageIcon } from '../nav'
import { PageHead } from '../components/PageShell'
import { useLocation, useNavigate } from 'react-router-dom'
import { api } from '../api'
import { roundCents } from '../lib/roundCents'
import Modal, { ConfirmDialog } from '../components/Modal'
import ExpenseForm from '../components/ExpenseForm'
import MemberChips from '../components/MemberChips'
import TripShareDialog from '../components/TripShareDialog'
import ExpenseDateGroups from '../components/ExpenseDateGroups'
import ExpensePie from '../components/ExpensePie'
import SettlementList from '../components/SettlementList'
import { categoryColor, categoryLabelKey } from '../lib/expenseCategories'
import { isImeEnter } from '../lib/enterSubmit'
import { useI18n } from '../i18n/index.jsx'
import {
  DndContext,
  closestCenter,
  PointerSensor,
  KeyboardSensor,
  useSensor,
  useSensors,
} from '@dnd-kit/core'
import {
  SortableContext,
  sortableKeyboardCoordinates,
  verticalListSortingStrategy,
  useSortable,
  arrayMove,
} from '@dnd-kit/sortable'
import { CSS } from '@dnd-kit/utilities'

// ── Entry type config ─────────────────────────────────────────────────────────
// `labelKey` is resolved with t() at render time, so a language switch
// relabels the chips without rebuilding this table.
export const ENTRY_TYPES = [
  { value: 'breakfast',  labelKey: 'travel.type.breakfast',  icon: 'fa-coffee',       color: '#f59e0b', bg: '#fef3c7' },
  { value: 'brunch',     labelKey: 'travel.type.brunch',     icon: 'fa-egg',          color: '#f97316', bg: '#ffedd5' },
  { value: 'lunch',      labelKey: 'travel.type.lunch',      icon: 'fa-utensils',     color: '#10b981', bg: '#d1fae5' },
  { value: 'dinner',     labelKey: 'travel.type.dinner',     icon: 'fa-moon',         color: '#6366f1', bg: '#ede9fe' },
  { value: 'hiking',     labelKey: 'travel.type.hiking',     icon: 'fa-hiking',       color: '#059669', bg: '#ecfdf5' },
  { value: 'shopping',   labelKey: 'travel.type.shopping',   icon: 'fa-shopping-bag', color: '#ec4899', bg: '#fce7f3' },
  { value: 'attraction', labelKey: 'travel.type.attraction', icon: 'fa-landmark',     color: '#3b82f6', bg: '#dbeafe' },
  { value: 'transport',  labelKey: 'travel.type.transport',  icon: 'fa-car',          color: '#64748b', bg: '#f1f5f9' },
  { value: 'hotel',      labelKey: 'travel.type.hotel',      icon: 'fa-hotel',        color: '#8b5cf6', bg: '#ede9fe' },
  { value: 'bar',        labelKey: 'travel.type.bar',        icon: 'fa-martini-glass', color: '#b45309', bg: '#fef3c7' },
  { value: 'leisure',    labelKey: 'travel.type.leisure',    icon: 'fa-gamepad',      color: '#0891b2', bg: '#cffafe' },
  { value: 'other',      labelKey: 'travel.type.other',      icon: 'fa-circle',       color: '#94a3b8', bg: '#f8fafc' },
]
export const TYPE_MAP = Object.fromEntries(ENTRY_TYPES.map(t => [t.value, t]))
const EMPTY_ENTRY = { type: 'attraction', name: '', time_start: '', time_end: '', address: '', notes: '' }

// Below this the itinerary is a card list; the table only works with room for
// six columns.
const PHONE = '(max-width: 767.98px)'
function useMediaQuery(query) {
  const [matches, setMatches] = useState(
    () => typeof window !== 'undefined' && window.matchMedia(query).matches)
  useEffect(() => {
    const mq = window.matchMedia(query)
    const onChange = e => setMatches(e.matches)
    setMatches(mq.matches)
    mq.addEventListener('change', onChange)
    return () => mq.removeEventListener('change', onChange)
  }, [query])
  return matches
}

export function mapsUrl(address) {
  return 'https://www.google.com/maps/search/?api=1&query=' + encodeURIComponent(address)
}

// ── Helpers ───────────────────────────────────────────────────────────────────
export function Toast({ toast }) {
  if (!toast) return null
  return (
    <div className={`alert alert-${toast.type} app-toast tp-toast`} role="alert" aria-live="assertive">
      {toast.msg}
    </div>
  )
}

export function TypeBadge({ type }) {
  const { t } = useI18n()
  const ty = TYPE_MAP[type] || TYPE_MAP['other']
  return (
    <span
      className="badge rounded-pill d-inline-flex align-items-center gap-1"
      style={{ background: ty.bg, color: ty.color, fontWeight: 600, fontSize: '0.75rem', padding: '4px 8px' }}
    >
      <i className={`fas ${ty.icon}`} style={{ fontSize: '0.65rem' }} />
      {t(ty.labelKey)}
    </span>
  )
}

function CopyBadge({ planId }) {
  const { t } = useI18n()
  const [copied, setCopied] = useState(false)
  function copy() {
    const url = window.location.origin + '/t/' + planId
    navigator.clipboard.writeText(url).then(() => {
      setCopied(true)
      setTimeout(() => setCopied(false), 1800)
    })
  }
  return (
    <span
      onClick={copy}
      className="badge bg-secondary user-select-none tp-ibtn"
      style={{ cursor: 'pointer', fontSize: '0.85rem', letterSpacing: 2, padding: '5px 10px' }}
      title={t('travel.copyShareLink')}
      role="button"
      tabIndex={0}
      onKeyDown={e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); copy() } }}
    >
      <i className={`fas ${copied ? 'fa-check' : 'fa-share-alt'} me-1`} style={{ fontSize: '0.7rem' }} />
      {copied ? t('travel.linkCopied') : planId}
    </span>
  )
}

// Shared by the table row and the phone card so the two layouts drag the same way.
function useEntrySortable(entry) {
  const s = useSortable({ id: entry.id })
  const style = {
    transform: CSS.Transform.toString(s.transform),
    transition: s.transition,
    opacity:    s.isDragging ? 0.45 : 1,
    background: s.isDragging ? '#f0f9ff' : undefined,
    position:   'relative',
    zIndex:     s.isDragging ? 10 : undefined,
  }
  return { ...s, style }
}

// ── Sortable table row ────────────────────────────────────────────────────────
function SortableRow({ entry, onEdit, onDelete }) {
  const { t } = useI18n()
  const { attributes, listeners, setNodeRef, isDragging, style: rowStyle } = useEntrySortable(entry)

  return (
    <tr ref={setNodeRef} style={rowStyle}>
      {/* Drag handle */}
      <td style={{ width: 28, padding: '6px 4px 6px 8px' }}>
        <span
          {...attributes}
          {...listeners}
          className="tp-ibtn"
          style={{
            cursor: isDragging ? 'grabbing' : 'grab',
            color: '#cbd5e1',
            padding: '2px 4px',
            borderRadius: 4,
            touchAction: 'none',   // required for mobile
          }}
          title={t('travel.dragToReorder')}
          aria-label={t('travel.dragToReorder')}
        >
          <i className="fas fa-grip-vertical" style={{ fontSize: '0.8rem' }} />
        </span>
      </td>

      <td className="text-muted small text-nowrap" style={{ minWidth: 72 }}>
        {entry.time_start
          ? (
            <>
              <span>{entry.time_start}</span>
              {entry.time_end && (
                <><br /><span style={{ opacity: 0.55 }}>{entry.time_end}</span></>
              )}
            </>
          )
          : <span style={{ opacity: 0.35 }}>—</span>
        }
      </td>

      <td style={{ width: 90 }}>
        <TypeBadge type={entry.type} />
      </td>

      <td className="fw-medium" style={{ minWidth: 130 }}>
        {entry.name}
      </td>

      <td className="text-muted small d-none d-md-table-cell" style={{ minWidth: 150 }}>
        {entry.address
          ? <span title={entry.address}>{entry.address.length > 30 ? entry.address.slice(0, 28) + '…' : entry.address}</span>
          : <span style={{ opacity: 0.35 }}>—</span>
        }
      </td>

      <td className="text-muted small d-none d-lg-table-cell" style={{ minWidth: 150 }}>
        {entry.notes
          ? <span title={entry.notes}>{entry.notes.length > 35 ? entry.notes.slice(0, 33) + '…' : entry.notes}</span>
          : <span style={{ opacity: 0.35 }}>—</span>
        }
      </td>

      <td style={{ width: 72 }}>
        <div className="d-flex gap-1">
          <button
            className="btn btn-xs btn-outline-secondary tp-ibtn"
            style={{ fontSize: '.72rem', padding: '2px 7px' }}
            onClick={() => onEdit(entry)}
            aria-label={t('common.edit')}
          ><i className="fas fa-pen" /></button>
          <button
            className="btn btn-xs btn-outline-danger tp-ibtn"
            style={{ fontSize: '.72rem', padding: '2px 7px' }}
            onClick={() => onDelete(entry)}
            aria-label={t('common.delete')}
          ><i className="fas fa-trash" /></button>
        </div>
      </td>
    </tr>
  )
}

// ── Sortable phone card ───────────────────────────────────────────────────────
// On a phone the table hid address and notes behind d-none — the two fields
// you need while standing on the street. The card shows both, and the address
// opens Google Maps.
function SortableCard({ entry, onEdit, onDelete }) {
  const { t } = useI18n()
  const { attributes, listeners, setNodeRef, isDragging, style } = useEntrySortable(entry)
  const ty = TYPE_MAP[entry.type] || TYPE_MAP['other']

  return (
    <li ref={setNodeRef} style={style} className="tp-card">
      <div className="tp-card__head">
        <span className="tp-card__time">
          {entry.time_start
            ? <>{entry.time_start}{entry.time_end && <span className="tp-card__time-end">– {entry.time_end}</span>}</>
            : <span style={{ opacity: 0.45 }}>{t('travel.noTime')}</span>}
        </span>
        <TypeBadge type={entry.type} />
      </div>
      <div className="tp-card__name" style={{ borderLeftColor: ty.color }}>{entry.name}</div>
      {entry.address && (
        <a
          className="tp-card__addr"
          href={mapsUrl(entry.address)}
          target="_blank" rel="noopener noreferrer"
          title={t('travel.openInMaps')}
        >
          <i className="fas fa-map-marker-alt" />
          <span>{entry.address}</span>
        </a>
      )}
      {entry.notes && <div className="tp-card__notes">{entry.notes}</div>}
      <div className="tp-card__acts">
        <button type="button" className="btn btn-outline-secondary tp-ibtn tp-card__btn" onClick={() => onEdit(entry)} aria-label={t('common.edit')}>
          <i className="fas fa-pen" /><span>{t('common.edit')}</span>
        </button>
        <button type="button" className="btn btn-outline-danger tp-ibtn tp-card__btn" onClick={() => onDelete(entry)} aria-label={t('common.delete')}>
          <i className="fas fa-trash" /><span>{t('common.delete')}</span>
        </button>
        <span
          {...attributes}
          {...listeners}
          className="btn btn-outline-secondary tp-ibtn tp-card__btn tp-card__drag"
          style={{ cursor: isDragging ? 'grabbing' : 'grab', touchAction: 'none' }}
          title={t('travel.dragToReorder')}
          aria-label={t('travel.dragToReorder')}
        >
          <i className="fas fa-grip-vertical" /><span>{t('travel.drag')}</span>
        </span>
      </div>
    </li>
  )
}

// ── Day Table with DnD ────────────────────────────────────────────────────────
function DayTable({ entries, onEdit, onDelete, onReorder, phone }) {
  const { t } = useI18n()
  const sensors = useSensors(
    useSensor(PointerSensor, {
      // Require 5px movement before drag starts — prevents accidental drags on click
      activationConstraint: { distance: 5 },
    }),
    useSensor(KeyboardSensor, {
      coordinateGetter: sortableKeyboardCoordinates,
    })
  )

  function handleDragEnd({ active, over }) {
    if (!over || active.id === over.id) return
    const oldIdx = entries.findIndex(e => e.id === active.id)
    const newIdx = entries.findIndex(e => e.id === over.id)
    onReorder(arrayMove(entries, oldIdx, newIdx))
  }

  if (entries.length === 0) {
    return (
      <div className="text-center py-5 text-muted">
        <i className="fas fa-map-marked-alt fa-2x mb-2 d-block" style={{ opacity: 0.2 }} />
        <span className="small">{t('travel.day.empty')}</span>
      </div>
    )
  }

  return (
    <DndContext
      sensors={sensors}
      collisionDetection={closestCenter}
      onDragEnd={handleDragEnd}
    >
      <SortableContext
        items={entries.map(e => e.id)}
        strategy={verticalListSortingStrategy}
      >
      {phone ? (
        <ul className="tp-cards">
          {entries.map(e => (
            <SortableCard key={e.id} entry={e} onEdit={onEdit} onDelete={onDelete} />
          ))}
        </ul>
      ) : (
      <div className="table-responsive">
        <table className="table table-hover align-middle mb-0" style={{ fontSize: '.875rem' }}>
          <thead className="table-light">
            <tr>
              <th style={{ width: 28 }}></th>
              <th style={{ width: 100 }}>{t('travel.col.time')}</th>
              <th style={{ width: 90 }}>{t('travel.col.type')}</th>
              <th style={{ minWidth: 130 }}>{t('travel.col.name')}</th>
              <th style={{ minWidth: 150 }} className="d-none d-md-table-cell">{t('travel.col.address')}</th>
              <th style={{ minWidth: 150 }} className="d-none d-lg-table-cell">{t('travel.col.notes')}</th>
              <th style={{ width: 72 }}></th>
            </tr>
          </thead>
          <tbody>
            {entries.map(e => (
              <SortableRow
                key={e.id}
                entry={e}
                onEdit={onEdit}
                onDelete={onDelete}
              />
            ))}
          </tbody>
        </table>
      </div>
      )}
      </SortableContext>
    </DndContext>
  )
}

// ── Entry Form Modal ──────────────────────────────────────────────────────────
/* iOS opens a scroll wheel for a native time field; a pair of <select>s
   replaced it once to force 15-minute steps, but the wheel is what people
   expect, and every minute is allowed. Duration is offered in half hours up
   to 12 — a six-hour drive included. */
const DURATIONS = Array.from({ length: 24 }, (_, i) => (i + 1) * 30)

function addMinutes(time, mins) {
  if (!time) return ''
  const [h, m] = time.split(':').map(Number)
  const total = h * 60 + m + mins
  return `${String(Math.floor(total / 60) % 24).padStart(2, '0')}:${String(total % 60).padStart(2, '0')}`
}

function minutesBetween(start, end) {
  if (!start || !end) return 0
  const [sh, sm] = start.split(':').map(Number)
  const [eh, em] = end.split(':').map(Number)
  let d = (eh * 60 + em) - (sh * 60 + sm)
  if (d < 0) d += 24 * 60
  return d
}

// Not a component, so the caller hands it `t`.
function fmtDuration(m, t) {
  if (m % 60 === 0) {
    const h = m / 60
    return t('travel.hours', { count: h, n: h })
  }
  return t('travel.minutes', { count: m, n: m })
}

function TimeSelect({ value, onChange, label }) {
  return (
    <input
      type="time"
      className="form-control form-control-sm flex-grow-1"
      aria-label={label}
      value={value || ''}
      step="60"
      onChange={e => onChange(e.target.value)}
    />
  )
}

function EntryModal({ planId, dayNumber, entry, notesPublic, onClose, onSaved, showToast }) {
  const { t } = useI18n()
  const isEdit = !!entry
  const [form, setForm]     = useState(
    isEdit
      ? { type: entry.type, name: entry.name, time_start: entry.time_start || '', time_end: entry.time_end || '', address: entry.address || '', notes: entry.notes || '' }
      : { ...EMPTY_ENTRY }
  )
  const [saving, setSaving] = useState(false)

  function set(k, v) { setForm(f => ({ ...f, [k]: v })) }
  const duration = minutesBetween(form.time_start, form.time_end)
  function setStart(v) {
    setForm(f => ({ ...f, time_start: v, time_end: v && duration ? addMinutes(v, duration) : '' }))
  }
  function setDuration(mins) {
    setForm(f => ({ ...f, time_end: f.time_start ? addMinutes(f.time_start, mins) : '' }))
  }

  async function handleSubmit(e) {
    e.preventDefault()
    if (!form.name.trim()) { showToast(t('travel.entry.nameRequired'), 'danger'); return }
    setSaving(true)
    const payload = { ...form, day_number: dayNumber, name: form.name.trim() }
    const d = isEdit
      ? await api.put(`/api/travel/plans/${planId}/entries/${entry.id}`, payload)
      : await api.post(`/api/travel/plans/${planId}/entries`, payload)
    setSaving(false)
    if (d.ok) { onSaved(d.entry); onClose() }
    else showToast(d.error || t('travel.saveFailed'), 'danger')
  }

  const modalTitle = isEdit ? t('travel.entry.editTitle') : t('travel.entry.addTitle')

  return (
    <Modal onClose={onClose} title={modalTitle} className="tp-modal">
      {({ titleId }) => (
        <form onSubmit={handleSubmit} className="tp-modal__form">
          <div className="modal-header">
            <h5 className="modal-title fw-bold" id={titleId}>
              <i className="fas fa-map-marker-alt me-2 text-primary" />
              {modalTitle}
            </h5>
            <button type="button" className="btn-close" aria-label={t('common.close')} onClick={onClose} />
          </div>
          <div className="modal-body">
              {/* Name */}
              <div className="mb-3">
                <label className="form-label fw-medium small" htmlFor="tp-entry-name">{t('travel.col.name')} <span className="text-danger">*</span></label>
                <input
                  id="tp-entry-name" className="form-control" autoFocus
                  placeholder={t('travel.entry.namePlaceholder')}
                  value={form.name} onChange={e => set('name', e.target.value)}
                />
              </div>
              {/* Type: one row that scrolls sideways, so ten chips never
                  stack into four lines on a phone */}
              <div className="mb-3">
                <label className="form-label fw-medium small">{t('travel.col.type')}</label>
                <select
                  className="form-select"
                  aria-label={t('travel.col.type')}
                  value={form.type}
                  onChange={e => set('type', e.target.value)}
                >
                  {ENTRY_TYPES.map(ty => (
                    <option key={ty.value} value={ty.value}>{t(ty.labelKey)}</option>
                  ))}
                </select>
              </div>
              {/* Time */}
              <div className="mb-3">
                <label className="form-label fw-medium small">{t('travel.col.time')}</label>
                <div className="d-flex align-items-center gap-2 flex-wrap">
                  <TimeSelect value={form.time_start} onChange={setStart} label={t('travel.entry.startTime')} />
                  <select
                    className="form-select form-select-sm"
                    aria-label={t('travel.entry.duration')}
                    style={{ maxWidth: 128 }}
                    value={duration || ''}
                    onChange={e => setDuration(Number(e.target.value))}
                  >
                    <option value="">{t('travel.entry.duration')}</option>
                    {DURATIONS.map(d => <option key={d} value={d}>{fmtDuration(d, t)}</option>)}
                    {duration > 0 && !DURATIONS.includes(duration) && (
                      <option value={duration}>{fmtDuration(duration, t)}</option>
                    )}
                  </select>
                </div>
                {form.time_start && form.time_end && (
                  <div className="form-text">{form.time_start} – {form.time_end}</div>
                )}
              </div>
              {/* Address */}
              <div className="mb-3">
                <label className="form-label fw-medium small" htmlFor="tp-entry-addr">{t('travel.col.address')}</label>
                <input id="tp-entry-addr" className="form-control" placeholder={t('travel.entry.addressPlaceholder')} value={form.address} onChange={e => set('address', e.target.value)} />
              </div>
              {/* Notes */}
              <div className="mb-1">
                <label className="form-label fw-medium small" htmlFor="tp-entry-notes">{t('travel.col.notes')}</label>
                <textarea id="tp-entry-notes" className="form-control" rows={2} placeholder={t('travel.entry.notesPlaceholder')} value={form.notes} onChange={e => set('notes', e.target.value)} />
                {notesPublic && <div className="form-text">{t('travel.share.notesArePublic')}</div>}
              </div>
          </div>
          <div className="modal-footer tp-modal__footer">
            <button type="button" className="btn btn-outline-secondary" onClick={onClose}>{t('common.cancel')}</button>
            <button type="submit" className="btn btn-primary" disabled={saving}>
              {saving
                ? <><span className="spinner-border spinner-border-sm me-1" />{t('common.saving')}</>
                : <><i className="fas fa-check me-1" />{isEdit ? t('travel.entry.saveChanges') : t('travel.entry.add')}</>
              }
            </button>
          </div>
        </form>
      )}
    </Modal>
  )
}

// ── Plan View ─────────────────────────────────────────────────────────────────
function PlanParticipants({ plan, showToast, onLinked }) {
  const { t } = useI18n()
  const [bill, setBill]     = useState(null)
  const [friends, setFriends] = useState([])
  useEffect(() => {
    let alive = true
    api.get(`/api/travel/plans/${plan.id}/bill`).then(d => { if (alive && d.ok) setBill(d.bill) })
    api.get('/api/travel/friends').then(d => { if (alive && d.ok) setFriends(d.friends || []) })
    return () => { alive = false }
  }, [plan.id])
  if (!bill) return <p className="text-muted small">{t('travel.participants.loading')}</p>
  if (bill.closed_at) {
    return (
      <div className="d-flex flex-wrap align-items-center gap-2 mb-3">
        {bill.participants.map(p => (
          <span key={p} className="badge" style={{ background: '#eef2f7', color: '#334155', fontSize: '.8rem' }}>{p}</span>
        ))}
      </div>
    )
  }
  return (
    <ParticipantPicker
      planId={plan.id}
      participants={bill.participants}
      friends={friends}
      onRefresh={(b) => setBill(b)}
      onLinked={onLinked}
      showToast={showToast}
    />
  )
}

function PlanView({ plan: initPlan, onBack, showToast }) {
  const { t } = useI18n()
  const navigate = useNavigate()
  const [plan, setPlan]               = useState(initPlan)
  const [activeDay, setActiveDay]     = useState(1)
  const [entryModal, setEntryModal]   = useState(null)
  const [editingName, setEditingName] = useState(false)
  const [nameInput, setNameInput]     = useState(initPlan.name)
  const [saving, setSaving]           = useState(false)
  const [reordering, setReordering]   = useState(false)
  // Pending destructive action: { kind: 'entry', entry } | { kind: 'day', day, count }
  const [confirm, setConfirm]         = useState(null)
  const [confirmBusy, setConfirmBusy] = useState(false)
  // 'plan' = the day-by-day itinerary, 'expenses' = the trip's shared pot.
  const [view, setView]               = useState('plan')
  const [sharing, setSharing]         = useState(false)
  const phone = useMediaQuery(PHONE)
  const daysRef = useRef(null)

  // Keep the active tab in view when the strip scrolls sideways.
  useEffect(() => {
    const el = daysRef.current?.querySelector('[data-active="true"]')
    el?.scrollIntoView?.({ block: 'nearest', inline: 'nearest' })
  }, [activeDay, plan.num_days])

  // Sort: display_order first (set after a drag), then time_start for ties
  const dayEntries = plan.entries
    .filter(e => e.day_number === activeDay)
    .toSorted((a, b) => {
      if (a.display_order !== b.display_order) return a.display_order - b.display_order
      if (a.time_start && b.time_start) return a.time_start.localeCompare(b.time_start)
      if (a.time_start) return -1
      if (b.time_start) return 1
      return 0
    })

  async function saveName() {
    if (!nameInput.trim()) return
    setSaving(true)
    const d = await api.put(`/api/travel/plans/${plan.id}`, { name: nameInput.trim() })
    setSaving(false)
    if (d.ok) { setPlan(p => ({ ...p, name: nameInput.trim() })); setEditingName(false) }
    else showToast(d.error || t('travel.saveFailed'), 'danger')
  }

  async function saveToMine() {
    const d = await api.post(`/api/travel/plans/${plan.id}/save`, {})
    if (d.ok) { setPlan(p => ({ ...p, saved: true })); showToast(t('travel.savedToMine'), 'success') }
    else showToast(d.error || t('travel.saveFailed'), 'danger')
  }

  async function addDay() {
    const newNum = plan.num_days + 1
    const d = await api.put(`/api/travel/plans/${plan.id}`, { num_days: newNum })
    if (d.ok) { setPlan(p => ({ ...p, ...d.plan })); setActiveDay(newNum) }
    else showToast(d.error || t('travel.addFailed'), 'danger')
  }

  async function removeDay(day) {
    if (plan.num_days <= 1) {
      showToast(t('travel.keepOneDay'), 'warning')
      return
    }
    setConfirmBusy(true)
    // Delete every entry on that day first.
    const toDelete = plan.entries.filter(e => e.day_number === day)
    for (const entry of toDelete) {
      await api.delete(`/api/travel/plans/${plan.id}/entries/${entry.id}`)
    }
    // Then shrink the trip by one day.
    const newNum = plan.num_days - 1
    const d = await api.put(`/api/travel/plans/${plan.id}`, { num_days: newNum })
    if (d.ok) {
      // Shift the entries of later days up by one.
      for (const e of plan.entries) {
        if (e.day_number > day) {
          await api.put(`/api/travel/plans/${plan.id}/entries/${e.id}`, { day_number: e.day_number - 1 })
        }
      }
      setPlan(p => ({ ...p, ...d.plan }))
      if (activeDay > newNum) setActiveDay(newNum)
      else if (activeDay === day && activeDay > 1) setActiveDay(activeDay - 1)
      showToast(t('travel.dayDeleted', { n: day }), 'success')
    } else {
      showToast(t('travel.deleteFailed'), 'danger')
    }
    setConfirmBusy(false)
    setConfirm(null)
  }

  function onEntrySaved(entry) {
    setPlan(p => {
      const exists = p.entries.find(e => e.id === entry.id)
      return {
        ...p,
        entries: exists
          ? p.entries.map(e => e.id === entry.id ? entry : e)
          : [...p.entries, entry],
      }
    })
    showToast(entryModal?.editing ? t('travel.updated') : t('travel.added'), 'success')
  }

  async function deleteEntry(entryId) {
    setConfirmBusy(true)
    const d = await api.delete(`/api/travel/plans/${plan.id}/entries/${entryId}`)
    setConfirmBusy(false)
    setConfirm(null)
    if (d.ok) {
      setPlan(p => ({ ...p, entries: p.entries.filter(e => e.id !== entryId) }))
      showToast(t('travel.deleted'), 'success')
    } else {
      showToast(d.error || t('travel.deleteFailed'), 'danger')
    }
  }

  // Called by DayTable when drag ends — receives new ordered array for the active day
  async function handleReorder(newDayEntries) {
    // Assign fresh display_order values based on new positions
    const updated = newDayEntries.map((e, i) => ({ ...e, display_order: i }))

    // Optimistic update so the UI feels instant
    setPlan(p => ({
      ...p,
      entries: [
        ...p.entries.filter(e => e.day_number !== activeDay),
        ...updated,
      ],
    }))

    // Persist to DB
    setReordering(true)
    const orders = updated.map(e => ({ id: e.id, display_order: e.display_order }))
    const d = await api.put(`/api/travel/plans/${plan.id}/entries/reorder`, { orders })
    setReordering(false)
    if (!d.ok) showToast(t('travel.reorderFailed'), 'danger')
  }

  return (
    <div>
      {/* Plan header: back + share on one row, the name below so a long
          title never pushes the share code off a phone screen */}
      <div className="d-flex align-items-center justify-content-between gap-2 mb-2">
        <button className="btn btn-sm btn-outline-secondary tp-ibtn" onClick={onBack}>
          <i className="fas fa-arrow-left me-1" />{t('travel.myPlans')}
        </button>
        <div className="d-flex align-items-center gap-2">
          {reordering && (
            <span className="text-muted small">
              <span className="spinner-border spinner-border-sm me-1" style={{ width: 10, height: 10 }} />
              {t('travel.savingOrder')}
            </span>
          )}
          <button type="button" className="btn btn-sm btn-outline-secondary tp-ibtn"
            onClick={() => navigate(`/t/${plan.id}/journal`)}>
            <i className="fas fa-book-open me-1" aria-hidden="true" />{t('travel.openJournal')}
          </button>
          <CopyBadge planId={plan.id} />
        </div>
      </div>
      <div className="d-flex align-items-center flex-wrap gap-2 mb-3">
        {editingName ? (
          <div className="d-flex align-items-center gap-2 flex-grow-1">
            <input
              className="form-control form-control-sm fw-bold"
              style={{ maxWidth: 260, fontSize: '1.1rem' }}
              value={nameInput}
              autoFocus
              aria-label={t('travel.planName')}
              onChange={e => setNameInput(e.target.value)}
              onKeyDown={e => { if (e.key === 'Enter' && !isImeEnter(e)) saveName(); if (e.key === 'Escape') setEditingName(false) }}
            />
            <button className="btn btn-sm btn-primary tp-ibtn" onClick={saveName} disabled={saving} aria-label={t('travel.saveName')}>
              {saving ? <span className="spinner-border spinner-border-sm" /> : <i className="fas fa-check" />}
            </button>
            <button className="btn btn-sm btn-outline-secondary tp-ibtn" onClick={() => setEditingName(false)} aria-label={t('common.cancel')}>
              <i className="fas fa-times" />
            </button>
          </div>
        ) : (
          <h5
            className="mb-0 fw-bold d-flex align-items-center gap-1 min-w-0"
            style={{ cursor: 'pointer', overflowWrap: 'anywhere' }}
            onClick={() => setEditingName(true)}
            title={t('travel.editNameHint')}
          >
            {plan.name}
            <i className="fas fa-pen text-muted ms-1" style={{ fontSize: '0.7rem', opacity: 0.5 }} />
          </h5>
        )}
        {plan.is_owner ? (
          <button type="button" className={`btn btn-sm ms-auto tp-ibtn ${plan.is_public ? 'btn-primary' : 'btn-outline-primary'}`}
            onClick={() => setSharing(true)}>
            <i className="fas fa-globe me-1" aria-hidden="true" />{t(plan.is_public ? 'travel.share.isPublic' : 'travel.share.open')}
          </button>
        ) : plan.is_public && (
          <span className="ts-public ms-auto"><i className="fas fa-globe me-1" aria-hidden="true" />{t('travel.share.isPublic')}</span>
        )}
      </div>
      {sharing && (
        <TripShareDialog plan={plan} showToast={showToast} onClose={() => setSharing(false)}
          onChange={share => setPlan(p => ({ ...p, share, is_public: Boolean(share.code), public_notes: share.show_notes }))} />
      )}
      {plan.is_owner === false && !plan.saved && (
        <div className="mb-3">
          <button className="btn btn-sm btn-primary tp-ibtn" onClick={saveToMine}>
            <i className="fas fa-download me-1" />{t('travel.saveToMine')}
          </button>
        </div>
      )}
      {/* Plan / Expenses switch. A segmented control rather than a pill pair:
          the two panels below look nothing alike, and the switch should say
          which one you are in before you scroll. */}
      <div className="tp-switch" role="tablist" aria-label={t('travel.tabsLabel')}>
        {[{ k: 'members', labelKey: 'travel.tab.members', icon: 'fa-users' }, { k: 'plan', labelKey: 'travel.tab.plan', icon: 'fa-route' }, { k: 'expenses', labelKey: 'travel.tab.expenses', icon: 'fa-receipt' }].map(tab => (
          <button
            key={tab.k}
            role="tab"
            aria-selected={view === tab.k}
            className={`tp-switch__btn${view === tab.k ? ' is-on' : ''}`}
            onClick={() => setView(tab.k)}
          >
            <i className={`fas ${tab.icon}`} aria-hidden="true" />
            {t(tab.labelKey)}
          </button>
        ))}
      </div>
      <div className="tp-context">
        {view === 'plan'
          ? <>{t('travel.days', { count: plan.num_days, n: plan.num_days })}{t('common.listSep')}{t('travel.ctx.entries', { count: plan.entries.length, n: plan.entries.length })}</>
          : view === 'expenses'
            ? <>{t('travel.ctx.expenses')}</>
            : <>{t('travel.ctx.members', { count: plan.members?.length || 0, n: plan.members?.length || 0 })}</>}
      </div>
      <div className="tp-rule" />

      {view === 'members' ? (
        <div>
          <div className="d-flex flex-wrap align-items-center gap-2 mb-3">
            <MemberChips members={plan.members} showToast={showToast} />
          </div>
          <div className="text-muted small mb-1">{t('travel.membersAndParticipants')}</div>
          <PlanParticipants plan={plan} showToast={showToast}
            onLinked={() => api.get(`/api/travel/plans/${plan.id}`).then(d => { if (d.ok) setPlan(d.plan) })} />
          <p className="text-muted small mb-0">{t('travel.membersHint')}</p>
        </div>
      ) : view === 'expenses' ? (
        <ExpenseTab plan={plan} showToast={showToast} />
      ) : (
      <>
      {/* Day tabs: one row that scrolls sideways and stays pinned under the
          topbar, so a 9-day trip is still one swipe away from any day */}
      <div className="tp-days" ref={daysRef}>
        {Array.from({ length: plan.num_days }, (_, i) => i + 1).map(d => {
          const count = plan.entries.filter(e => e.day_number === d).length
          return (
            <div
              key={d}
              className={`btn btn-sm position-relative tp-day ${activeDay === d ? 'btn-primary' : 'btn-outline-secondary'}`}
              data-active={activeDay === d ? 'true' : undefined}
              role="tab" aria-selected={activeDay === d} tabIndex={0}
              onClick={() => setActiveDay(d)}
              onKeyDown={e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); setActiveDay(d) } }}
              style={{ minWidth: 72, paddingRight: plan.num_days > 1 ? '22px' : undefined }}
            >
              {t('travel.dayN', { n: d })}
              {count > 0 && (
                <span
                  className="badge ms-1"
                  style={{
                    background: activeDay === d ? 'rgba(255,255,255,.3)' : '#e2e8f0',
                    color: activeDay === d ? '#fff' : '#64748b',
                    fontSize: '0.65rem',
                  }}
                >
                  {count}
                </span>
              )}

            </div>
          )
        })}
        {plan.num_days < 30 && (
          <button className="btn btn-sm btn-outline-primary tp-ibtn" onClick={addDay} title={t('travel.addDay')} aria-label={t('travel.addDay')}>
            <i className="fas fa-plus" />
          </button>
        )}
      </div>

      {/* Day content card */}
      <div className="card shadow-sm border-0 mt-0">
        <div className="card-body p-0">
          <DayTable
            entries={dayEntries}
            phone={phone}
            onEdit={e => setEntryModal({ editing: e })}
            onDelete={e => setConfirm({ kind: 'entry', entry: e })}
            onReorder={handleReorder}
          />
        </div>
        {/* The actions sit apart from the itinerary itself: a hairline, a
            tinted strip and a vertical rule keep "add" and "delete this day"
            from reading as another row of the schedule. */}
        <div className="tp-day-actions">
          <button
            className="btn btn-sm btn-outline-primary tp-day-btn"
            onClick={() => setEntryModal({ editing: null })}
          >
            <i className="fas fa-plus me-1" aria-hidden="true" />{t('travel.addEntry')}
          </button>
          {plan.num_days > 1 && (
            <button
              className="btn btn-sm btn-outline-danger tp-day-btn"
              onClick={() => setConfirm({ kind: 'day', day: activeDay, count: dayEntries.length })}
            >
              <i className="fas fa-trash me-1" aria-hidden="true" />{t('travel.deleteDay')}
            </button>
          )}
        </div>
      </div>

      {entryModal && (
        <EntryModal
          planId={plan.id}
          dayNumber={activeDay}
          entry={entryModal.editing}
          notesPublic={plan.public_notes}
          onClose={() => setEntryModal(null)}
          onSaved={onEntrySaved}
          showToast={showToast}
        />
      )}

      {confirm?.kind === 'entry' && (
        <ConfirmDialog
          title={t('travel.confirm.entryTitle')}
          itemName={confirm.entry.name}
          message={t('common.cannotUndo')}
          confirmLabel={t('common.delete')}
          cancelLabel={t('common.cancel')}
          busy={confirmBusy}
          onConfirm={() => deleteEntry(confirm.entry.id)}
          onClose={() => setConfirm(null)}
        />
      )}
      {confirm?.kind === 'day' && (
        <ConfirmDialog
          title={t('travel.confirm.dayTitle', { n: confirm.day })}
          itemName={t('travel.dayN', { n: confirm.day })}
          message={confirm.count > 0
            ? t('travel.confirm.dayMsg', { count: confirm.count, n: confirm.count })
            : t('travel.confirm.dayMsgEmpty')}
          confirmLabel={t('travel.deleteDay')}
          cancelLabel={t('common.cancel')}
          busy={confirmBusy}
          onConfirm={() => removeDay(confirm.day)}
          onClose={() => setConfirm(null)}
        />
      )}
      </>
      )}
    </div>
  )
}

// ── Plan Expenses (the plan's own bill) ──────────────────────────
// Same math the Bill Split page uses — one settlement algorithm, so a trip's
// numbers and a standalone bill's numbers cannot disagree.
function calcSettlement(participants, expenses) {
  const actualSet = new Set()
  expenses.forEach(({ paidBy, splitAmong }) => {
    if (paidBy) actualSet.add(paidBy)
    splitAmong.forEach(p => actualSet.add(p))
  })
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
  const creditors = [], debtors = []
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

/* Participant picker: names must resolve to friends or existing trip members. */
function ParticipantPicker({ planId, participants, friends, onRefresh, onLinked, showToast }) {
  const { t } = useI18n()
  const [name, setName] = useState('')
  const [busy, setBusy] = useState(false)
  const [open, setOpen] = useState(false)

  async function add() {
    const n = name.trim()
    if (!n) return
    if (participants.includes(n)) { showToast(t('travel.participants.duplicate'), 'warning'); return }
    setBusy(true)
    const d = await api.post(`/api/travel/plans/${planId}/bill/participants`, { name: n })
    setBusy(false)
    if (d.ok) {
      setName('')
      onRefresh(d.bill)
      if (d.linked && onLinked) onLinked()
    }
    else showToast(d.error || t('travel.addFailed'), 'danger')
  }

  async function remove(p) {
    const d = await api.delete(`/api/travel/plans/${planId}/bill/participants/${encodeURIComponent(p)}`)
    if (d.ok) onRefresh(d.bill)
    else showToast(d.error || t('travel.deleteFailed'), 'danger')
  }

  return (
    <div className="d-flex flex-wrap align-items-center gap-2 mb-3">
      {participants.map(p => (
        <span key={p} className="badge d-inline-flex align-items-center gap-1"
          style={{ background: '#eef2f7', color: '#334155', fontWeight: 500, fontSize: '.8rem', padding: '.4em .6em' }}>
          {p}
          <button className="btn btn-link btn-sm p-0 text-danger tp-ibtn" style={{ lineHeight: 1 }}
            onClick={() => remove(p)} title={t('travel.participants.remove', { name: p })} aria-label={t('travel.participants.remove', { name: p })}>
            <i className="fas fa-times" style={{ fontSize: '.6rem' }} />
          </button>
        </span>
      ))}
      <div className="tp-picker input-group input-group-sm" style={{ maxWidth: 240 }}>
        <input
          className="form-control"
          placeholder={t('travel.participants.placeholder')}
          value={name}
          autoComplete="off"
          onFocus={() => setOpen(true)}
          onChange={e => { setName(e.target.value); setOpen(true) }}
          onKeyDown={e => { if (e.key === 'Enter' && !isImeEnter(e)) { e.preventDefault(); add(); setOpen(false) } }}
        />
        <button className="btn btn-outline-secondary tp-ibtn" type="button"
          onClick={() => setOpen(o => !o)} aria-label={t('travel.participants.pickFriend')}>
          <i className={`fas fa-chevron-${open ? 'up' : 'down'}`} style={{ fontSize: '.7rem' }} />
        </button>
        <button className="btn btn-outline-primary tp-ibtn" onClick={add} disabled={busy} aria-label={t('travel.participants.add')}>
          <i className="fas fa-plus" />
        </button>
        {open && (() => {
          const q = name.trim()
          const options = friends.filter(f => {
            const dedupKey = f.display_name || f.username   // unique per friend
            if (participants.includes(dedupKey) || participants.includes(f.username)) return false
            return !q || dedupKey.includes(q) || (f.username || '').includes(q)
          })
          return (
            <div className="tp-picker__panel" role="listbox" aria-label={t('travel.participants.friends')}>
              {options.length === 0
                ? <div className="tp-picker__empty">{q ? t('travel.participants.noMatch') : t('travel.participants.noFriends')}</div>
                : options.map(f => {
                    const dn = f.display_name || t('common.member')
                    return (
                      <button key={f.username} type="button" role="option" className="tp-picker__opt"
                        onMouseDown={e => e.preventDefault()}
                        onClick={() => { setName(dn); setOpen(false) }}>
                        {dn}
                      </button>
                    )
                  })}
            </div>
          )
        })()}
      </div>
    </div>
  )
}

function ExpenseTab({ plan, showToast }) {
  const { t, fmt } = useI18n()
  const [bill, setBill]       = useState(null)
  const [loading, setLoading] = useState(true)
  const [adding, setAdding]   = useState(false)
  const [editing, setEditing] = useState(null)
  const [form, setForm]       = useState({ desc: '', amount: '', paidBy: '', splitAmong: [] })
  const [saving, setSaving]   = useState(false)
  const [showDetail, setShowDetail] = useState(false)

  useEffect(() => {
    let alive = true
    api.get(`/api/travel/plans/${plan.id}/bill`).then(d => {
      if (!alive) return
      if (d.ok) {
        setBill(d.bill)
        setForm(f => ({ ...f, paidBy: d.bill.participants[0] || '', splitAmong: [...d.bill.participants] }))
      } else showToast(d.error || t('travel.exp.loadFailed'), 'danger')
      setLoading(false)
    })
    return () => { alive = false }
  }, [plan.id])

  function applyBill(b) {
    setBill(b)
    setForm(f => ({
      ...f,
      paidBy: b.participants.includes(f.paidBy) ? f.paidBy : (b.participants[0] || ''),
      splitAmong: f.splitAmong.filter(p => b.participants.includes(p)),
    }))
  }

  function toggleSplit(p) {
    setForm(f => ({
      ...f,
      splitAmong: f.splitAmong.includes(p) ? f.splitAmong.filter(x => x !== p) : [...f.splitAmong, p],
    }))
  }

  async function submit() {
    if (!form.desc.trim()) { showToast(t('travel.exp.descRequired'), 'danger'); return }
    const amt = parseFloat(form.amount)
    if (!amt || amt <= 0) { showToast(t('travel.exp.amountRequired'), 'danger'); return }
    if (!form.paidBy) { showToast(t('travel.exp.payerRequired'), 'danger'); return }
    if (!form.splitAmong.length) { showToast(t('travel.exp.splitRequired'), 'danger'); return }
    setSaving(true)
    const d = await api.post(`/api/travel/plans/${plan.id}/bill/expenses`, {
      desc: form.desc.trim(), amount: amt, paidBy: form.paidBy, splitAmong: form.splitAmong,
    })
    setSaving(false)
    if (d.ok) {
      applyBill(d.bill)
      setForm(f => ({ ...f, desc: '', amount: '' }))
      setAdding(false)
      showToast(t('travel.exp.recorded'), 'success')
    } else showToast(d.error || t('travel.addFailed'), 'danger')
  }

  async function deleteExpense(id) {
    const d = await api.delete(`/api/travel/plans/${plan.id}/bill/expenses/${id}`)
    if (d.ok) applyBill(d.bill)
    else showToast(d.error || t('travel.deleteFailed'), 'danger')
  }

  if (loading) return <p className="text-muted small">{t('common.loading')}</p>
  if (!bill) return <p className="text-muted small">{t('travel.exp.unavailable')}</p>

  const total = bill.expenses.reduce((s, e) => s + (parseFloat(e.amount) || 0), 0)

  return (
    <div>
      <div className="exp-pies">
        <ExpensePie expenses={bill.expenses} by="category" title={t('travel.exp.byCategory')} />
        <ExpensePie expenses={bill.expenses} by="paidBy" title={t('travel.exp.byPayer')} />
      </div>
      {bill.closed_at && (
        <div className="alert alert-secondary py-2 small mb-3">
          <i className="fas fa-lock me-1" />{t('travel.exp.closed', { date: fmt.date(bill.closed_at) })}
        </div>
      )}
      <div className="d-flex justify-content-end mb-2">
        {!bill.closed_at && bill.participants.length >= 2 && !adding && (
          <button className="btn btn-sm btn-primary" onClick={() => setAdding(true)}>
            <i className="fas fa-plus me-1" />{t('travel.exp.addOne')}
          </button>
        )}
      </div>

      {bill.participants.length < 2 && (
        <div className="alert alert-warning py-2 small mb-3">{t('travel.exp.needTwo')}</div>
      )}

      {adding && (
        <ExpenseForm participants={bill.participants}
          onSubmit={async (payload) => {
            const d = await api.post(`/api/travel/plans/${plan.id}/bill/expenses`, payload)
            if (d.ok) { applyBill(d.bill); setAdding(false); showToast(t('travel.exp.recorded'), 'success') }
            return d
          }}
          onCancel={() => setAdding(false)} />
      )}
      {editing && (
        <ExpenseForm key={editing.id} participants={bill.participants} expense={editing}
          onSubmit={async (payload) => {
            const d = await api.put(`/api/travel/plans/${plan.id}/bill/expenses/${editing.id}`, payload)
            if (d.ok) { applyBill(d.bill); setEditing(null); showToast(t('travel.updated'), 'success') }
            return d
          }}
          onCancel={() => setEditing(null)} />
      )}

      <section className="exp-detail">
        <button type="button" className="exp-detail__head" aria-expanded={showDetail}
          onClick={() => setShowDetail(v => !v)}>
          <span className="exp-detail__title">{t('travel.exp.detail')}</span>
          <span className="exp-detail__meta">{t('travel.exp.meta', { count: bill.expenses.length, n: bill.expenses.length, total: fmt.money(total) })}</span>
          <i className={`fas fa-chevron-${showDetail ? 'up' : 'down'}`} aria-hidden="true" />
        </button>
        {showDetail && (bill.expenses.length === 0 ? (
          <p className="text-muted small mb-0 px-1">{t('travel.exp.none')}</p>
        ) : (
        <div className="exp-detail__body">
        <ExpenseDateGroups expenses={bill.expenses} renderRow={e => {
            const share = fmt.money(roundCents(parseFloat(e.amount) / (e.splitAmong.length || 1)))
            return (
              <div key={e.id} className="card border-0 shadow-sm" style={{ borderRadius: 10 }}>
                <div className="card-body py-2 px-3 d-flex align-items-start gap-3">
                  <div style={{ flex: 1 }}>
                    <strong style={{ fontSize: '.9rem' }}>{e.desc}</strong>
                    <span className="badge ms-2 align-middle"
                      style={{ background: `${categoryColor(e.category)}1a`, color: categoryColor(e.category), fontWeight: 500 }}>
                      {t(categoryLabelKey(e.category))}
                    </span>
                    <div className="text-muted small mt-1">
                      {e.spentAt && <span className="me-2"><i className="fas fa-calendar me-1" />{fmt.date(e.spentAt)}</span>}
                      <span className="me-2"><i className="fas fa-user me-1" />{t('travel.exp.paidBy', { name: e.paidBy })}</span>
                      <span><i className="fas fa-users me-1" />{t('travel.exp.splitAmong', { names: e.splitAmong.join(t('common.listSep')), share })}</span>
                    </div>
                  </div>
                  <div className="d-flex flex-column align-items-end">
                    <strong style={{ fontSize: '1rem', color: '#3b82f6' }}>{fmt.money(parseFloat(e.amount))}</strong>
                    {!bill.closed_at && (
                      <div className="d-flex align-items-center gap-2">
                        <button className="btn btn-link btn-sm p-0 text-secondary tp-ibtn" style={{ fontSize: '.75rem' }}
                          onClick={() => { setAdding(false); setEditing(e) }} aria-label={t('travel.exp.editThis')}>
                          <i className="fas fa-pen" />
                        </button>
                        <button className="btn btn-link btn-sm p-0 text-danger tp-ibtn" style={{ fontSize: '.75rem' }}
                          onClick={() => deleteExpense(e.id)} aria-label={t('travel.exp.deleteThis')}>
                          <i className="fas fa-trash" />
                        </button>
                      </div>
                    )}
                  </div>
                </div>
              </div>
            )
        }} />
        </div>
        ))}
      </section>

      <div className="mt-4">
        <SettlementList bill={bill} base={`/api/travel/plans/${plan.id}`}
          onChanged={applyBill} showToast={showToast} />
      </div>

    </div>
  )
}

// ── Home (landing) ────────────────────────────────────────────────────────────
function PlanHome({ onOpenPlan, openingId, showToast }) {
  const { t } = useI18n()
  const [myPlans, setMyPlans]         = useState([])
  const [loadingMy, setLoadingMy]     = useState(true)
  const [creating, setCreating]       = useState(false)
  const [newName, setNewName]         = useState('')
  const [loadId, setLoadId]           = useState('')
  const [showCreate, setShowCreate]   = useState(false)
  const [confirmPlan, setConfirmPlan] = useState(null)
  const [deleting, setDeleting]       = useState(false)
  const loadingPlan = !!openingId

  useEffect(() => {
    api.get('/api/travel/my').then(d => {
      if (d.ok) setMyPlans(d.plans)
      setLoadingMy(false)
    })
  }, [])

  async function handleCreate(e) {
    e.preventDefault()
    if (!newName.trim()) return
    setCreating(true)
    const d = await api.post('/api/travel/plans', { name: newName.trim() })
    setCreating(false)
    if (d.ok) onOpenPlan(d.plan)
    else showToast(d.error || t('travel.createFailed'), 'danger')
  }

  async function handleLoad(e) {
    e.preventDefault()
    const id = loadId.trim().toUpperCase()
    if (!id) return
    onOpenPlan({ id }, t('travel.notFound'))
  }

  async function deletePlan(plan) {
    setDeleting(true)
    const d = await api.delete(`/api/travel/plans/${plan.id}`)
    setDeleting(false)
    setConfirmPlan(null)
    if (d.ok) {
      setMyPlans(prev => prev.filter(p => p.id !== plan.id))
      showToast(t('travel.deleted'), 'success')
    } else {
      showToast(d.error || t('travel.deleteFailed'), 'danger')
    }
  }

  return (
    <div className="d-flex flex-column gap-3">
      <div>
        <div className="card shadow-sm h-100 border-0">
          <div className="card-body">
            <h6 className="fw-bold mb-3">
              <i className="fas fa-plus-circle text-primary me-2" />{t('travel.home.createTitle')}
            </h6>
            {showCreate ? (
              <form onSubmit={handleCreate} className="d-flex flex-column gap-2">
                <input
                  className="form-control" autoFocus
                  placeholder={t('travel.home.namePlaceholder')}
                  value={newName} onChange={e => setNewName(e.target.value)}
                />
                <div className="d-flex gap-2">
                  <button className="btn btn-primary flex-grow-1" type="submit" disabled={creating}>
                    {creating ? <span className="spinner-border spinner-border-sm" /> : <><i className="fas fa-map me-1" />{t('travel.home.create')}</>}
                  </button>
                  <button className="btn btn-outline-secondary" type="button" onClick={() => { setShowCreate(false); setNewName('') }}>{t('common.cancel')}</button>
                </div>
              </form>
            ) : (
              <button className="btn btn-primary w-100" onClick={() => setShowCreate(true)}>
                <i className="fas fa-plus me-2" />{t('travel.home.newPlan')}
              </button>
            )}

            <hr />

            <h6 className="fw-bold mb-3">
              <i className="fas fa-share-alt text-success me-2" />{t('travel.home.loadShared')}
            </h6>
            <form onSubmit={handleLoad} className="d-flex gap-2">
              <input
                className="form-control font-monospace text-uppercase"
                placeholder={t('travel.home.idPlaceholder')}
                value={loadId}
                onChange={e => setLoadId(e.target.value.toUpperCase())}
                maxLength={8}
                style={{ letterSpacing: 2 }}
              />
              <button className="btn btn-success" type="submit" disabled={loadingPlan || !loadId.trim()}>
                {loadingPlan ? <span className="spinner-border spinner-border-sm" /> : <i className="fas fa-arrow-right" />}
              </button>
            </form>
          </div>
        </div>
      </div>

      <div>
        <div className="card shadow-sm border-0 h-100">
          <div className="card-header bg-transparent fw-semibold border-0 pb-0">
            <i className="fas fa-suitcase text-primary me-2" />{t('travel.myPlans')}
          </div>
          <div className="card-body pt-2 p-0">
            {loadingMy ? (
              <div className="text-center py-4 text-muted"><span className="spinner-border spinner-border-sm" /></div>
            ) : myPlans.length === 0 ? (
              <div className="text-center py-5 text-muted small">
                <i className="fas fa-plane fa-2x mb-2 d-block" style={{ opacity: 0.2 }} />
                {t('travel.home.empty')}
              </div>
            ) : (
              <div className="list-group list-group-flush">
                {myPlans.map(p => (
                  <div
                    key={p.id}
                    className="list-group-item list-group-item-action d-flex align-items-center gap-2 py-2 px-3 tp-plan"
                    style={{ cursor: loadingPlan ? 'progress' : 'pointer', opacity: openingId && openingId !== p.id ? 0.6 : 1 }}
                    aria-busy={openingId === p.id || undefined}
                    onClick={() => { if (!loadingPlan) onOpenPlan(p) }}
                  >
                    <div className="flex-grow-1 min-w-0" style={{ minWidth: 0 }}>
                      <div className="fw-medium text-truncate">{p.name}</div>
                      <div className="text-muted small d-flex align-items-center gap-2">
                        <span><i className="fas fa-calendar-alt me-1" style={{ opacity: 0.4 }} />{t('travel.days', { count: p.num_days, n: p.num_days })}</span>
                        <span><i className="fas fa-key me-1" style={{ opacity: 0.4 }} /><code style={{ fontSize: '0.7rem', letterSpacing: 1 }}>{p.id}</code></span>
                      </div>
                    </div>
                    {openingId === p.id && <span className="spinner-border spinner-border-sm text-muted flex-shrink-0" aria-label={t('travel.opening')} />}
                    <button
                      className="btn btn-xs btn-outline-danger flex-shrink-0 tp-ibtn"
                      style={{ fontSize: '.7rem', padding: '2px 7px' }}
                      onClick={e => { e.stopPropagation(); setConfirmPlan(p) }}
                      aria-label={t('travel.home.deletePlanAria', { name: p.name })}
                    ><i className="fas fa-trash" /></button>
                  </div>
                ))}
              </div>
            )}
          </div>
        </div>
      </div>

      {confirmPlan && (
        <ConfirmDialog
          title={t('travel.confirm.planTitle')}
          itemName={confirmPlan.name}
          message={t('travel.confirm.planMsg')}
          confirmLabel={t('travel.confirm.planBtn')}
          cancelLabel={t('common.cancel')}
          busy={deleting}
          onConfirm={() => deletePlan(confirmPlan)}
          onClose={() => setConfirmPlan(null)}
        />
      )}
    </div>
  )
}

// ── Main Page ─────────────────────────────────────────────────────────────────
export default function TravelPlanner() {
  const { t } = useI18n()
  const [view, setView]   = useState('home')
  const [plan, setPlan]   = useState(null)
  const [toast, setToast] = useState(null)
  const [openingId, setOpeningId] = useState(null)
  const location = useLocation()
  const toastTimer = useRef(null)

  function showToast(msg, type = 'success') {
    clearTimeout(toastTimer.current)
    setToast({ msg, type })
    toastTimer.current = setTimeout(() => setToast(null), 2600)
  }

  function openPlan(p, notFoundMsg = t('travel.loadFailed')) {
    // Always fetch from API — my-plans list returns entries:[] regardless of real data
    setOpeningId(p.id)
    api.get(`/api/travel/plans/${p.id}`).then(d => {
      setOpeningId(null)
      if (d.ok) { setPlan(d.plan); setView('plan') }
      else showToast(d.error && d.status !== 404 ? d.error : notFoundMsg, 'danger')
    })
  }

  // Auto-load if URL contains ?join=CODE
  useEffect(() => {
    const code = new URLSearchParams(window.location.search).get('join')
    if (code) {
      openPlan({ id: code.toUpperCase() })
      if (location.state?.copied) showToast(t('travel.shared.copied'))
      // Clean the URL without triggering a navigation
      window.history.replaceState({}, '', window.location.pathname)
    }
  }, []) // eslint-disable-line react-hooks/exhaustive-deps

  return (
    <div className="page-shell page-shell--narrow" style={{ '--page-body-max': '960px' }}>
      <Toast toast={toast} />
      <PageHead title={t('nav.travel')} icon={pageIcon('/travel')} />
      {view === 'home' && <PlanHome onOpenPlan={openPlan} openingId={openingId} showToast={showToast} />}
      {view === 'plan' && plan && (
        <PlanView plan={plan} onBack={() => { setView('home'); setPlan(null) }} showToast={showToast} />
      )}
    </div>
  )
}
