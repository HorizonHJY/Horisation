import React, { useState, useEffect, useRef } from 'react'
import { pageIcon } from '../nav'
import PageShell from '../components/PageShell'
import { useNavigate } from 'react-router-dom'
import { api } from '../api'
import { useAuth } from '../App'
import HandLoader from '../components/HandLoader'
import ModuleShell, { useToast, SearchBox } from '../components/ModuleShell'
import { useI18n, usePageTitle, errText } from '../i18n'

/* Tasks — the bounty board: requests ("need help", with a bounty) and
   offers ("I can help", with the helper's own fee, 0 = free / negotiable).
   Every UI string comes from tasks.* / common.*. Category and status are
   codes shared with the server; their text lives under tasks.category.<slug>
   and tasks.status.<code>. A task's title, description and location are the
   poster's own words and stay as typed. */

/* Category codes with their icon and colour; the label comes from the
   dictionary by slug. */
const TASK_CATEGORIES = [
  { slug: 'grocery',      icon: 'fa-shopping-basket',    color: '#27ae60' },
  { slug: 'airport',      icon: 'fa-plane-departure',    color: '#2d7dd2' },
  { slug: 'delivery',     icon: 'fa-box',                color: '#e67e22' },
  { slug: 'pet',          icon: 'fa-paw',                color: '#8e44ad' },
  { slug: 'moving',       icon: 'fa-truck-moving',       color: '#c0392b' },
  { slug: 'tech_support', icon: 'fa-wrench',             color: '#2c3e50' },
  { slug: 'tutoring',     icon: 'fa-chalkboard-teacher', color: '#16a085' },
  { slug: 'other',        icon: 'fa-ellipsis-h',         color: '#7f8c8d' },
]

const CATEGORY_MAP = Object.fromEntries(TASK_CATEGORIES.map(c => [c.slug, c]))
const categoryLabel = (t, slug) => t(`tasks.category.${CATEGORY_MAP[slug] ? slug : 'other'}`)

// The two kinds of post, with their label key and badge tone. A row from a
// server that does not send a kind yet is a request.
const TASK_KINDS = [
  { code: 'request', labelKey: 'tasks.kind.request', tone: 'info',     icon: 'fa-hand-paper' },
  { code: 'offer',   labelKey: 'tasks.kind.offer',   tone: 'interest', icon: 'fa-hands-helping' },
]
const kindOf = (task) => TASK_KINDS.find(k => k.code === task.kind) || TASK_KINDS[0]
const isOffer = (task) => kindOf(task).code === 'offer'

const EMPTY_FORM = {
  kind: 'request',
  title: '', description: '', category: 'grocery',
  bounty: '', location: '', due_date: '',
}

const STATUS_CODES = ['open', 'in_progress', 'completed', 'cancelled']
const STATUS_CONFIG = {
  open:         { color: 'var(--success-text)', bg: 'rgba(39,174,96,0.08)' },
  in_progress:  { color: 'var(--warning-text)', bg: 'rgba(230,126,34,0.08)' },
  completed:    { color: 'var(--text-muted)',   bg: 'rgba(127,140,141,0.08)' },
  cancelled:    { color: 'var(--danger-text)',  bg: 'rgba(192,57,43,0.08)' },
  closed:       { color: 'var(--badge-neutral-fg)', bg: 'var(--badge-neutral-bg)' },
}
const statusLabel = (t, task) => {
  // An offer is a standing service: available or closed, never "taken".
  if (isOffer(task)) return t(task.status === 'closed' ? 'tasks.status.closed' : 'tasks.status.available')
  return t(`tasks.status.${STATUS_CODES.includes(task.status) ? task.status : 'open'}`)
}

/** The money field: a request needs a bounty, an offer may leave its fee
 *  blank. Returns the number to send, or null when it is not valid. */
function parseAmount(form) {
  if (isOffer(form) && !String(form.bounty).trim()) return 0
  const n = Number(form.bounty)
  return form.bounty === '' || Number.isNaN(n) || n < 0 ? null : n
}

/** Date-only strings (YYYY-MM-DD) are pinned to UTC noon so the Chicago
 *  formatter never slides them back a day. */
const dayISO = (s) => (/^\d{4}-\d{2}-\d{2}$/.test(s || '') ? `${s}T12:00:00Z` : s)


/* ── Category Badge ────────────────────────────────────────────────── */
function CategoryBadge({ slug, style }) {
  const { t } = useI18n()
  const cat = CATEGORY_MAP[slug] || CATEGORY_MAP.other
  return (
    <span style={{
      display: 'inline-flex', alignItems: 'center', gap: 3,
      fontSize: '.7rem', fontWeight: 500,
      padding: '2px 10px', borderRadius: 20,
      background: `${cat.color}18`,
      color: cat.color,
      ...style,
    }}>
      <i className={`fas ${cat.icon}`} style={{ fontSize: '.65rem' }} aria-hidden="true" />
      {categoryLabel(t, slug)}
    </span>
  )
}


/* ── Avatar ──────────────────────────────────────────────────────────── */
function PosterAvatar({ username, displayName, avatarUrl, size = 28, onClick }) {
  const style = {
    width: size, height: size, borderRadius: '50%', flexShrink: 0,
    cursor: onClick ? 'pointer' : 'default',
  }
  if (avatarUrl) return (
    <img src={avatarUrl} alt={displayName} style={{ ...style, objectFit: 'cover' }} onClick={onClick} />
  )
  return (
    <div style={{
      ...style,
      background: 'var(--accent-solid)', color: '#fff',
      display: 'flex', alignItems: 'center', justifyContent: 'center',
      fontWeight: 700, fontSize: size * 0.4,
    }} onClick={onClick}>
      {(displayName || username)?.[0]?.toUpperCase() || '?'}
    </div>
  )
}


/* ── Task Card ──────────────────────────────────────────────────────── */
function TaskCard({ task, currentUser, onEdit, onDelete, onInProgress, onComplete, onOfferStatus, onPosterClick, onMessage }) {
  const { t, fmt } = useI18n()
  const isMine = task.poster_username === currentUser
  const cat    = CATEGORY_MAP[task.category] || CATEGORY_MAP.other
  const statusCfg = STATUS_CONFIG[task.status] || STATUS_CONFIG.open
  const kind   = kindOf(task)
  const offer  = isOffer(task)

  return (
    <div className="market-card" style={{ position: 'relative' }}>
      <span className={`badge-pill badge-pill--${kind.tone}`} style={{ position: 'absolute', top: 8, left: 8, zIndex: 2, lineHeight: '18px' }} data-task-kind={kind.code}>
        {t(kind.labelKey)}
      </span>

      {/* Status badge */}
      <span style={{
        position: 'absolute', top: 8, right: 8,
        fontSize: '.65rem', fontWeight: 600, lineHeight: '18px',
        padding: '2px 8px', borderRadius: 12,
        background: statusCfg.bg, color: statusCfg.color,
        zIndex: 2,
      }}>
        {statusLabel(t, task)}
      </span>

      {/* Icon header */}
      <div style={{
        width: '100%',
        aspectRatio: '4 / 3',
        background: `${cat.color}0d`,
        borderRadius: 'var(--radius-sm)',
        display: 'flex', alignItems: 'center', justifyContent: 'center',
        border: '1px solid var(--border-soft)',
        position: 'relative', overflow: 'hidden',
      }}>
        <i className={`fas ${cat.icon}`} style={{
          fontSize: '2.8rem', color: `${cat.color}40`,
        }} aria-hidden="true" />
      </div>

      {/* Title */}
      <div className="market-card__title" title={task.title}>
        {task.title}
      </div>

      {/* Category + Bounty */}
      <div style={{ display: 'flex', flexWrap: 'wrap', justifyContent: 'space-between', alignItems: 'center', gap: 4 }}>
        <CategoryBadge slug={task.category} />
        {offer && !task.bounty ? (
          <span style={{ fontSize: '.78rem', fontWeight: 600, color: 'var(--text-secondary)' }}>
            {t('tasks.card.freeNegotiable')}
          </span>
        ) : (
          <span style={{
            fontFamily: 'var(--font-display)',
            fontWeight: 700,
            fontSize: '1.15rem',
            color: cat.color,
            letterSpacing: '-0.01em',
          }}>
            ${task.bounty}
          </span>
        )}
      </div>

      {/* Description */}
      {/* No grow: stretched past two lines, the clamp shows half a third one. */}
      <p className="market-card__desc" style={{ flexGrow: 0 }}>{task.description}</p>

      {/* Location / Due date */}
      {(task.location || task.due_date) && (
        <div style={{ fontSize: '.7rem', color: 'var(--text-muted)', display: 'flex', gap: 12, marginBottom: 4 }}>
          {task.location && (
            <span><i className="fas fa-map-marker-alt me-1" aria-hidden="true" />{task.location}</span>
          )}
          {task.due_date && (
            <span><i className="far fa-calendar-alt me-1" aria-hidden="true" />{t(offer ? 'tasks.card.until' : 'tasks.card.due', { date: fmt.date(dayISO(task.due_date)) })}</span>
          )}
        </div>
      )}

      <hr className="market-card__divider" style={{ margin: 'auto 0 6px' }} />

      {/* Poster */}
      <div
        style={{ display: 'flex', alignItems: 'center', gap: 6, cursor: 'pointer' }}
        onClick={() => onPosterClick?.(task)}
      >
        <PosterAvatar
          username={task.poster_username}
          displayName={task.poster_display}
          avatarUrl={task.poster_avatar}
          size={22}
        />
        <span style={{ fontSize: '.72rem', fontWeight: 500 }}>
          {task.poster_display || task.poster_username}
        </span>
        <span style={{ fontSize: '.65rem', color: 'var(--text-muted)', marginLeft: 'auto' }}>
          {fmt.date(task.created_at)}
        </span>
      </div>

      {/* Actions */}
      <div className="market-card__action">
        {!isMine && (
          <button type="button" className="market-card__btn market-card__btn--reach" onClick={() => onMessage(task)}
            aria-label={t('tasks.card.messageAria', { name: task.poster_display || t('common.member') })}>
            <i className="fas fa-paper-plane" aria-hidden="true" />{t('tasks.card.message')}
          </button>
        )}
        {isMine && offer && (
          <>
            {task.status === 'closed' ? (
              <button type="button" className="market-card__btn" onClick={() => onOfferStatus(task.id, 'reopen')}>
                <i className="fas fa-undo" aria-hidden="true" />{t('tasks.card.reopenOffer')}
              </button>
            ) : (
              <button type="button" className="market-card__btn" onClick={() => onOfferStatus(task.id, 'close')}>
                <i className="fas fa-pause" aria-hidden="true" />{t('tasks.card.closeOffer')}
              </button>
            )}
            <button type="button" className="market-card__btn market-card__btn--edit" onClick={() => onEdit(task)} aria-label={t('tasks.card.editAria', { title: task.title })}>
              <i className="fas fa-pen" aria-hidden="true" />
            </button>
            <button type="button" className="market-card__btn market-card__btn--danger" onClick={() => onDelete(task.id)} aria-label={t('tasks.card.deleteAria', { title: task.title })}>
              <i className="fas fa-trash" aria-hidden="true" />
            </button>
          </>
        )}
        {isMine && !offer && task.status === 'open' && (
          <>
            <button className="market-card__btn" onClick={() => onInProgress(task.id)}>
              <i className="fas fa-play" aria-hidden="true" />{t('tasks.card.start')}
            </button>
            <button className="market-card__btn market-card__btn--edit" onClick={() => onEdit(task)} aria-label={t('tasks.card.editAria', { title: task.title })}>
              <i className="fas fa-pen" aria-hidden="true" />
            </button>
            <button className="market-card__btn market-card__btn--danger" onClick={() => onDelete(task.id)} aria-label={t('tasks.card.deleteAria', { title: task.title })}>
              <i className="fas fa-trash" aria-hidden="true" />
            </button>
          </>
        )}
        {isMine && !offer && task.status === 'in_progress' && (
          <>
            <button className="market-card__btn" style={{ color: 'var(--success-text)', borderColor: 'rgba(39,174,96,0.3)' }}
              onClick={() => onComplete(task.id)}>
              <i className="fas fa-check-circle" aria-hidden="true" />{t('tasks.card.complete')}
            </button>
            <button className="market-card__btn market-card__btn--danger" onClick={() => onDelete(task.id)} aria-label={t('tasks.card.deleteAria', { title: task.title })}>
              <i className="fas fa-trash" aria-hidden="true" />
            </button>
          </>
        )}
        {isMine && !offer && task.status === 'completed' && (
          <span style={{ fontSize: '.7rem', color: 'var(--text-muted)', padding: '4px 0' }}>
            <i className="fas fa-check-circle me-1" style={{ color: '#27ae60' }} aria-hidden="true" />{t('tasks.card.closed')}
          </span>
        )}
      </div>
    </div>
  )
}


/* ── Edit/Detail Modal ──────────────────────────────────────────────── */
function TaskEditModal({ task, onClose, onSave, categories }) {
  const { t } = useI18n()
  const offer = isOffer(task)
  const [form, setForm] = useState({
    kind:        task.kind,   // fixed once posted; only read here
    title:       task.title,
    description: task.description,
    category:    task.category,
    bounty:      String(task.bounty),
    location:    task.location || '',
    due_date:    task.due_date || '',
  })
  const [saving, setSaving] = useState(false)
  // Dictionary key so a language switch re-translates the message.
  const [err, setErr]       = useState(null)

  const handleSubmit = async (e) => {
    e.preventDefault()
    if (!form.title.trim())       return setErr('tasks.form.errTitle')
    if (!form.description.trim()) return setErr('tasks.form.errDescription')
    const bounty = parseAmount(form)
    if (bounty === null) return setErr(offer ? 'tasks.form.errFee' : 'tasks.form.errBounty')

    setSaving(true)
    await onSave(task.id, {
      title:       form.title.trim(),
      description: form.description.trim(),
      category:    form.category,
      bounty,
      location:    form.location.trim(),
      due_date:    form.due_date.trim(),
    })
    setSaving(false)
  }

  return (
    <div className="modal show d-block" style={{ background: 'rgba(0,0,0,.45)' }} onClick={onClose}>
      <div className="modal-dialog modal-dialog-centered" onClick={e => e.stopPropagation()}>
        <div className="modal-content">
          <form onSubmit={handleSubmit}>
            <div className="modal-header">
              <h5 className="modal-title fw-semibold">
                <i className="fas fa-edit me-2" style={{ color: '#e67e22' }} aria-hidden="true" />{t(offer ? 'tasks.edit.offerTitle' : 'tasks.edit.title')}
              </h5>
              <button type="button" className="btn-close" onClick={onClose} aria-label={t('common.close')} />
            </div>
            <div className="modal-body">
              {err && <div className="alert alert-danger py-2 small" role="alert">{t(err)}</div>}

              <div className="mb-3">
                <label className="form-label fw-medium">{t('tasks.form.title')}</label>
                <input className="form-control" maxLength={200} value={form.title}
                  onChange={e => setForm(f => ({ ...f, title: e.target.value }))} required />
              </div>

              <div className="mb-3">
                <label className="form-label fw-medium">{t('tasks.form.description')}</label>
                <textarea className="form-control" rows={3} maxLength={5000} value={form.description}
                  onChange={e => setForm(f => ({ ...f, description: e.target.value }))} required />
              </div>

              <div className="row mb-3">
                <div className="col">
                  <label className="form-label fw-medium">{t('tasks.form.category')}</label>
                  <select className="form-select" value={form.category}
                    onChange={e => setForm(f => ({ ...f, category: e.target.value }))}>
                    {categories.map(c => (
                      <option key={c.slug} value={c.slug}>{categoryLabel(t, c.slug)}</option>
                    ))}
                  </select>
                </div>
                <div className="col">
                  <label className="form-label fw-medium">
                    {t(offer ? 'tasks.form.fee' : 'tasks.form.bounty')}
                  </label>
                  <input type="number" className="form-control" min={0} step="0.01"
                    value={form.bounty}
                    placeholder={offer ? t('tasks.form.feePlaceholder') : undefined}
                    onChange={e => setForm(f => ({ ...f, bounty: e.target.value }))} required={!offer} />
                </div>
              </div>

              <div className="row mb-3">
                <div className="col">
                  <label className="form-label fw-medium">{t('tasks.form.location')}</label>
                  <input className="form-control" maxLength={200} placeholder={t('tasks.form.locationPlaceholder')}
                    value={form.location}
                    onChange={e => setForm(f => ({ ...f, location: e.target.value }))} />
                </div>
                <div className="col">
                  <label className="form-label fw-medium">{t(offer ? 'tasks.form.availableUntil' : 'tasks.form.dueDate')}</label>
                  <input type="date" className="form-control"
                    value={form.due_date}
                    onChange={e => setForm(f => ({ ...f, due_date: e.target.value }))} />
                </div>
              </div>
            </div>
            <div className="modal-footer">
              <button type="button" className="btn btn-secondary" onClick={onClose}>{t('common.cancel')}</button>
              <button type="submit" className="btn btn-primary" disabled={saving}>
                {saving ? <span className="spinner-border spinner-border-sm me-1" aria-hidden="true" /> : null}
                {t('common.save')}
              </button>
            </div>
          </form>
        </div>
      </div>
    </div>
  )
}


/* ── Create Form ────────────────────────────────────────────────────── */
function TaskCreateForm({ categories, onSubmit, submitting }) {
  const { t } = useI18n()
  const [form, setForm] = useState(EMPTY_FORM)
  const offer = isOffer(form)
  // Dictionary key so a language switch re-translates the message.
  const [err, setErr]   = useState(null)

  const handleSubmit = async (e) => {
    e.preventDefault()
    setErr(null)
    if (!form.title.trim())       return setErr('tasks.form.errTitle')
    if (!form.description.trim()) return setErr('tasks.form.errDescription')
    const bounty = parseAmount(form)
    if (bounty === null) return setErr(offer ? 'tasks.form.errFee' : 'tasks.form.errBounty')
    if (!offer && bounty === 0 && !window.confirm(t('tasks.form.confirmFree')))
      return

    const ok = await onSubmit({
      kind:        form.kind,
      title:       form.title.trim(),
      description: form.description.trim(),
      category:    form.category,
      bounty,
      location:    form.location.trim(),
      due_date:    form.due_date.trim(),
    })
    if (ok) {
      setForm(EMPTY_FORM)
    }
  }

  const cat = CATEGORY_MAP[form.category] || CATEGORY_MAP.other
  const pickKind = (code) => { setErr(null); setForm(f => ({ ...f, kind: code })) }

  return (
    <div className="row justify-content-center">
      <div className="col-lg-7">
        <div className="card shadow-sm">
          <div className="card-body p-4">
            <h5 className="card-title mb-3 fw-semibold">
              <i className="fas fa-bullhorn me-2" style={{ color: '#e67e22' }} aria-hidden="true" />{t(offer ? 'tasks.create.offerTitle' : 'tasks.create.title')}
            </h5>

            <form onSubmit={handleSubmit}>
              {err && <div className="alert alert-danger py-2 small" role="alert">{t(err)}</div>}

              <div className="mb-3" role="group" aria-labelledby="task-kind-label">
                <div className="form-label fw-medium" id="task-kind-label">{t('tasks.form.kindPick')}</div>
                <div className="filter-sheet__options">
                  {TASK_KINDS.map(k => (
                    <button key={k.code} type="button" onClick={() => pickKind(k.code)}
                      className={`filter-opt${form.kind === k.code ? ' is-on' : ''}`}
                      aria-pressed={form.kind === k.code}>
                      <i className={`fas ${k.icon}`} aria-hidden="true" />{t(k.labelKey)}
                    </button>
                  ))}
                </div>
                <div className="form-text">{t(offer ? 'tasks.form.offerHint' : 'tasks.form.requestHint')}</div>
              </div>

              <div className="mb-3">
                <label className="form-label fw-medium">{t(offer ? 'tasks.form.offerCategoryPick' : 'tasks.form.categoryPick')}</label>
                <div className="d-flex gap-2 flex-wrap">
                  {categories.map(c => {
                    const active = form.category === c.slug
                    return (
                      <button
                        key={c.slug}
                        type="button"
                        onClick={() => setForm(f => ({ ...f, category: c.slug }))}
                        style={{
                          display: 'inline-flex', alignItems: 'center', gap: 5,
                          padding: '6px 14px', borderRadius: 20,
                          border: active ? `2px solid ${cat.color}` : '1px solid var(--border-medium)',
                          background: active ? `${cat.color}12` : 'var(--bg-surface)',
                          color: active ? cat.color : 'var(--text-secondary)',
                          fontWeight: active ? 600 : 400,
                          fontSize: '.82rem',
                          cursor: 'pointer', fontFamily: 'var(--font-body)',
                          transition: 'all .15s',
                        }}
                      >
                        <i className={`fas ${c.icon}`} aria-hidden="true" />
                        {categoryLabel(t, c.slug)}
                      </button>
                    )
                  })}
                </div>
              </div>

              <div className="mb-3">
                <label className="form-label fw-medium">
                  {t('tasks.form.title')} <span className="text-danger">*</span>
                </label>
                <input
                  className="form-control"
                  maxLength={200}
                  placeholder={t(offer ? 'tasks.form.offerTitlePlaceholder' : 'tasks.form.titlePlaceholder')}
                  value={form.title}
                  onChange={e => setForm(f => ({ ...f, title: e.target.value }))}
                />
              </div>

              <div className="mb-3">
                <label className="form-label fw-medium">
                  {t('tasks.form.description')} <span className="text-danger">*</span>
                </label>
                <textarea
                  className="form-control"
                  rows={3} maxLength={5000}
                  placeholder={t(offer ? 'tasks.form.offerDescPlaceholder' : 'tasks.form.descPlaceholder')}
                  value={form.description}
                  onChange={e => setForm(f => ({ ...f, description: e.target.value }))}
                />
              </div>

              <div className="row mb-3">
                <div className="col-md-4">
                  <label className="form-label fw-medium">
                    <i className="fas fa-dollar-sign me-1" aria-hidden="true" />{t(offer ? 'tasks.form.fee' : 'tasks.form.bounty')}{!offer && <> <span className="text-danger">*</span></>}
                  </label>
                  <input
                    type="number"
                    className="form-control"
                    min={0}
                    step="0.01"
                    placeholder={offer ? t('tasks.form.feePlaceholder') : '0.00'}
                    value={form.bounty}
                    onChange={e => setForm(f => ({ ...f, bounty: e.target.value }))}
                  />
                </div>
                <div className="col-md-4">
                  <label className="form-label fw-medium">
                    <i className="fas fa-map-marker-alt me-1" aria-hidden="true" />{t('tasks.form.location')}
                  </label>
                  <input
                    className="form-control"
                    maxLength={200} placeholder={t('tasks.form.locationPlaceholder')}
                    value={form.location}
                    onChange={e => setForm(f => ({ ...f, location: e.target.value }))}
                  />
                </div>
                <div className="col-md-4">
                  <label className="form-label fw-medium">
                    <i className="far fa-calendar-alt me-1" aria-hidden="true" />{t(offer ? 'tasks.form.availableUntil' : 'tasks.form.dueDate')}
                  </label>
                  <input
                    type="date"
                    className="form-control"
                    value={form.due_date}
                    onChange={e => setForm(f => ({ ...f, due_date: e.target.value }))}
                  />
                </div>
              </div>

              <button
                type="submit"
                className="btn btn-primary w-100"
                disabled={submitting}
              >
                {submitting
                  ? <><span className="spinner-border spinner-border-sm me-2" aria-hidden="true" />{t('tasks.create.posting')}</>
                  : <><i className="fas fa-paper-plane me-2" aria-hidden="true" />{t(offer ? 'tasks.create.offerSubmit' : 'tasks.create.submit')}</>
                }
              </button>
            </form>
          </div>
        </div>
      </div>
    </div>
  )
}


/* ══════════════════════════════════════════════════════════════════════
   Main Market Tasks Component
   ══════════════════════════════════════════════════════════════════════ */
export default function Tasks() {
  const { user, requireAuth } = useAuth()
  const navigate = useNavigate()
  const { t } = useI18n()
  usePageTitle('nav.tasks')

  const [tab, setTab] = useState('browse')
  const [tasks, setTasks] = useState([])
  const [myTasks, setMyTasks] = useState([])
  const [loading, setLoading] = useState(false)
  const [submitting, setSubmitting] = useState(false)
  const [kindFilter, setKindFilter] = useState('')
  const [categoryFilter, setCategoryFilter] = useState('')
  const [searchQuery, setSearchQuery] = useState('')
  // Shorter than Market's 4 s: a task toast is one short line.
  const [toast, showToast] = useToast(2800)
  const [editTask, setEditTask] = useState(null)
  const [friendsMap, setFriendsMap] = useState({})
  // The listener below is registered once, so it reads the live tab and user here.
  const refreshRef = useRef(null)
  refreshRef.current = () => {
    if (tab === 'browse') loadBrowse()
    else if (tab === 'my') loadMine()
  }
  const offerBusy = useRef(false)

  const categories = TASK_CATEGORIES

  // Load tasks
  useEffect(() => {
    if (tab === 'browse') { loadBrowse(); clearFilters() }
    if (tab === 'my') loadMine()
  }, [tab])

  useEffect(() => {
    const onVisible = () => {
      if (document.visibilityState === 'visible') refreshRef.current()
    }
    document.addEventListener('visibilitychange', onVisible)
    return () => document.removeEventListener('visibilitychange', onVisible)
  }, [])

  function clearFilters() {
    setSearchQuery('')
    setKindFilter('')
    setCategoryFilter('')
  }

  async function loadBrowse() {
    setLoading(true)
    const [tasksRes, friendsRes] = await Promise.all([
      api.get('/api/market/tasks/'),
      // A guest has no friends list, and the 401 would open the sign-up prompt.
      user ? api.get('/api/friends/list') : { ok: false },
    ])
    if (friendsRes.ok) {
      setFriendsMap(Object.fromEntries(friendsRes.friends.map(f => [f.username, f])))
    }
    if (tasksRes.ok) setTasks(tasksRes.tasks)
    setLoading(false)
  }

  async function loadMine() {
    setLoading(true)
    const d = await api.get('/api/market/tasks/my')
    if (d.ok) setMyTasks(d.tasks)
    setLoading(false)
  }

  async function handleCreate(data) {
    setSubmitting(true)
    const d = await api.post('/api/market/tasks/', data)
    setSubmitting(false)
    if (d.ok) {
      showToast(t(data.kind === 'offer' ? 'tasks.toast.offerPosted' : 'tasks.toast.posted'))
      setTab('browse')
      return true
    }
    showToast(errText(d, t, 'tasks.toast.postFailed'), 'danger')
    return false
  }

  async function handleEditSave(taskId, data) {
    const d = await api.put(`/api/market/tasks/${taskId}`, data)
    if (d.ok) {
      showToast(t('tasks.toast.updated'))
      setEditTask(null)
      loadBrowse()
      loadMine()
    } else {
      showToast(errText(d, t), 'danger')
    }
  }

  async function handleInProgress(taskId) {
    const d = await api.post(`/api/market/tasks/${taskId}/in-progress`)
    if (d.ok) {
      showToast(t('tasks.toast.statusUpdated'))
      loadBrowse()
      loadMine()
    } else {
      showToast(d.error, 'danger')
    }
  }

  async function handleComplete(taskId) {
    if (!window.confirm(t('tasks.confirm.complete'))) return
    const d = await api.post(`/api/market/tasks/${taskId}/complete`)
    if (d.ok) {
      showToast(t('tasks.toast.completed'))
      loadBrowse()
      loadMine()
    } else {
      showToast(d.error, 'danger')
    }
  }

  // Reversible either way, so no confirmation.
  async function handleOfferStatus(taskId, action) {
    if (offerBusy.current) return   // a second click before the list is fresh
    offerBusy.current = true
    try {
      const d = await api.post(`/api/market/tasks/${taskId}/${action}`)
      if (d.ok) {
        showToast(t(action === 'close' ? 'tasks.toast.offerClosed' : 'tasks.toast.offerReopened'))
        await Promise.all([loadBrowse(), loadMine()])
      } else {
        showToast(errText(d, t), 'danger')
      }
    } finally {
      offerBusy.current = false
    }
  }

  async function handleDelete(taskId) {
    if (!window.confirm(t('tasks.confirm.delete'))) return
    const d = await api.delete(`/api/market/tasks/${taskId}`)
    if (d.ok) {
      showToast(t('tasks.toast.deleted'))
      loadBrowse()
      loadMine()
    } else {
      showToast(d.error, 'danger')
    }
  }

  function openPosterChat(task, initialMessage) {
    const username = task.poster_username
    if (username === user?.username) return
    if (!requireAuth(t('tasks.card.message'))) return
    const partner = friendsMap[username] ?? {
      username, display_name: task.poster_display || t('common.member'), avatar_url: task.poster_avatar || null,
    }
    navigate('/friends', { state: { openChat: partner, ...(initialMessage ? { initialMessage } : {}) } })
  }

  // The opener is a draft in the sender's own voice; they can edit it first.
  function handleMessage(task) {
    openPosterChat(task, t(isOffer(task) ? 'tasks.card.offerOpener' : 'tasks.card.requestOpener', { title: task.title }))
  }

  // Filter tasks
  const filteredTasks = tasks.filter(task => {
    const matchKind = !kindFilter || kindOf(task).code === kindFilter
    const matchCat = !categoryFilter || task.category === categoryFilter
    const q = searchQuery.trim().toLowerCase()
    const matchSearch = !q ||
      task.title.toLowerCase().includes(q) ||
      task.description.toLowerCase().includes(q)
    return matchKind && matchCat && matchSearch
  })

  const activeTasks = tab === 'my' ? myTasks : filteredTasks

  return (
    <PageShell title={t('nav.tasks')} icon={pageIcon('/tasks')}>
      {/* Edit modal */}
      {editTask && (
        <TaskEditModal
          task={editTask}
          categories={categories}
          onClose={() => setEditTask(null)}
          onSave={handleEditSave}
        />
      )}

      <ModuleShell
        tabName="task-tab"
        tabs={[
          { key: 'browse', label: t('tasks.tabs.browse') },
          { key: 'my',     label: t('tasks.tabs.mine') },
          { key: 'create', label: t('tasks.tabs.post') },
        ]}
        tab={tab}
        onTab={setTab}
        toast={toast}
      >

      {/* ── Browse / My Tasks ── */}
      {(tab === 'browse' || tab === 'my') && (
        <>
          {tab === 'browse' && (
            <div className="mb-4">
              <SearchBox
                id="tasks-search"
                className="mb-3"
                value={searchQuery}
                onChange={setSearchQuery}
                placeholder={t('tasks.searchPlaceholder')}
                label={t('tasks.searchLabel')}
                clearLabel={t('tasks.clearSearch')}
              />

              {/* Kind pills */}
              <div className="d-flex gap-2 align-items-center flex-wrap mb-2" role="group" aria-label={t('tasks.filter.kind')}>
                <span className="text-muted small me-1" style={{ whiteSpace: 'nowrap' }} aria-hidden="true">{t('tasks.filter.kind')}</span>
                {[{ code: '', labelKey: 'tasks.filter.all' }, ...TASK_KINDS].map(k => (
                  <button
                    key={k.code}
                    type="button"
                    onClick={() => setKindFilter(k.code)}
                    className={`btn btn-sm tasks-pill ${kindFilter === k.code ? 'btn-primary' : 'btn-outline-secondary'}`}
                    style={{ borderRadius: 20, whiteSpace: 'nowrap' }}
                    aria-pressed={kindFilter === k.code}
                  >
                    {t(k.labelKey)}
                  </button>
                ))}
              </div>

              {/* Category pills */}
              <div style={{ overflowX: 'auto', WebkitOverflowScrolling: 'touch' }}>
                <div className="d-flex gap-2 align-items-center" style={{ width: 'max-content', paddingBottom: 2 }}>
                  <span className="text-muted small me-1" style={{ whiteSpace: 'nowrap' }}>{t('tasks.filter.category')}</span>
                  <button
                    type="button"
                    onClick={() => setCategoryFilter('')}
                    className={`btn btn-sm tasks-pill ${!categoryFilter ? 'btn-primary' : 'btn-outline-secondary'}`}
                    style={{ borderRadius: 20, whiteSpace: 'nowrap' }}
                    aria-pressed={!categoryFilter}
                  >
                    {t('tasks.filter.all')}
                  </button>
                  {categories.map(c => {
                    const active = categoryFilter === c.slug
                    return (
                      <button
                        key={c.slug}
                        type="button"
                        onClick={() => setCategoryFilter(active ? '' : c.slug)}
                        className={`btn btn-sm tasks-pill ${active ? 'btn-primary' : 'btn-outline-secondary'}`}
                        style={{
                          borderRadius: 20, whiteSpace: 'nowrap',
                          ...(active ? {} : { borderColor: `${c.color}40`, color: c.color }),
                        }}
                        aria-pressed={active}
                      >
                        <i className={`fas ${c.icon} me-1`} aria-hidden="true" />{categoryLabel(t, c.slug)}
                      </button>
                    )
                  })}
                </div>
              </div>
            </div>
          )}

          {loading ? (
            <div className="text-center py-5"><HandLoader /></div>
          ) : activeTasks.length === 0 ? (
            <div className="text-center py-5 text-muted">
              <i className="fas fa-tasks fa-3x mb-3" aria-hidden="true" />
              {tab === 'browse' && (searchQuery || kindFilter || categoryFilter) ? (
                <>
                  <p>{t('tasks.empty.noMatches')}</p>
                  <button type="button" className="btn btn-outline-secondary btn-sm" onClick={clearFilters}>
                    {t('tasks.empty.clearFilters')}
                  </button>
                </>
              ) : (
                <>
                  <p>{t(tab === 'my' ? 'tasks.empty.mine' : 'tasks.empty.browse')}</p>
                  {tab === 'my' && (
                    <button type="button" className="btn btn-primary" onClick={() => setTab('create')}>
                      <i className="fas fa-plus me-1" aria-hidden="true" />{t('tasks.create.submit')}
                    </button>
                  )}
                </>
              )}
            </div>
          ) : (
            <div className="row row-cols-2 row-cols-sm-3 row-cols-lg-4 row-cols-xl-5 g-2">
              {activeTasks.map(task => (
                <div className="col" key={task.id}>
                  <TaskCard
                    task={task}
                    currentUser={user?.username}
                    onEdit={setEditTask}
                    onDelete={handleDelete}
                    onInProgress={handleInProgress}
                    onComplete={handleComplete}
                    onOfferStatus={handleOfferStatus}
                    onPosterClick={openPosterChat}
                    onMessage={handleMessage}
                  />
                </div>
              ))}
            </div>
          )}
        </>
      )}

      {/* ── Create ── */}
      {tab === 'create' && (
        <TaskCreateForm
          categories={categories}
          onSubmit={handleCreate}
          submitting={submitting}
        />
      )}
      </ModuleShell>
    </PageShell>
  )
}
