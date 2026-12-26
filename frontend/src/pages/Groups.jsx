import React, { useState, useEffect, useLayoutEffect, useRef, useCallback, useMemo } from 'react'
import { pageIcon } from '../nav'
import { PageHead } from '../components/PageShell'
import { useLocation } from 'react-router-dom'
import { api } from '../api'
import { useAuth } from '../App'
import { useI18n, usePageTitle } from '../i18n'
import { parseTs } from '../i18n/fmt'
import { isImeEnter } from '../lib/enterSubmit'
import Modal, { ConfirmDialog } from '../components/Modal'
import ImageCropModal from '../components/ImageCropModal'
import FramedPhoto from '../components/FramedPhoto'
import { COVER_ASPECT, COVER_MAX_CROPPED } from '../lib/photoFit'
import { useLoading } from '../components/LoadingOverlay'
import { useSocketEvent } from '../components/SocketProvider'
import { StickerPicker, StickerText, StickerToggle, useStickerInput } from '../components/Stickers'
import './Groups.css'

const VISIBILITY_CODES = ['public', 'private']
const POLICY_CODES = ['open', 'request', 'invite']
const DEFAULT_CATEGORY = 'other'
const MAX_COVER_MB = 5
const MAX_COVER_BYTES = MAX_COVER_MB * 1024 * 1024
const MESSAGE_POLL_MS = 3000

function Avatar({ display, avatar, size = 38 }) {
  if (avatar) return (
    <img src={avatar} alt="" loading="lazy"
      style={{ width: size, height: size, borderRadius: '50%', objectFit: 'cover', flexShrink: 0 }} />
  )
  return (
    <div aria-hidden="true" style={{
      width: size, height: size, borderRadius: '50%', background: 'var(--accent-solid)', color: '#fff',
      display: 'flex', alignItems: 'center', justifyContent: 'center',
      fontWeight: 700, fontSize: size * 0.4, flexShrink: 0,
    }}>{display?.[0]?.toUpperCase() || '?'}</div>
  )
}

function useToast() {
  const [toast, setToast] = useState(null)
  const timer = useRef(null)
  const show = useCallback((msg, type = 'success') => {
    if (timer.current) clearTimeout(timer.current)
    setToast({ msg, type })
    timer.current = setTimeout(() => setToast(null), 4000)
  }, [])
  useEffect(() => () => { if (timer.current) clearTimeout(timer.current) }, [])
  return [toast, show]
}

function Toast({ toast }) {
  if (!toast) return null
  return (
    <div className={`alert alert-${toast.type} gr-toast`} role="alert" aria-live="assertive">
      {toast.msg}
    </div>
  )
}

function sameDay(a, b) {
  return a.getFullYear() === b.getFullYear()
      && a.getMonth() === b.getMonth()
      && a.getDate() === b.getDate()
}

function dateLabel(iso, t, fmt) {
  const d = parseTs(iso)
  const now = new Date()
  if (sameDay(d, now)) return t('groups.today')
  const yest = new Date(now); yest.setDate(yest.getDate() - 1)
  if (sameDay(d, yest)) return t('groups.yesterday')
  return fmt.date(iso, 'long')
}

function visibilityLabel(t, code) {
  return t(`groups.visibility.${VISIBILITY_CODES.includes(code) ? code : 'public'}`)
}
function policyLabel(t, code) {
  return t(`groups.policy.${POLICY_CODES.includes(code) ? code : 'request'}`)
}

function categoryLabel(categories, slug, lang) {
  const found = categories.find(c => c.slug === slug)
  if (!found) return null
  return (lang === 'zh' && found.label_zh) || found.label
}

function displayNameOr(name, fallback) {
  const text = typeof name === 'string' ? name.trim() : ''
  return text || fallback
}

function MemberCountBadge({ g, t, fmt }) {
  const count = g.member_count ?? 0
  if (g.max_members) {
    return <span>{t('groups.memberCountMax', { n: fmt.number(count), max: fmt.number(g.max_members) })}</span>
  }
  return <span>{t('groups.memberCount', { count, n: fmt.number(count) })}</span>
}

function errText(d, t, fallbackKey) {
  if (d && typeof d.error === 'string' && d.error) return d.error
  return t(fallbackKey)
}

// ── Group card for lobby and mine ───────────────────────────────────────────
function GroupCard({ g, categories = [], onOpen }) {
  const { t, fmt, lang } = useI18n()
  const cover = g.cover_url
  const status = g.my_status
  const catLabel = categoryLabel(categories, g.category, lang) || t('groups.card.noCategory')
  return (
    <button type="button" className="gr-card" onClick={() => onOpen(g)}
            aria-label={t('groups.card.openAria', { name: g.name })}>
      <span className="gr-card__img">
        {cover
          ? <FramedPhoto src={cover} alt="" loading="lazy" frame={COVER_ASPECT} maxCropped={COVER_MAX_CROPPED} />
          : <i className="fas fa-users gr-card__ph" aria-hidden="true" />
        }
        {status === 'member' && <span className="gr-card__chip gr-card__chip--on">{t('groups.status.member')}</span>}
        {status === 'pending' && <span className="gr-card__chip gr-card__chip--pending">{t('groups.status.pending')}</span>}
        {status === 'full' && <span className="gr-card__chip gr-card__chip--full">{t('groups.status.full')}</span>}
      </span>
      <span className="gr-card__body">
        <span className="gr-card__title" title={g.name}>{g.name}</span>
        <span className="gr-card__cat">
          <i className="fas fa-tag" aria-hidden="true" /> {catLabel}
        </span>
        <span className="gr-card__desc">{g.description || t('groups.card.noDescription')}</span>
        <span className="gr-card__meta">
          <span className="gr-pill"><i className="fas fa-user-group" aria-hidden="true" />
            <MemberCountBadge g={g} t={t} fmt={fmt} />
          </span>
          <span className={`gr-pill gr-pill--${g.visibility}`}>{visibilityLabel(t, g.visibility)}</span>
          <span className={`gr-pill gr-pill--${g.join_policy}`}>{policyLabel(t, g.join_policy)}</span>
        </span>
      </span>
    </button>
  )
}

// ── Create / edit form ──────────────────────────────────────────────────────
function GroupForm({ initial, categories = [], busy, submitLabel, savingLabel, onSubmit, onCancel }) {
  const { t, lang } = useI18n()
  const initialCategory = categories.some(c => c.slug === initial?.category)
    ? initial.category : (initial?.category ? DEFAULT_CATEGORY : (categories[0]?.slug || DEFAULT_CATEGORY))
  const [f, setF] = useState(() => ({
    name:        initial?.name        || '',
    description: initial?.description || '',
    category:    initialCategory,
    recruit:     initial?.recruit     || '',
    visibility:  initial?.visibility  || 'public',
    join_policy: initial?.join_policy || 'request',
    max_members: initial?.max_members ? String(initial.max_members) : '',
  }))
  const [coverFile, setCoverFile] = useState(null)
  const [coverPreview, setCoverPreview] = useState(initial?.cover_url || '')
  const [removeExistingCover, setRemoveExistingCover] = useState(false)
  const [cropSource, setCropSource] = useState(null)
  const [err, setErr] = useState('')
  const fileRef = useRef(null)

  const set = (k) => (e) => {
    const v = e?.target?.type === 'checkbox' ? e.target.checked : e?.target?.value ?? e
    setF(prev => ({ ...prev, [k]: v }))
  }

  const pickCover = (e) => {
    const file = e.target.files?.[0]
    if (!file) return
    if (!['image/jpeg', 'image/png'].includes(file.type)) {
      setErr(t('groups.form.coverWrongType'))
      e.target.value = ''
      return
    }
    if (file.size > MAX_COVER_BYTES) {
      setErr(t('groups.form.coverTooLarge', { mb: MAX_COVER_MB }))
      e.target.value = ''
      return
    }
    setErr('')
    // Cleared so the same photo can be picked again to re-crop it; the
    // preview below, not the input, shows what is chosen.
    e.target.value = ''
    setCropSource(file)
  }

  // The cover frame is 16:9 everywhere, so the person picks which part shows.
  const onCropped = (file) => {
    setCropSource(null)
    setCoverFile(file)
    setRemoveExistingCover(false)
    setCoverPreview(prev => {
      if (prev.startsWith('blob:')) URL.revokeObjectURL(prev)
      return URL.createObjectURL(file)
    })
  }

  const clearCover = () => {
    setCoverFile(null)
    setCoverPreview('')
    setRemoveExistingCover(true)
    if (fileRef.current) fileRef.current.value = ''
  }

  const submit = (e) => {
    e.preventDefault()
    if (busy) return
    const name = f.name.trim()
    if (!name) { setErr(t('groups.form.nameHint')); return }
    const max = f.max_members === '' ? null : Number(f.max_members)
    if (max !== null && (!Number.isInteger(max) || max < 1)) {
      setErr(t('groups.form.maxMembersHint')); return
    }
    setErr('')
    onSubmit({
      fields: {
        name,
        description: f.description.trim(),
        category:    f.category,
        recruit:     f.recruit.trim(),
        visibility:  f.visibility,
        join_policy: f.join_policy,
        max_members: max,
      },
      coverFile,
      removeExistingCover,
    })
  }

  return (
    <form className="gr-form" onSubmit={submit} noValidate>
      {err && <div className="alert alert-danger py-2 small" role="alert">{err}</div>}

      <div className="gr-form__row">
        <label className="gr-form__label" htmlFor="gr-name">{t('groups.form.name')}</label>
        <input id="gr-name" className="form-control" required maxLength={50}
               value={f.name} onChange={set('name')}
               placeholder={t('groups.namePlaceholder')} />
        <small className="gr-form__hint">{t('groups.form.nameHint')}</small>
      </div>

      <div className="gr-form__row">
        <label className="gr-form__label" htmlFor="gr-category">{t('groups.form.category')}</label>
        <select id="gr-category" className="form-select"
                value={f.category} onChange={set('category')}>
          {categories.map(c => (
            <option key={c.slug} value={c.slug}>
              {(lang === 'zh' && c.label_zh) || c.label}
            </option>
          ))}
        </select>
        <small className="gr-form__hint">{t('groups.form.categoryHint')}</small>
      </div>

      <div className="gr-form__row">
        <label className="gr-form__label" htmlFor="gr-desc">{t('groups.form.description')}</label>
        <textarea id="gr-desc" className="form-control" rows={3} maxLength={500}
                  value={f.description} onChange={set('description')}
                  placeholder={t('groups.form.descPlaceholder')} />
        <small className="gr-form__hint">{t('groups.form.descHint')}</small>
      </div>

      <div className="gr-form__row">
        <label className="gr-form__label" htmlFor="gr-recruit">{t('groups.form.recruit')}</label>
        <textarea id="gr-recruit" className="form-control" rows={2} maxLength={200}
                  value={f.recruit} onChange={set('recruit')}
                  placeholder={t('groups.form.recruitPlaceholder')} />
        <small className="gr-form__hint">{t('groups.form.recruitHint')}</small>
      </div>

      <div className="gr-form__row">
        <label className="gr-form__label">{t('groups.form.cover')}</label>
        <div className="gr-form__cover">
          <div className="gr-form__cover-preview">
            {coverPreview
              ? <img src={coverPreview} alt="" />
              : <i className="fas fa-image" aria-hidden="true" />
            }
          </div>
          <div className="gr-form__cover-controls">
            <input ref={fileRef} type="file" accept="image/jpeg,image/png"
                   onChange={pickCover} className="form-control form-control-sm" />
            {coverPreview && (
              <button type="button" className="btn btn-sm btn-outline-secondary" onClick={clearCover}>
                {t('groups.form.removeCover')}
              </button>
            )}
          </div>
        </div>
        <small className="gr-form__hint">{t('groups.form.coverHint', { mb: MAX_COVER_MB })}</small>
        {cropSource && (
          <ImageCropModal file={cropSource} aspect={16 / 9} onCancel={() => setCropSource(null)} onConfirm={onCropped} />
        )}
      </div>

      <div className="gr-form__grid">
        <div className="gr-form__row">
          <label className="gr-form__label" htmlFor="gr-visibility">{t('groups.form.visibility')}</label>
          <select id="gr-visibility" className="form-select"
                  value={f.visibility} onChange={set('visibility')}>
            {VISIBILITY_CODES.map(code => (
              <option key={code} value={code}>{visibilityLabel(t, code)}</option>
            ))}
          </select>
          <small className="gr-form__hint">{t(`groups.visibility.${f.visibility}Hint`)}</small>
        </div>
        <div className="gr-form__row">
          <label className="gr-form__label" htmlFor="gr-policy">{t('groups.form.joinPolicy')}</label>
          <select id="gr-policy" className="form-select"
                  value={f.join_policy} onChange={set('join_policy')}>
            {POLICY_CODES.map(code => (
              <option key={code} value={code}>{policyLabel(t, code)}</option>
            ))}
          </select>
          <small className="gr-form__hint">{t(`groups.policy.${f.join_policy}Hint`)}</small>
        </div>
        <div className="gr-form__row">
          <label className="gr-form__label" htmlFor="gr-max">{t('groups.form.maxMembers')}</label>
          <input id="gr-max" className="form-control" type="number" min="1" step="1"
                 value={f.max_members} onChange={set('max_members')}
                 placeholder={t('groups.form.maxMembersPlaceholder')} />
          <small className="gr-form__hint">{t('groups.form.maxMembersHint')}</small>
        </div>
      </div>

      <div className="gr-form__actions">
        {onCancel && (
          <button type="button" className="btn btn-outline-secondary" onClick={onCancel} disabled={busy}>
            {t('common.cancel')}
          </button>
        )}
        <button type="submit" className="btn btn-primary" disabled={busy}>
          {busy ? savingLabel : submitLabel}
        </button>
      </div>
    </form>
  )
}

// ── Join panel for non-members ──────────────────────────────────────────────
function JoinPanel({ group, onJoined, onRequested, onError }) {
  const { t } = useI18n()
  const [message, setMessage] = useState('')
  const [busy, setBusy] = useState(false)
  const status = group.my_status
  const policy = group.join_policy

  if (status === 'pending') {
    return (
      <div className="gr-join gr-join--pending">
        <i className="fas fa-hourglass-half" aria-hidden="true" />
        <span>{t('groups.join.pending')}</span>
        <button type="button" className="btn btn-sm btn-outline-secondary"
                disabled={busy}
                onClick={async () => {
                  setBusy(true)
                  const d = await api.delete(`/api/groups/${group.id}/join`)
                  setBusy(false)
                  if (d.ok) onJoined?.('withdrawn')
                  else onError?.(errText(d, t, 'groups.actionFailed'))
                }}>
          {t('groups.join.withdraw')}
        </button>
      </div>
    )
  }

  if (policy === 'invite') {
    return <div className="gr-join gr-join--muted">{t('groups.join.inviteOnly')}</div>
  }
  if (status === 'full') {
    return <div className="gr-join gr-join--muted">{t('groups.join.full')}</div>
  }

  const doJoin = async () => {
    setBusy(true)
    const d = await api.post(`/api/groups/${group.id}/join`, { message: message.trim() })
    setBusy(false)
    if (!d.ok) { onError?.(errText(d, t, 'groups.actionFailed')); return }
    if (d.my_status === 'member') onJoined?.('joined')
    else onRequested?.()
  }

  if (policy === 'open') {
    return (
      <div className="gr-join">
        <button type="button" className="btn btn-primary" disabled={busy} onClick={doJoin}>
          <i className="fas fa-plus" aria-hidden="true" /> {t('groups.join.joinNow')}
        </button>
      </div>
    )
  }

  return (
    <div className="gr-join gr-join--form">
      <label className="gr-form__label" htmlFor="gr-req-msg">{t('groups.join.messageLabel')}</label>
      <textarea id="gr-req-msg" className="form-control" rows={2} maxLength={200}
                value={message} onChange={e => setMessage(e.target.value)}
                placeholder={t('groups.join.messagePlaceholder')} />
      <div className="gr-form__actions">
        <button type="button" className="btn btn-primary" disabled={busy} onClick={doJoin}>
          {busy ? t('groups.join.sendingRequest') : t('groups.join.sendRequest')}
        </button>
      </div>
    </div>
  )
}

// ── Invite friends ────────────────────────────────────────────────────────
function InviteFriendsModal({ detail, onClose, onInvited, showToast }) {
  const { t, fmt } = useI18n()
  const [friends, setFriends] = useState([])
  const [selected, setSelected] = useState([])
  const [loading, setLoading] = useState(true)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')

  useEffect(() => {
    let cancelled = false
    api.get('/api/friends/list').then(d => {
      if (cancelled) return
      if (d.ok) setFriends(d.friends || [])
      else setError(t('groups.room.inviteError'))
      setLoading(false)
    })
    return () => { cancelled = true }
  }, [t])

  const members = new Set((detail.members || []).map(m => m.username))
  const eligible = friends.filter(f => f.username !== detail.owner && !members.has(f.username))
  const chosen = eligible.filter(f => selected.includes(f.username))
  const close = () => { if (!busy) onClose() }

  const submit = async (e) => {
    e.preventDefault()
    if (busy || chosen.length === 0) return
    setBusy(true)
    setError('')
    let invited = 0
    for (const friend of chosen) {
      const d = await api.post(`/api/groups/${detail.id}/members`, { username: friend.username })
      if (d.ok) invited++
    }
    await onInvited()
    setBusy(false)
    showToast(t('groups.room.inviteDone', {
      n: fmt.number(invited), skipped: fmt.number(chosen.length - invited),
    }), invited ? 'success' : 'danger')
    if (invited) onClose()
    else setError(t('groups.room.inviteError'))
  }

  return (
    <Modal onClose={close} title={t('groups.room.inviteTitle')}>
      {({ titleId }) => (
        <form className="gr-invite-form" onSubmit={submit} aria-labelledby={titleId} aria-busy={busy}>
          <div className="modal-header">
            <h5 className="modal-title fw-semibold" id={titleId}>{t('groups.room.inviteTitle')}</h5>
            <button type="button" className="btn-close" disabled={busy}
                    aria-label={t('common.close')} onClick={close} />
          </div>
          <div className="modal-body">
            <p className="gr-form__hint">{t('groups.room.inviteHint')}</p>
            {error && <div className="alert alert-danger py-2" role="alert">{error}</div>}
            {loading ? (
              <div className="gr-empty" role="status">{t('groups.room.inviteLoading')}</div>
            ) : !error && eligible.length === 0 ? (
              <div className="gr-empty" role="status">{t('groups.room.inviteEmpty')}</div>
            ) : (
              <ul className="gr-member-list">
                {eligible.map(friend => {
                  const name = displayNameOr(friend.display_name, t('common.member'))
                  return (
                    <li key={friend.username}>
                      <label className="gr-member-row gr-invite-row">
                        <input type="checkbox" name="friends" disabled={busy}
                               checked={selected.includes(friend.username)}
                               onChange={e => setSelected(prev => e.target.checked
                                 ? [...prev, friend.username] : prev.filter(u => u !== friend.username))} />
                        <Avatar display={name} avatar={friend.avatar_url} size={32} />
                        <span className="gr-member-row__meta gr-invite-row__name">{name}</span>
                      </label>
                    </li>
                  )
                })}
              </ul>
            )}
          </div>
          <div className="modal-footer">
            <button type="button" className="btn btn-outline-secondary" disabled={busy} onClick={close}>
              {t('common.cancel')}
            </button>
            <button type="submit" className="btn btn-primary" disabled={loading || busy || chosen.length === 0}>
              {busy ? t('common.sending') : t('groups.room.inviteSubmit')}
            </button>
          </div>
        </form>
      )}
    </Modal>
  )
}

// ── Group room (detail + chat) ──────────────────────────────────────────────
function GroupRoom({ group, me, categories = [], onBack, onChanged, showToast }) {
  const { t, fmt, lang } = useI18n()
  const { withLoading } = useLoading()
  const [detail, setDetail] = useState(group)
  const [messages, setMessages] = useState([])
  const [draft, setDraft] = useState('')
  const draftRef = useRef(null)
  const stickers = useStickerInput({ inputRef: draftRef, value: draft, setValue: setDraft, max: 1000,
    onFull: () => showToast(t('stickers.full'), 'warning') })
  const [editing, setEditing] = useState(false)
  const [showMembers, setShowMembers] = useState(false)
  const [showInvite, setShowInvite] = useState(false)
  const [showRequests, setShowRequests] = useState(false)
  const [requests, setRequests] = useState([])
  const [confirmArchive, setConfirmArchive] = useState(false)
  const [confirmKick, setConfirmKick] = useState(null)
  const [confirmLeave, setConfirmLeave] = useState(false)
  const msgEndRef = useRef(null)
  const isMember = detail.my_status === 'member' || detail.owner === me
  const isOwner  = me && detail.owner === me

  const refreshDetail = useCallback(async (member = isMember) => {
    if (!detail.id) return null
    if (member) {
      const r = await api.get(`/api/groups/${detail.id}`)
      if (r.ok) { setDetail(r.group); return r.group }
      return null
    }
    const r = await api.get(`/api/groups/${detail.id}/preview`)
    if (r.ok) { setDetail(prev => ({ ...prev, ...r.group })); return r.group }
    return null
  }, [detail.id, isMember])

  useSocketEvent('group_added', (d) => {
    if (d.gid === detail.id) refreshDetail(true)
  })

  const loadMessages = useCallback(async () => {
    if (!isMember) return
    const r = await api.get(`/api/groups/${detail.id}/messages`)
    if (r.ok) setMessages(r.messages || [])
  }, [detail.id, isMember])

  useEffect(() => { loadMessages() }, [loadMessages])

  useEffect(() => {
    if (!isMember) return
    const timer = setInterval(loadMessages, MESSAGE_POLL_MS)
    return () => clearInterval(timer)
  }, [isMember, loadMessages])

  useEffect(() => { msgEndRef.current?.scrollIntoView({ behavior: 'smooth' }) }, [messages.length])

  // The picker takes height from the message list. A reader at the newest
  // message stays there; one scrolled up is left where they are.
  const listRef = useRef(null)
  const atNewest = useRef(false)
  const toggleStickers = () => {
    const el = listRef.current
    atNewest.current = !!el && el.scrollHeight - el.scrollTop - el.clientHeight < 40
    stickers.toggle()
  }
  useLayoutEffect(() => {
    if (stickers.open && atNewest.current) listRef.current.scrollTop = listRef.current.scrollHeight
  }, [stickers.open])

  const loadRequests = useCallback(async () => {
    if (!isOwner) return
    const r = await api.get(`/api/groups/${detail.id}/requests`)
    if (r.ok) setRequests(r.requests || [])
  }, [detail.id, isOwner])

  useEffect(() => { if (showRequests) loadRequests() }, [showRequests, loadRequests])

  const sendMsg = async () => {
    const content = stickers.stored.trim()
    if (!content) return
    if (stickers.over) { showToast(t('stickers.full'), 'warning'); return }
    const r = await api.post(`/api/groups/${detail.id}/messages`, { content })
    if (r.ok) { setDraft(''); loadMessages() }
    else showToast(errText(r, t, 'groups.actionFailed'), 'danger')
  }

  const applyEdit = async ({ fields, coverFile, removeExistingCover }) => {
    const d = await withLoading((async () => {
      const r = await api.put(`/api/groups/${detail.id}`, fields)
      if (!r.ok) return r
      if (coverFile) {
        const fd = new FormData()
        fd.append('cover', coverFile)
        const c = await api.upload(`/api/groups/${detail.id}/cover`, fd)
        if (!c.ok) return c
      } else if (removeExistingCover && detail.cover_url) {
        const c = await api.delete(`/api/groups/${detail.id}/cover`)
        if (!c.ok) return c
      }
      return r
    })(), { label: t('groups.form.savingEdit') })

    if (!d.ok) { showToast(errText(d, t, 'groups.actionFailed'), 'danger'); return }
    setEditing(false)
    const fresh = await refreshDetail()
    showToast(t('groups.toast.saved'))
    onChanged?.(fresh || detail)
  }

  const archive = async () => {
    setConfirmArchive(false)
    const d = await api.post(`/api/groups/${detail.id}/archive`)
    if (!d.ok) { showToast(errText(d, t, 'groups.actionFailed'), 'danger'); return }
    showToast(t('groups.toast.archived'))
    onChanged?.(null)
    onBack?.()
  }

  const leave = async () => {
    setConfirmLeave(false)
    const d = await api.delete(`/api/groups/${detail.id}/members/${me}`)
    if (!d.ok) { showToast(errText(d, t, 'groups.actionFailed'), 'danger'); return }
    showToast(t('groups.toast.left'))
    onChanged?.(null)
    onBack?.()
  }

  const kick = async () => {
    const victim = confirmKick
    setConfirmKick(null)
    if (!victim) return
    const d = await api.delete(`/api/groups/${detail.id}/members/${victim.username}`)
    if (!d.ok) { showToast(errText(d, t, 'groups.actionFailed'), 'danger'); return }
    showToast(t('groups.toast.memberRemoved'))
    refreshDetail()
  }

  const decideRequest = async (rid, action) => {
    const d = await api.post(`/api/groups/${detail.id}/requests/${rid}`, { action })
    if (!d.ok) { showToast(errText(d, t, 'groups.actionFailed'), 'danger'); return }
    showToast(t(action === 'accept' ? 'groups.toast.requestAccepted' : 'groups.toast.requestDeclined'))
    loadRequests()
    refreshDetail()
  }

  const pendingCount = detail.pending_requests || 0

  return (
    <div className="gr-room">
      <div className="gr-room__back">
        <button type="button" className="btn btn-link gr-room__back-btn" onClick={onBack}>
          <i className="fas fa-arrow-left" aria-hidden="true" /> {t('groups.room.back')}
        </button>
      </div>

      <header className="gr-room__hero">
        {detail.cover_url
          ? <div className="gr-room__cover">
              <FramedPhoto src={detail.cover_url} alt={t('groups.room.coverAlt', { name: detail.name })}
                           frame={COVER_ASPECT} maxCropped={COVER_MAX_CROPPED} />
            </div>
          : <div className="gr-room__cover gr-room__cover--ph" aria-hidden="true">
              <i className="fas fa-users" />
            </div>}
        <div className="gr-room__hero-body">
          <div className="gr-room__badges">
            <span className={`gr-pill gr-pill--${detail.visibility}`}>{visibilityLabel(t, detail.visibility)}</span>
            <span className={`gr-pill gr-pill--${detail.join_policy}`}>{policyLabel(t, detail.join_policy)}</span>
            {detail.category && (
              <span className="gr-pill"><i className="fas fa-tag" aria-hidden="true" />
                {' '}{categoryLabel(categories, detail.category, lang) || t('groups.card.noCategory')}
              </span>
            )}
          </div>
          <h2 className="gr-room__title">{detail.name}</h2>
          <div className="gr-room__owner">
            <span>{t('groups.room.ownerLabel')}: {displayNameOr(detail.owner_display, t('groups.neutralLabel'))}</span>
            <span>·</span>
            <button type="button" className="btn btn-link gr-room__members-btn" onClick={() => setShowMembers(true)}>
              <MemberCountBadge g={detail} t={t} fmt={fmt} />
            </button>
          </div>
        </div>
      </header>

      {(detail.description || detail.recruit) && (
        <div className="gr-room__about">
          {detail.description && (
            <div>
              <div className="gr-room__about-h">{t('groups.room.description')}</div>
              <div className="gr-room__about-b">{detail.description}</div>
            </div>
          )}
          {detail.recruit && (
            <div>
              <div className="gr-room__about-h">{t('groups.room.recruit')}</div>
              <div className="gr-room__about-b">{detail.recruit}</div>
            </div>
          )}
        </div>
      )}

      <div className="gr-room__actions">
        {isMember && !isOwner && (
          <button type="button" className="btn btn-outline-danger btn-sm" onClick={() => setConfirmLeave(true)}>
            <i className="fas fa-sign-out-alt" aria-hidden="true" /> {t('groups.leave')}
          </button>
        )}
        {isOwner && (
          <>
            <button type="button" className="btn btn-outline-primary btn-sm" onClick={() => setShowInvite(true)}>
              <i className="fas fa-user-plus" aria-hidden="true" /> {t('groups.room.invite')}
            </button>
            <button type="button" className="btn btn-outline-primary btn-sm" onClick={() => setEditing(true)}>
              <i className="fas fa-pen" aria-hidden="true" /> {t('groups.room.editSettings')}
            </button>
            <button type="button" className="btn btn-outline-primary btn-sm" onClick={() => setShowRequests(true)}>
              <i className="fas fa-envelope" aria-hidden="true" /> {t('groups.room.requests')}
              {pendingCount > 0 && <span className="gr-badge">{pendingCount}</span>}
            </button>
            <button type="button" className="btn btn-outline-danger btn-sm" onClick={() => setConfirmArchive(true)}>
              <i className="fas fa-box-archive" aria-hidden="true" /> {t('groups.room.archive')}
            </button>
          </>
        )}
      </div>

      {!isMember && (
        <JoinPanel
          group={detail}
          onJoined={async (kind) => {
            await refreshDetail()
            if (kind === 'joined') showToast(t('groups.toast.joined'))
            if (kind === 'withdrawn') showToast(t('groups.toast.withdrawn'))
            onChanged?.(detail)
          }}
          onRequested={async () => {
            await refreshDetail()
            showToast(t('groups.toast.requested'))
            onChanged?.(detail)
          }}
          onError={(msg) => showToast(msg, 'danger')}
        />
      )}

      {isMember && (
        <section className="gr-chat">
          <div className="gr-chat__members">
            {(detail.members || []).slice(0, 12).map(m => {
              const name = displayNameOr(m.display_name, t('groups.neutralLabel'))
              return (
                <span key={m.username} className="gr-member-chip">
                  <Avatar display={name} avatar={m.avatar_url} size={20} />
                  <span className="gr-member-chip__name">{name}</span>
                  {m.role === 'owner' && <span className="gr-member-chip__crown" aria-hidden="true">👑</span>}
                </span>
              )
            })}
            {(detail.members || []).length > 12 && (
              <button type="button" className="btn btn-link btn-sm" onClick={() => setShowMembers(true)}>
                {t('groups.room.viewMembers')}
              </button>
            )}
          </div>

          <div className="gr-chat__msgs" ref={listRef}>
            {messages.length === 0 ? (
              <div className="gr-empty">{t('groups.noMessages')}</div>
            ) : messages.map((m, i) => {
              const prev = messages[i - 1]
              const isMe = me && m.sender === me
              const showDate = !prev || dateLabel(prev.created_at, t, fmt) !== dateLabel(m.created_at, t, fmt)
              const showHeader = !prev || prev.sender !== m.sender
              const senderLabel = displayNameOr(m.sender_display, t('groups.neutralLabel'))
              return (
                <div key={m.id}>
                  {showDate && <div className="gr-date">{dateLabel(m.created_at, t, fmt)}</div>}
                  <div className={`gr-msg${isMe ? ' gr-msg--mine' : ''}`}>
                    {!isMe && showHeader && (
                      <div className="gr-msg__avatar">
                        <Avatar display={senderLabel} avatar={m.sender_avatar} size={34} />
                      </div>
                    )}
                    <div className="gr-msg__body">
                      {!isMe && showHeader && <div className="gr-msg__sender">{senderLabel}</div>}
                      <div className="gr-msg__bubble"><StickerText text={m.content} /></div>
                    </div>
                    {isMe && <div className="gr-msg__time gr-msg__time--me">{fmt.time(m.created_at)}</div>}
                    {!isMe && (
                      <div className="gr-msg__time">
                        <button type="button" className="gr-msg__reply"
                                onClick={() => setDraft(`@${m.sender} `)}>
                          {t('groups.reply')}
                        </button>
                      </div>
                    )}
                  </div>
                </div>
              )
            })}
            <div ref={msgEndRef} />
          </div>

          <div className="gr-chat__input">
            <StickerToggle open={stickers.open} controls="gr-stickers" onToggle={toggleStickers} />
            <input
              ref={draftRef} {...stickers.fieldProps} className="stk-field"
              onKeyDown={e => { if (e.key === 'Enter' && !e.shiftKey && !isImeEnter(e)) { e.preventDefault(); sendMsg() } }}
              placeholder={t('groups.placeholder')}
              aria-label={t('groups.inputAria')} />
            {stickers.note}
            <button type="button" className="btn btn-primary" onClick={sendMsg}
                    aria-label={t('groups.sendAria')}>
              <i className="fas fa-paper-plane" aria-hidden="true" />
            </button>
          </div>
          {stickers.open && <StickerPicker id="gr-stickers" reveal onPick={stickers.insert} />}
        </section>
      )}

      {editing && (
        <Modal onClose={() => setEditing(false)} title={t('groups.room.editTitle')} size="modal-lg">
          {({ titleId }) => (
            <>
              <div className="modal-header">
                <h5 className="modal-title fw-semibold" id={titleId}>{t('groups.room.editTitle')}</h5>
                <button type="button" className="btn-close"
                        aria-label={t('common.close')}
                        onClick={() => setEditing(false)} />
              </div>
              <div className="modal-body">
                <GroupForm
                  initial={detail}
                  categories={categories}
                  busy={false}
                  submitLabel={t('groups.form.saveEdit')}
                  savingLabel={t('groups.form.savingEdit')}
                  onSubmit={applyEdit}
                  onCancel={() => setEditing(false)}
                />
              </div>
            </>
          )}
        </Modal>
      )}

      {showInvite && isOwner && (
        <InviteFriendsModal detail={detail} onClose={() => setShowInvite(false)}
          showToast={showToast} onInvited={async () => {
            const fresh = await refreshDetail()
            onChanged?.(fresh || detail)
          }} />
      )}

      {showMembers && (
        <Modal onClose={() => setShowMembers(false)} title={t('groups.room.members')}>
          {({ titleId }) => (
            <>
              <div className="modal-header">
                <h5 className="modal-title fw-semibold" id={titleId}>{t('groups.room.members')}</h5>
                <button type="button" className="btn-close"
                        aria-label={t('common.close')}
                        onClick={() => setShowMembers(false)} />
              </div>
              <div className="modal-body">
                <ul className="gr-member-list">
                  {(detail.members || []).map(m => {
                    const name = displayNameOr(m.display_name, t('groups.neutralLabel'))
                    return (
                      <li key={m.username} className="gr-member-row">
                        <Avatar display={name} avatar={m.avatar_url} size={32} />
                        <div className="gr-member-row__meta">
                          <div className="gr-member-row__name">
                            {name}
                            {m.role === 'owner' && (
                              <span className="gr-member-row__owner">{t('groups.status.ownerBadge')}</span>
                            )}
                          </div>
                          <div className="gr-member-row__sub">{t('groups.room.joinedAt', { date: fmt.date(m.joined_at) })}</div>
                        </div>
                        {isOwner && m.role !== 'owner' && (
                          <button type="button" className="btn btn-sm btn-outline-danger"
                                  onClick={() => setConfirmKick({ ...m, display_label: name })}>
                            <i className="fas fa-user-minus" aria-hidden="true" /> {t('groups.kick')}
                          </button>
                        )}
                      </li>
                    )
                  })}
                </ul>
              </div>
            </>
          )}
        </Modal>
      )}

      {showRequests && isOwner && (
        <Modal onClose={() => setShowRequests(false)} title={t('groups.room.requests')}>
          {({ titleId }) => (
            <>
              <div className="modal-header">
                <h5 className="modal-title fw-semibold" id={titleId}>{t('groups.room.requests')}</h5>
                <button type="button" className="btn-close"
                        aria-label={t('common.close')}
                        onClick={() => setShowRequests(false)} />
              </div>
              <div className="modal-body">
                {requests.length === 0 ? (
                  <div className="gr-empty">{t('groups.room.noPending')}</div>
                ) : (
                  <ul className="gr-req-list">
                    {requests.map(r => {
                      const name = displayNameOr(r.display_name, t('groups.neutralLabel'))
                      return (
                      <li key={r.id} className="gr-req-row">
                        <Avatar display={name} avatar={r.avatar_url} size={34} />
                        <div className="gr-req-row__body">
                          <div className="gr-req-row__name">{name}</div>
                          {r.message && <div className="gr-req-row__msg">{r.message}</div>}
                        </div>
                        <div className="gr-req-row__actions">
                          <button type="button" className="btn btn-sm btn-primary"
                                  onClick={() => decideRequest(r.id, 'accept')}>
                            {t('groups.room.accept')}
                          </button>
                          <button type="button" className="btn btn-sm btn-outline-secondary"
                                  onClick={() => decideRequest(r.id, 'decline')}>
                            {t('groups.room.decline')}
                          </button>
                        </div>
                      </li>
                    )})}
                  </ul>
                )}
              </div>
            </>
          )}
        </Modal>
      )}

      {confirmArchive && (
        <ConfirmDialog
          title={t('groups.room.archiveTitle')}
          itemName={detail.name}
          message={t('groups.room.archiveConfirm')}
          confirmLabel={t('groups.room.archive')}
          onConfirm={archive}
          onClose={() => setConfirmArchive(false)}
        />
      )}
      {confirmLeave && (
        <ConfirmDialog
          title={t('groups.leave')}
          itemName={detail.name}
          message={t('common.cannotUndo')}
          confirmLabel={t('groups.leave')}
          destructive
          onConfirm={leave}
          onClose={() => setConfirmLeave(false)}
        />
      )}
      {confirmKick && (() => {
        const kickName = displayNameOr(confirmKick.display_label || confirmKick.display_name, t('groups.neutralLabel'))
        return (
          <ConfirmDialog
            title={t('groups.room.kickTitle')}
            itemName={kickName}
            message={t('groups.room.kickConfirm', { name: kickName })}
            confirmLabel={t('groups.kick')}
            destructive
            onConfirm={kick}
            onClose={() => setConfirmKick(null)}
          />
        )
      })()}
    </div>
  )
}

// ── Root page ───────────────────────────────────────────────────────────────
export default function Groups() {
  const location = useLocation()
  const { t, lang } = useI18n()
  const { user } = useAuth()
  const { withLoading } = useLoading()
  usePageTitle('nav.groups')
  const me = user?.username || null

  const [tab, setTab] = useState('discover')
  const [lobby, setLobby] = useState({ groups: [], categories: [] })
  const [categoryList, setCategoryList] = useState([])
  const [mine, setMine] = useState([])
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')
  const [category, setCategory] = useState('')
  const [search, setSearch] = useState('')
  const [debouncedSearch, setDebouncedSearch] = useState('')
  const [active, setActive] = useState(null)
  const [creating, setCreating] = useState(false)
  const [toast, showToast] = useToast()

  useEffect(() => {
    const params = new URLSearchParams(location.search)
    if (!params.has('g')) return
    const gid = params.get('g')
    const url = new URL(window.location.href)
    url.searchParams.delete('g')
    window.history.replaceState(window.history.state, '', url)
    if (!/^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i.test(gid)) return

    let cancelled = false
    const open = async () => {
      let d = await api.get(`/api/groups/${gid}`)
      if (!d.ok && !cancelled) d = await api.get(`/api/groups/${gid}/preview`)
      if (!cancelled && d.ok) setActive(d.group)
    }
    open()
    return () => { cancelled = true }
  }, [location.search])

  useEffect(() => {
    const id = setTimeout(() => setDebouncedSearch(search.trim()), 250)
    return () => clearTimeout(id)
  }, [search])

  const loadLobby = useCallback(async () => {
    setLoading(true); setError('')
    const params = new URLSearchParams()
    if (category) params.set('category', category)
    if (debouncedSearch) params.set('q', debouncedSearch)
    const q = params.toString()
    const d = await api.get(`/api/groups/lobby${q ? `?${q}` : ''}`)
    if (d.ok) {
      setLobby({ groups: d.groups || [], categories: d.categories || [] })
      if (Array.isArray(d.categories) && d.categories.length) setCategoryList(d.categories)
    } else setError(errText(d, t, 'groups.loadFailed'))
    setLoading(false)
  }, [category, debouncedSearch, t])

  useEffect(() => {
    let cancelled = false
    api.get('/api/groups/categories').then(d => {
      if (!cancelled && d.ok && Array.isArray(d.categories)) setCategoryList(d.categories)
    })
    return () => { cancelled = true }
  }, [])

  const loadMine = useCallback(async () => {
    if (!user) { setMine([]); return }
    setLoading(true); setError('')
    const d = await api.get('/api/groups')
    if (d.ok) setMine(d.groups || [])
    else setError(errText(d, t, 'groups.loadFailed'))
    setLoading(false)
  }, [user, t])

  useEffect(() => {
    if (active) return
    if (tab === 'discover') loadLobby()
    else if (tab === 'mine') loadMine()
    else setLoading(false)
  }, [tab, active, loadLobby, loadMine])

  useSocketEvent('group_added', () => {
    loadMine()
    if (tab === 'discover') loadLobby()
  })

  const openGroup = async (g) => {
    const d = await api.get(g.my_status === 'member' ? `/api/groups/${g.id}` : `/api/groups/${g.id}/preview`)
    if (d.ok) setActive(d.group)
    else showToast(errText(d, t, 'groups.actionFailed'), 'danger')
  }

  const createGroup = async ({ fields, coverFile }) => {
    if (creating) return
    setCreating(true)
    const d = await withLoading((async () => {
      const r = await api.post('/api/groups', fields)
      if (!r.ok) return r
      if (coverFile) {
        const fd = new FormData()
        fd.append('cover', coverFile)
        const c = await api.upload(`/api/groups/${r.group.id}/cover`, fd)
        if (!c.ok) return c
        r.group = c.group || r.group
      }
      return r
    })(), { label: t('groups.form.submitting') })
    setCreating(false)
    if (!d.ok) { showToast(errText(d, t, 'groups.createFailed'), 'danger'); return }
    showToast(t('groups.toast.created'))
    setTab('mine')
    await loadMine()
    setActive(d.group)
  }

  const TABS = useMemo(() => [
    { key: 'discover', label: t('groups.tab.discover') },
    user && { key: 'mine',     label: t('groups.tab.mine') },
    user && { key: 'create',   label: t('groups.tab.create') },
  ].filter(Boolean), [t, user])

  if (active) {
    return (
      <div className="gr-page gr-page--room page-shell">
        <Toast toast={toast} />
        <GroupRoom
          key={active.id}
          group={active}
          me={me}
          categories={categoryList}
          showToast={showToast}
          onBack={() => { setActive(null); if (tab === 'mine') loadMine(); else if (tab === 'discover') loadLobby() }}
          onChanged={(g) => {
            if (!g) return
            setActive(g)
          }}
        />
      </div>
    )
  }

  const list = tab === 'mine' ? mine : lobby.groups

  return (
    <div className="gr-page gr-page--list page-shell">
      <Toast toast={toast} />
      <PageHead title={t('groups.title')} icon={pageIcon('/groups')} sub={t('groups.subtitle')} />

      <div className="radio-inputs mb-3">
        {TABS.map(x => (
          <label className="radio" key={x.key}>
            <input type="radio" name="gr-tab"
                   checked={tab === x.key}
                   onChange={() => setTab(x.key)} />
            <span className="name">{x.label}</span>
          </label>
        ))}
      </div>

      {error && <div className="alert alert-danger py-2" role="alert">{error}</div>}

      {tab === 'discover' && (
        <div className="gr-filters">
          <input className="form-control gr-search" type="search"
                 value={search} onChange={e => setSearch(e.target.value)}
                 placeholder={t('groups.discover.searchPlaceholder')}
                 aria-label={t('groups.discover.searchAria')} />
          <div className="gr-cats">
            <button type="button"
                    className={`gr-cat${!category ? ' gr-cat--on' : ''}`}
                    onClick={() => setCategory('')}>
              {t('groups.discover.allCategories')}
            </button>
            {categoryList.map(c => (
              <button type="button" key={c.slug}
                      className={`gr-cat${category === c.slug ? ' gr-cat--on' : ''}`}
                      onClick={() => setCategory(c.slug)}>
                {(lang === 'zh' && c.label_zh) || c.label}
              </button>
            ))}
          </div>
        </div>
      )}

      {tab === 'create' ? (
        <GroupForm
          categories={categoryList}
          busy={creating}
          submitLabel={t('groups.form.submit')}
          savingLabel={t('groups.form.submitting')}
          onSubmit={createGroup}
          onCancel={() => setTab('discover')}
        />
      ) : loading ? (
        <div className="gr-empty">{t('groups.loading')}</div>
      ) : list.length === 0 ? (
        <div className="gr-empty gr-empty--state">
          <i className="fas fa-user-group" aria-hidden="true" />
          <p>{t(tab === 'mine' ? 'groups.mine.empty'
               : debouncedSearch || category ? 'groups.discover.noResults'
               : 'groups.discover.empty')}</p>
          {tab === 'mine' && user && (
            <button type="button" className="btn btn-outline-primary" onClick={() => setTab('discover')}>
              {t('groups.mine.browse')}
            </button>
          )}
        </div>
      ) : (
        <div className="gr-grid">
          {list.map(g => <GroupCard key={g.id} g={g} categories={categoryList} onOpen={openGroup} />)}
        </div>
      )}
    </div>
  )
}
