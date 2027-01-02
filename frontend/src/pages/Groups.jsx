import React, { useState, useEffect, useLayoutEffect, useRef, useCallback } from 'react'
import { Chips, SearchBox, TabBar } from '../components/ModuleShell'
import { api } from '../api'
import { useAuth, useNotifications } from '../App'
import { useI18n } from '../i18n'
import { isImeEnter } from '../lib/enterSubmit'
import { nameForMe } from '../lib/friendName'
import Modal, { ConfirmDialog } from '../components/Modal'
import ImageCropModal from '../components/ImageCropModal'
import LoadState, { useLoad } from '../components/LoadState'
import FramedPhoto from '../components/FramedPhoto'
import { COVER_ASPECT, COVER_MAX_CROPPED } from '../lib/photoFit'
import { useLoading } from '../components/LoadingOverlay'
import { useSocketEvent } from '../components/SocketProvider'
import { Avatar, ChatHead, SendButton, StickerPanel, dayLabel } from '../components/ChatParts'
import { ChatBubble, RecalledLine, ReplyBar, messageActions, useJumpToMessage } from '../components/ChatBubble'
import { StickerText, StickerToggle, useStickerInput } from '../components/Stickers'
import './Groups.css'

const VISIBILITY_CODES = ['public', 'private']
const POLICY_CODES = ['open', 'request', 'invite']
const DEFAULT_CATEGORY = 'other'
const MAX_COVER_MB = 5
const MAX_COVER_BYTES = MAX_COVER_MB * 1024 * 1024
const MESSAGE_POLL_MS = 3000

/** Store a picked cover for a group; answers like any other call. */
const uploadCover = (id, file) => {
  const fd = new FormData()
  fd.append('cover', file)
  return api.upload(`/api/groups/${id}/cover`, fd)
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

export function displayNameOr(name, fallback) {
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

  // The picture is round in the chat list, so the person picks what the circle shows.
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
          <ImageCropModal file={cropSource} aspect={1} round maxWidth={1080} onCancel={() => setCropSource(null)} onConfirm={onCropped} />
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
const ASK_OVER = 50                    // members; a bigger group asks first unless told otherwise
/** How friends get in, by way: what is posted for each, and what is said after. */
const WAYS = {
  direct: { post: u => ['members', { username: u }], done: 'groups.room.directDone' },
  ask:    { post: u => ['invites', { to: [u] }],     done: 'groups.room.inviteDone' },
}

function InviteFriendsModal({ detail, onClose, onInvited, showToast }) {
  const { t, fmt } = useI18n()
  const [friends, setFriends] = useState([])
  const [selected, setSelected] = useState([])
  const [way, setWay] = useState(detail.member_count > ASK_OVER ? 'ask' : 'direct')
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
      const [path, body] = WAYS[way].post(friend.username)
      const d = await api.post(`/api/groups/${detail.id}/${path}`, body)
      if (d.ok) invited++
    }
    await onInvited()
    setBusy(false)
    showToast(t(WAYS[way].done, {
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
            {error && <div className="alert alert-danger py-2" role="alert">{error}</div>}
            {loading ? (
              <div className="gr-empty" role="status">{t('groups.room.inviteLoading')}</div>
            ) : !error && eligible.length === 0 ? (
              <div className="gr-empty" role="status">{t('groups.room.inviteEmpty')}</div>
            ) : (
              <>
              <TabBar name="invite-way" className="mb-3" label={t('groups.room.inviteTitle')} value={way} onChange={setWay} disabled={busy}
                      tabs={Object.keys(WAYS).map(key => ({ key, label: t(`groups.invite.way.${key}`) }))} />
              <ul className="gr-member-list">
                {eligible.map(friend => {
                  const name = displayNameOr(nameForMe(friend), t('common.member'))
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
              </>
            )}
          </div>
          <div className="modal-footer">
            <button type="button" className="btn btn-outline-secondary" disabled={busy} onClick={close}>
              {t('common.cancel')}
            </button>
            <button type="submit" className="btn btn-primary" disabled={loading || busy || chosen.length === 0}>
              {busy ? t('common.sending') : t(`groups.invite.way.${way}`)}
            </button>
          </div>
        </form>
      )}
    </Modal>
  )
}

/** The list of categories, read once per visit to Chats. */
export function useGroupCategories() {
  const [list, setList] = useState([])
  useEffect(() => {
    api.get('/api/groups/categories').then(d => { if (d.ok && Array.isArray(d.categories)) setList(d.categories) })
  }, [])
  return list
}

function TitledModal({ title, onClose, size, children }) {
  const { t } = useI18n()
  return (
    <Modal onClose={onClose} title={title} size={size}>
      {({ titleId }) => (
        <>
          <div className="modal-header">
            <h5 className="modal-title fw-semibold" id={titleId}>{title}</h5>
            <button type="button" className="btn-close" aria-label={t('common.close')} onClick={onClose} />
          </div>
          <div className="modal-body">{children}</div>
        </>
      )}
    </Modal>
  )
}

/** Cover, rules, owner, description: what a group says about itself. */
function GroupAbout({ g, categories }) {
  const { t, lang } = useI18n()
  return (
    <div className="gr-about">
      {g.cover_url && (
        <div className="gr-about__cover">
          <FramedPhoto src={g.cover_url} alt={t('groups.room.coverAlt', { name: g.name })}
                       frame={COVER_ASPECT} maxCropped={COVER_MAX_CROPPED} />
        </div>
      )}
      <div className="gr-about__pills">
        <span className={`gr-pill gr-pill--${g.visibility}`}>{visibilityLabel(t, g.visibility)}</span>
        <span className={`gr-pill gr-pill--${g.join_policy}`}>{policyLabel(t, g.join_policy)}</span>
        {g.category && (
          <span className="gr-pill"><i className="fas fa-tag" aria-hidden="true" />
            {' '}{categoryLabel(categories, g.category, lang) || t('groups.card.noCategory')}
          </span>
        )}
      </div>
      <dl>
        <dt>{t('groups.room.ownerLabel')}</dt>
        <dd>{displayNameOr(g.owner_display, t('groups.neutralLabel'))}</dd>
        {g.description && <><dt>{t('groups.room.description')}</dt><dd>{g.description}</dd></>}
        {g.recruit && <><dt>{t('groups.room.recruit')}</dt><dd>{g.recruit}</dd></>}
      </dl>
    </div>
  )
}

// ── One group, in the right pane of Chats ───────────────────────────────────
/* A member gets the conversation, laid out like the one with a friend;
   anyone else gets what the group says about itself and a way in. `onChanged`
   tells the page its list is out of date. */
export function GroupPane({ group, categories, onClose, onChanged, showToast }) {
  const { t, fmt } = useI18n()
  const { user } = useAuth()
  const { clearGroupUnread } = useNotifications()
  const { withLoading } = useLoading()
  const me = user.username
  const [detail, setDetail] = useState(group)
  const chat = useLoad(d => d.messages || [])   // read every few seconds, so a failed refresh stays quiet
  const { data: messages, load } = chat
  const [draft, setDraft] = useState('')
  const draftRef = useRef(null)
  const stickers = useStickerInput({ inputRef: draftRef, value: draft, setValue: setDraft, max: 1000,
    onFull: () => showToast(t('stickers.full'), 'warning') })
  const [replyTo, setReplyTo] = useState(null)   // the message being answered
  const [flashId, jumpToMessage] = useJumpToMessage()
  const [dialog, setDialog] = useState(null)   // 'members' | 'invite' | 'edit' | 'about' | 'leave' | 'archive'
  const [confirmKick, setConfirmKick] = useState(null)
  const isOwner  = detail.owner === me
  const isMember = detail.my_status === 'member' || isOwner

  const refreshDetail = useCallback(async (member = isMember) => {
    const r = await api.get(`/api/groups/${detail.id}${member ? '' : '/preview'}`)
    if (r.ok) setDetail(prev => ({ ...prev, ...r.group }))
  }, [detail.id, isMember])

  // The list's card has no members or requests; the whole group is read on opening, and again when someone joins or leaves.
  useEffect(() => { refreshDetail() }, [refreshDetail, group.member_count])
  useSocketEvent('group_added', (d) => { if (d.gid === detail.id) refreshDetail(true) })

  const loadMessages = useCallback(async () => {
    if (isMember) await load(`/api/groups/${detail.id}/messages`)
  }, [detail.id, isMember, load])

  useEffect(() => { loadMessages() }, [loadMessages])
  useSocketEvent('group_message', (d) => { if (d.group_id === detail.id) loadMessages() })

  // Polling starts once messages are in: until then the loader or Retry stays put.
  const polling = isMember && chat.data !== null
  useEffect(() => {
    if (!polling) return
    let busy = false   // on a slow line, wait for one answer before asking again
    const timer = setInterval(async () => {
      if (busy) return
      busy = true
      await loadMessages()
      busy = false
    }, MESSAGE_POLL_MS)
    return () => clearInterval(timer)
  }, [polling, loadMessages])

  // While this group is open nothing in it counts as unread, here or on the server.
  useEffect(() => {
    window.__hzActiveGroup = detail.id
    return () => { window.__hzActiveGroup = null }
  }, [detail.id])
  const newestId = messages?.at(-1)?.id
  useEffect(() => {
    if (!polling) return
    clearGroupUnread(detail.id)
    api.post(`/api/groups/${detail.id}/read`)
  }, [polling, newestId, detail.id, clearGroupUnread])

  // A reader at the newest message stays there when one arrives or the picker
  // takes height; one scrolled up is left where they are.
  const listRef = useRef(null)
  const atNewest = useRef(true)
  const keepNewest = () => {
    if (atNewest.current && listRef.current) listRef.current.scrollTop = listRef.current.scrollHeight
  }
  useLayoutEffect(keepNewest, [messages, stickers.open, replyTo])

  const fail = (d) => showToast(errText(d, t, 'groups.actionFailed'), 'danger')

  const sendMsg = async () => {
    const content = stickers.stored.trim()
    if (!content) return
    if (stickers.over) { showToast(t('stickers.full'), 'warning'); return }
    const r = await api.post(`/api/groups/${detail.id}/messages`, { content, reply_to: replyTo?.id })
    if (!r.ok) { fail(r); return }
    setDraft('')
    setReplyTo(null)
    atNewest.current = true
    loadMessages()
    onChanged()
  }

  const changeMessage = async (request, then) => {
    const r = await request
    if (!r.ok) { fail(r); return }
    loadMessages()
    then?.()
  }
  // Someone recalled the message while it was being answered.
  const replyGone = !!replyTo && !!messages?.find(m => m.id === replyTo.id)?.deleted_at
  useEffect(() => { if (replyGone) setReplyTo(null) }, [replyGone])

  const nameOf = (username) => username === me ? t('friends.you')
    : displayNameOr(detail.members?.find(m => m.username === username)?.display_name, t('groups.neutralLabel'))
  /** What a bubble or the reply bar shows of another message. */
  const quoteOf = ({ sender, sender_display, content }) => ({
    name: sender === me ? t('friends.you') : displayNameOr(sender_display, t('groups.neutralLabel')),
    text: content == null ? null : <StickerText text={content} />,
  })

  const applyEdit = async ({ fields, coverFile, removeExistingCover }) => {
    const d = await withLoading((async () => {
      const r = await api.put(`/api/groups/${detail.id}`, fields)
      if (!r.ok) return r
      if (coverFile) return uploadCover(detail.id, coverFile)
      if (removeExistingCover && detail.cover_url) return api.delete(`/api/groups/${detail.id}/cover`)
      return r
    })(), { label: t('groups.form.savingEdit') })
    if (!d.ok) { fail(d); return }
    setDialog(null)
    await refreshDetail()
    showToast(t('groups.toast.saved'))
    onChanged()
  }

  /** Leave or archive: either way the group is no longer yours to read. */
  const quit = async (request, toast) => {
    setDialog(null)
    const d = await request
    if (!d.ok) { fail(d); return }
    showToast(t(toast))
    onChanged()
    onClose()
  }

  const kick = async () => {
    const victim = confirmKick
    setConfirmKick(null)
    const d = await api.delete(`/api/groups/${detail.id}/members/${victim.username}`)
    if (!d.ok) { fail(d); return }
    showToast(t('groups.toast.memberRemoved'))
    refreshDetail()
    onChanged()
  }

  const closeDialog = () => setDialog(null)
  const menu = isMember && [
    { icon: 'fa-users', label: t('groups.room.members'), onClick: () => setDialog('members') },
    isOwner && { icon: 'fa-user-plus', label: t('groups.room.invite'), onClick: () => setDialog('invite') },
    isOwner && { icon: 'fa-pen', label: t('groups.room.editSettings'), onClick: () => setDialog('edit') },
    { icon: 'fa-circle-info', label: t('groups.room.about'), onClick: () => setDialog('about') },
    isOwner
      ? { icon: 'fa-box-archive', label: t('groups.room.archive'), danger: true, onClick: () => setDialog('archive') }
      : { icon: 'fa-sign-out-alt', label: t('groups.leave'), danger: true, onClick: () => setDialog('leave') },
  ].filter(Boolean)

  return (
    <>
      <ChatHead avatar={<Avatar group display={detail.name} avatar={detail.cover_url} size={36} />}
                title={detail.name} sub={t('groups.memberCount', { count: detail.member_count ?? 0, n: fmt.number(detail.member_count ?? 0) })}
                menu={menu} onClose={onClose} />

      {!isMember ? (
        <div className="gr-pane">
          <GroupAbout g={detail} categories={categories} />
          <JoinPanel
            group={detail}
            onJoined={async (kind) => {
              await refreshDetail()
              if (kind === 'joined') showToast(t('groups.toast.joined'))
              if (kind === 'withdrawn') showToast(t('groups.toast.withdrawn'))
              onChanged()
            }}
            onRequested={async () => { await refreshDetail(); showToast(t('groups.toast.requested')) }}
            onError={(msg) => showToast(msg, 'danger')}
          />
        </div>
      ) : (
        <>
          <div className="fr-msgs" ref={listRef}
               onScroll={({ currentTarget: el }) => { atNewest.current = el.scrollHeight - el.scrollTop - el.clientHeight < 40 }}>
            {!messages ? <LoadState of={chat} /> : messages.length === 0 ? (
              <div className="fr-empty my-auto"><p>{t('groups.noMessages')}</p></div>
            ) : messages.map((m, i) => {
              const prev = messages[i - 1]
              const day = dayLabel(m.created_at, t, fmt)
              const newDay = !prev || dayLabel(prev.created_at, t, fmt) !== day
              const isMe = m.sender === me
              const sender = displayNameOr(m.sender_display, t('groups.neutralLabel'))
              const bubble = !m.deleted_at && (
                <ChatBubble message={m} isMe={isMe} me={me} nameOf={nameOf} className={flashId === m.id ? 'is-flash' : ''}
                            quote={m.reply_to && quoteOf(m.reply_to)}
                            onQuote={() => { if (jumpToMessage(m.reply_to.id)) atNewest.current = false }}
                            onReact={emoji => changeMessage(api.put(`/api/groups/${detail.id}/messages/${m.id}/reaction`, { emoji }))}
                            actions={m.kind !== 'system' && messageActions(t, {
                              text: m.content,
                              notify: showToast,
                              onReply: () => { setReplyTo(m); draftRef.current?.focus({ preventScroll: true }) },
                              onRecall: isMe && (() => changeMessage(api.delete(`/api/groups/${detail.id}/messages/${m.id}`), onChanged)),   // the list may show it
                            })}>
                  <StickerText text={m.content} />
                  <small>{fmt.time(m.created_at)}</small>
                </ChatBubble>
              )
              return (
                <React.Fragment key={m.id}>
                  {newDay && <div className="fr-day">{day}</div>}
                  {!bubble ? (
                    <RecalledLine>{isMe ? t('friends.msg.youRecalled') : t('groups.recalledBy', { name: sender })}</RecalledLine>
                  ) : isMe ? bubble : (
                    <div className="fr-from">
                      <Avatar display={sender} avatar={m.sender_avatar} size={32} />
                      <div>
                        {(newDay || prev.sender !== m.sender || prev.deleted_at) && <b>{sender}</b>}
                        {bubble}
                      </div>
                    </div>
                  )}
                </React.Fragment>
              )
            })}
          </div>

          {replyTo && <ReplyBar {...quoteOf(replyTo)} onCancel={() => setReplyTo(null)} />}
          <div className="fr-compose">
            <StickerToggle open={stickers.open} controls="gr-stickers" onToggle={stickers.toggle} />
            <input
              ref={draftRef} {...stickers.fieldProps} className="fr-compose__in stk-field"
              onKeyDown={e => { if (e.key === 'Enter' && !e.shiftKey && !isImeEnter(e)) { e.preventDefault(); sendMsg() } }}
              placeholder={t('friends.pane.placeholder')}
              aria-label={t('groups.inputAria')} enterKeyHint="send" />
            {stickers.note}
            <SendButton onClick={sendMsg} disabled={!draft.trim()} />
          </div>
          <StickerPanel id="gr-stickers" stickers={stickers} onSettled={keepNewest} />
        </>
      )}

      {dialog === 'edit' && (
        <TitledModal title={t('groups.room.editTitle')} size="modal-lg" onClose={closeDialog}>
          <GroupForm initial={detail} categories={categories} busy={false}
                     submitLabel={t('groups.form.saveEdit')} savingLabel={t('groups.form.savingEdit')}
                     onSubmit={applyEdit} onCancel={closeDialog} />
        </TitledModal>
      )}

      {dialog === 'about' && (
        <TitledModal title={t('groups.room.about')} onClose={closeDialog}>
          <GroupAbout g={detail} categories={categories} />
        </TitledModal>
      )}

      {dialog === 'invite' && (
        <InviteFriendsModal detail={detail} onClose={closeDialog} showToast={showToast}
                            onInvited={() => { refreshDetail(); onChanged() }} />
      )}

      {dialog === 'members' && (
        <TitledModal title={t('groups.room.members')} onClose={closeDialog}>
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
                            onClick={() => setConfirmKick({ ...m, name })}>
                      <i className="fas fa-user-minus" aria-hidden="true" /> {t('groups.kick')}
                    </button>
                  )}
                </li>
              )
            })}
          </ul>
        </TitledModal>
      )}

      {dialog === 'archive' && (
        <ConfirmDialog
          title={t('groups.room.archiveTitle')} itemName={detail.name}
          message={t('groups.room.archiveConfirm')} confirmLabel={t('groups.room.archive')}
          onConfirm={() => quit(api.post(`/api/groups/${detail.id}/archive`), 'groups.toast.archived')}
          onClose={closeDialog} />
      )}
      {dialog === 'leave' && (
        <ConfirmDialog
          title={t('groups.leave')} itemName={detail.name} destructive
          message={t('common.cannotUndo')} confirmLabel={t('groups.leave')}
          onConfirm={() => quit(api.delete(`/api/groups/${detail.id}/members/${me}`), 'groups.toast.left')}
          onClose={closeDialog} />
      )}
      {confirmKick && (
        <ConfirmDialog
          title={t('groups.room.kickTitle')} itemName={confirmKick.name} destructive
          message={t('groups.room.kickConfirm', { name: confirmKick.name })} confirmLabel={t('groups.kick')}
          onConfirm={kick} onClose={() => setConfirmKick(null)} />
      )}
    </>
  )
}

// ── Find a group ────────────────────────────────────────────────────────────
export function GroupFinder({ categories, onOpen, onClose, showToast }) {
  const { t, lang } = useI18n()
  const [category, setCategory] = useState('')
  const [search, setSearch] = useState('')
  const [query, setQuery] = useState('')
  const lobby = useLoad(d => d.groups || [], showToast)
  const { load } = lobby

  useEffect(() => {
    const id = setTimeout(() => setQuery(search.trim()), 250)
    return () => clearTimeout(id)
  }, [search])

  useEffect(() => {
    const params = new URLSearchParams()
    if (category) params.set('category', category)
    if (query) params.set('q', query)
    load(`/api/groups/lobby?${params}`)
  }, [category, query, load])

  return (
    <>
      <ChatHead title={t('groups.find')} onClose={onClose} />
      <div className="gr-pane">
        <div className="gr-filters">
          <SearchBox value={search} onChange={setSearch} placeholder={t('groups.discover.searchPlaceholder')} />
          <Chips label={t('groups.form.category')} value={category} onChange={setCategory} options={[
            { key: '', label: t('groups.discover.allCategories') },
            ...categories.map(c => ({ key: c.slug, label: (lang === 'zh' && c.label_zh) || c.label })),
          ]} />
        </div>
        {!lobby.data ? <LoadState of={lobby} /> : lobby.data.length === 0 ? (
          <div className="gr-empty gr-empty--state">
            <i className="fas fa-user-group" aria-hidden="true" />
            <p>{t(query || category ? 'groups.discover.noResults' : 'groups.discover.empty')}</p>
          </div>
        ) : (
          <div className="gr-grid">
            {lobby.data.map(g => <GroupCard key={g.id} g={g} categories={categories} onOpen={onOpen} />)}
          </div>
        )}
      </div>
    </>
  )
}

// ── Start a group ───────────────────────────────────────────────────────────
export function GroupCreate({ categories, onCreated, onClose, showToast }) {
  const { t } = useI18n()
  const { withLoading } = useLoading()
  const [busy, setBusy] = useState(false)

  const create = async ({ fields, coverFile }) => {
    if (busy) return
    setBusy(true)
    const d = await withLoading((async () => {
      const r = await api.post('/api/groups', fields)
      if (!r.ok || !coverFile) return r
      const c = await uploadCover(r.group.id, coverFile)
      return c.ok ? { ...r, group: c.group || r.group } : c
    })(), { label: t('groups.form.submitting') })
    setBusy(false)
    if (!d.ok) { showToast(errText(d, t, 'groups.createFailed'), 'danger'); return }
    showToast(t('groups.toast.created'))
    onCreated(d.group)
  }

  return (
    <>
      <ChatHead title={t('groups.new')} onClose={onClose} />
      <div className="gr-pane">
        <GroupForm categories={categories} busy={busy}
                   submitLabel={t('groups.form.submit')} savingLabel={t('groups.form.submitting')}
                   onSubmit={create} onCancel={onClose} />
      </div>
    </>
  )
}
