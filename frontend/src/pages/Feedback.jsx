import React, { useState, useEffect, useRef } from 'react'
import { pageIcon } from '../nav'
import { PageHead } from '../components/PageShell'
import { Toast, useToast } from '../components/ModuleShell'
import LoadState, { useLoad } from '../components/LoadState'
import { useNavigate } from 'react-router-dom'
import { api } from '../api'
import { useAuth } from '../App'
import ReportMenu from '../components/ReportMenu'
import ZodiacPill from '../components/ZodiacPill'
import { useI18n, usePageTitle, errText } from '../i18n'
import { parseTs } from '../i18n/fmt'
import { mbtiBadgeClass } from '../lib/mbti'
import { StickerPicker, StickerText, StickerToggle, useStickerInput } from '../components/Stickers'
import { BOARD_PAGE_SIZE, columnCount, dealColumns, pageCount } from '../lib/boardColumns'

/* Message Board.
   Every UI string comes from board.* / common.*. A message's text, the
   author's display name and MBTI type are user content and stay as typed.
   Card colours are server keys (market_db.POST_COLORS); their names live
   under board.color.<key> and the page resolves them by key, falling back
   to the server's label for a key the dictionary does not know yet. */

/** How many columns the list gets, from its own width (not the window's:
 *  an open sidebar narrows the list without narrowing the window). A phone
 *  stays one column on its side as well. */
function useColumns(ref) {
  const [cols, setCols] = useState(1)
  useEffect(() => {
    const el = ref.current
    if (!el) return undefined
    const measure = () => setCols(columnCount(el.getBoundingClientRect().width, Math.min(window.innerWidth, window.innerHeight)))
    measure()
    // The window too: a phone turned sideways changes its short side.
    window.addEventListener('resize', measure)
    const ro = typeof ResizeObserver === 'undefined' ? null : new ResizeObserver(measure)
    ro?.observe(el)
    return () => { window.removeEventListener('resize', measure); ro?.disconnect() }
  }, [ref])
  return cols
}

const MAX_LEN = 500   // same as feedback_controller, counted on the stored text

/** Within a day: a relative phrase in the reader's language; older: the date. */
function timeAgo(isoStr, fmt) {
  const ms = Date.now() - parseTs(isoStr)
  if (Math.abs(ms) < 86400 * 1000) return fmt.relative(-Math.max(0, ms))
  return fmt.date(isoStr)
}

const COLOR_KEYS = ['default', 'blue', 'green', 'clay', 'plum', 'rose', 'teal', 'amber']
const colorName = (t, c) => (COLOR_KEYS.includes(c?.key) ? t(`board.color.${c.key}`) : (c?.label || c?.key || ''))

function UserAvatar({ displayName, avatarUrl, size = 36 }) {
  if (avatarUrl) {
    return (
      <img src={avatarUrl} alt={displayName}
        className="rounded-circle flex-shrink-0"
        style={{ width: size, height: size, objectFit: 'cover' }} />
    )
  }
  return (
    <div className="rounded-circle d-flex align-items-center justify-content-center flex-shrink-0"
      style={{
        width: size, height: size,
        background: 'var(--accent-soft)', color: 'var(--accent-text)',
        fontWeight: 700, fontSize: size * 0.38,
      }}>
      {displayName?.[0]?.toUpperCase() || '?'}
    </div>
  )
}

// Each message's color is only ever a key — the real color values come from
// the whitelist the server sends, so clients cannot invent shades. The key
// tints the card background (see .fb-card in index.css); the author's name
// and avatar never change with it.
const colorStyle = (key) => ({ ['--fb-c']: `var(--fb-color-${key || 'default'})` })

/* One trigger showing the chosen color; tapping it opens a small palette
   anchored underneath. Outside click and Escape close it, and picking a
   color closes it too. Locked (below Lv2) the trigger explains instead of
   opening. The compose card behind it wears the chosen tint, so what you
   see while typing is what the posted card will look like. */
function ColorPicker({ colors, value, canColor, disabled, onChange, onLocked }) {
  const { t } = useI18n()
  const [open, setOpen] = useState(false)
  const ref = useRef(null)
  const triggerRef = useRef(null)
  const current = colors.find(c => c.key === value) || colors[0]
  const currentName = colorName(t, current)
  const lockedHint = t(disabled ? 'board.anonColorHint' : 'board.colorLocked')

  useEffect(() => { if (disabled) setOpen(false) }, [disabled])

  useEffect(() => {
    if (!open) return
    const onDoc = (e) => { if (!ref.current?.contains(e.target)) setOpen(false) }
    const onKey = (e) => {
      if (e.key !== 'Escape') return
      setOpen(false)
      triggerRef.current?.focus()
    }
    document.addEventListener('mousedown', onDoc)
    document.addEventListener('keydown', onKey)
    return () => {
      document.removeEventListener('mousedown', onDoc)
      document.removeEventListener('keydown', onKey)
    }
  }, [open])

  const pick = (key) => {
    onChange(key)
    setOpen(false)
    triggerRef.current?.focus()
  }

  return (
    <div className="fb-palette" ref={ref}>
      <button type="button" ref={triggerRef} disabled={disabled}
              aria-describedby={disabled ? 'board-anon-color-hint' : undefined}
              className={'fb-palette__trigger' + (canColor ? '' : ' is-locked')}
              aria-haspopup="dialog" aria-expanded={canColor ? open : undefined}
              aria-label={canColor ? t('board.cardColor', { name: currentName }) : lockedHint}
              title={canColor ? t('board.cardColor', { name: currentName }) : lockedHint}
              style={colorStyle(current.key)}
              onClick={() => (canColor ? setOpen(o => !o) : onLocked())}>
        <span className="fb-palette__dot" aria-hidden="true" />
        <span className="fb-palette__label">{currentName}</span>
        <i className={'fas ' + (canColor ? (open ? 'fa-chevron-up' : 'fa-chevron-down') : 'fa-lock')} aria-hidden="true" />
      </button>
      {open && !disabled && (
        <div className="fb-palette__pop" role="dialog" aria-label={t('board.chooseColor')}>
          <div className="fb-palette__grid" role="radiogroup" aria-label={t('board.cardColorLabel')}>
            {colors.map(c => {
              const active = c.key === value
              return (
                <button key={c.key} type="button" role="radio" aria-checked={active}
                        aria-label={colorName(t, c)} title={colorName(t, c)}
                        className={'fb-color-swatch' + (active ? ' is-active' : '')}
                        style={colorStyle(c.key)}
                        onClick={() => pick(c.key)}>
                  <span className="fb-color-swatch__dot" aria-hidden="true" />
                  {active && <i className="fas fa-check fb-color-swatch__check" aria-hidden="true" />}
                </button>
              )
            })}
          </div>
          <div className="fb-palette__hint">{t('board.colorHint')}</div>
        </div>
      )}
    </div>
  )
}

function QuoteBlock({ replyTo }) {
  const { t } = useI18n()
  return (
    <div className="fb-quote rounded px-2 py-1 mb-2"
      style={{ background: 'var(--bg-subtle)', borderLeft: '3px solid var(--border-medium)', fontSize: '.8rem' }}>
      <span className="fw-semibold">{replyTo.is_anonymous ? t('common.anonymous') : replyTo.display_name}</span>
      <p className="mb-0 text-muted" style={{
        overflow: 'hidden', display: '-webkit-box',
        WebkitLineClamp: 2, WebkitBoxOrient: 'vertical',
        whiteSpace: 'pre-wrap',
      }}>
        <StickerText text={replyTo.content} />
      </p>
    </div>
  )
}

function LikeBtn({ liked, count, onClick }) {
  const { t } = useI18n()
  return (
    <button type="button" className="btn btn-sm btn-link p-0 d-flex align-items-center gap-1"
      style={{ color: liked ? 'var(--accent-text)' : '#6c757d', fontSize: '.82rem', textDecoration: 'none' }}
      aria-pressed={liked} aria-label={t(liked ? 'board.unlike' : 'board.like')}
      onClick={onClick}>
      <i className={liked ? 'fas fa-thumbs-up' : 'far fa-thumbs-up'} aria-hidden="true" />
      {count > 0 && <span>{count}</span>}
    </button>
  )
}

function AnonymousAvatar({ size = 36 }) {
  return <span className="fb-anon-avatar rounded-circle d-flex align-items-center justify-content-center flex-shrink-0"
    style={{ width: size, height: size }} aria-hidden="true"><i className="fas fa-user-secret" /></span>
}

function MsgCard({ m, topLevelId, currentUser, isAdmin, isReply, onLike, onReply, onDelete, onNote, onBlocked, navigate }) {
  const { t, fmt } = useI18n()
  const isMine = m.is_mine ?? (m.username === currentUser)
  const ck = m.is_anonymous ? 'default' : (m.color_key || 'default')
  return (
    <div className={'fb-msg fb-msg--' + ck} style={{ padding: isReply ? '8px 12px' : undefined, ...colorStyle(ck) }}>
      {m.reply_to && <QuoteBlock replyTo={m.reply_to} />}

      <div className="d-flex align-items-center gap-2 mb-1">
        {m.is_anonymous ? <AnonymousAvatar size={isReply ? 28 : 36} /> : <button type="button" className="btn p-0 border-0 bg-transparent" style={{ cursor: 'pointer' }}
                onClick={() => navigate('/u/' + m.username)}
                aria-label={t('board.viewProfile', { name: m.display_name || t('common.member') })}>
          <UserAvatar displayName={m.display_name} avatarUrl={m.avatar_url} size={isReply ? 28 : 36} />
        </button>}
        <div className="flex-grow-1 overflow-hidden d-flex align-items-center flex-wrap gap-1">
          <span className="fb-msg__name fw-semibold" style={{ fontSize: isReply ? '.88rem' : '1rem' }}>
            {m.is_anonymous ? t('common.anonymous') : (m.display_name || t('common.member'))}
          </span>
          {!m.is_anonymous && m.mbti_type && <span className={`mbti-badge mbti-badge--sm ${mbtiBadgeClass(m.mbti_type)}`}>{m.mbti_label || m.mbti_type}</span>}
          {!m.is_anonymous && <ZodiacPill zodiac={m.zodiac} small />}
          {/* margin-left:auto right-aligns the date; it wraps before the badges do. */}
          <span className="text-muted" style={{ fontSize: '.75rem', marginLeft: 'auto', flexShrink: 0 }}>
            {timeAgo(m.created_at, fmt)}
          </span>
        </div>
      </div>

      <p className="mb-1 ms-1" style={{ whiteSpace: 'pre-wrap', lineHeight: 1.6, fontSize: isReply ? '.9rem' : '1rem' }}>
        <StickerText text={m.content} />
      </p>

      <div className="d-flex align-items-center flex-wrap gap-3 ms-1">
        <LikeBtn liked={m.liked_by_me} count={m.like_count} onClick={() => onLike(m.id, topLevelId)} />
        <button type="button" className="btn btn-sm btn-link p-0 text-muted text-nowrap"
          style={{ fontSize: '.82rem', textDecoration: 'none' }}
          onClick={() => onReply(m, topLevelId)}>
          <i className="fas fa-reply me-1" aria-hidden="true" />{t('board.reply')}
        </button>
        {m.is_anonymous && isMine && <span className="fb-anon-mine small">{t('board.anonMine')}</span>}
        {(isMine || isAdmin) && (
          <button type="button" className="btn btn-sm btn-link p-0 text-danger"
            style={{ fontSize: '.82rem', textDecoration: 'none' }}
            aria-label={t('board.deleteMessage')} title={t('board.deleteMessage')}
            onClick={() => onDelete(m.id, topLevelId)}>
            <i className="fas fa-trash-alt" aria-hidden="true" />
          </button>
        )}
        <ReportMenu
          className="ms-auto"
          target={{ type: 'message', id: m.id }}
          owner={m.is_anonymous ? undefined : m.username}
          ownerName={m.display_name}
          mine={isMine}
          onDone={onNote}
          onBlockChange={onBlocked}
        />
      </div>
    </div>
  )
}

export default function Feedback() {
  const { user }               = useAuth()
  const navigate               = useNavigate()
  const { t }                  = useI18n()
  usePageTitle('nav.messageBoard')
  const textareaRef            = useRef()
  const [toast, flash]         = useToast(3000)
  // Defensive: each row has the two array fields the UI iterates over, so a
  // server shape change can never white-screen the render.
  const board                  = useLoad(d => (Array.isArray(d.messages) ? d.messages : []).map(m => ({
    ...m,
    top_replies: Array.isArray(m.top_replies) ? m.top_replies : [],
    reply_count: typeof m.reply_count === 'number' ? m.reply_count : 0,
    color_key: m.color_key || 'default',
  })), flash)
  const messages               = board.data || []
  const setMsgs                = board.setData
  const [page, setPage]        = useState(1)
  const [total, setTotal]      = useState(0)
  const [perPage, setPerPage]  = useState(BOARD_PAGE_SIZE)
  const listRef = useRef(null)
  const cols = useColumns(listRef)
  const [expanded, setExpanded] = useState({})   // { [msgId]: Reply[] | 'loading' }
  const [content, setContent]  = useState('')
  const [replyTo, setReplyTo]  = useState(null)  // { id, display_name, content, topLevelId }
  const [posting, setPosting]  = useState(false)
  const [pendingDel, setPending] = useState(null)
  const [colors, setColors]    = useState([{ key: 'default' }])
  const [canColor, setCanColor] = useState(false)
  const [colorKey, setColorKey] = useState('default')
  const [anonymous, setAnonymous] = useState(false)
  const [anonLeft, setAnonLeft] = useState(null)

  const stickers = useStickerInput({ inputRef: textareaRef, value: content, setValue: setContent, max: MAX_LEN,
    onFull: () => flash(t('stickers.full'), 'warning') })
  const { stored } = stickers

  const totalPages = pageCount(total, perPage)
  const isAdmin = user?.role_info?.permissions?.includes('admin')

  useEffect(() => { load(1) }, [])

  useEffect(() => () => {
    if (pendingDel) {
      clearTimeout(pendingDel.timerId)
      api.delete('/api/feedback/messages/' + pendingDel.id)
    }
  }, []) // eslint-disable-line

  // One key for every page: the page on screen stays until the next one is here.
  const load = (p) => board.load('messages', async () => {
    const d = await api.get('/api/feedback/messages?page=' + p)
    if (d.ok) {
      setTotal(typeof d.total === 'number' ? d.total : (d.messages || []).length)
      setPerPage(Number(d.per_page) > 0 ? Number(d.per_page) : BOARD_PAGE_SIZE)
      setPage(p)
      setExpanded({})
      if (Array.isArray(d.colors) && d.colors.length > 0) setColors(d.colors)
      setCanColor(!!d.can_color)
      setAnonLeft(d.anon_left ?? null)
    }
    return d
  })

  // ── Reply ─────────────────────────────────────────────────────────────────────
  const startReply = (m, topLevelId) => {
    setReplyTo({ id: m.id, display_name: m.display_name, is_anonymous: m.is_anonymous, content: m.content, topLevelId })
    textareaRef.current?.focus()
  }

  // ── Submit ─────────────────────────────────────────────────────────────────
  const submit = async (e) => {
    e.preventDefault()
    if (!content.trim()) return
    setPosting(true)
    const d = await api.post('/api/feedback/messages', {
      content:     stored.trim(),
      reply_to_id: replyTo ? replyTo.id : null,
      color_key:   !anonymous && canColor ? colorKey : 'default',
      anonymous,
    })
    setPosting(false)
    if (d.ok) {
      setContent('')
      stickers.setOpen(false)
      setColorKey('default')
      setAnonymous(false)
      setAnonLeft(d.anon_left ?? null)
      const capturedReply = replyTo
      setReplyTo(null)
      if (!capturedReply) {
        // New top-level: prepend and adjust total
        if (!board.data) board.reload()   // posted while the list had not loaded
        else setMsgs(prev => [{ ...d.message, reply_count: 0, top_replies: [] }, ...prev.slice(0, perPage - 1)])
        setTotal(t => t + 1)
      } else {
        // Reply: reload page to get updated reply counts + ordering
        await load(page)
        // If the thread was expanded, reload its replies too
        const tid = capturedReply.topLevelId
        if (expanded[tid] && expanded[tid] !== 'loading') {
          const r = await api.get('/api/feedback/messages/' + tid + '/replies')
          if (r.ok) setExpanded(prev => ({ ...prev, [tid]: r.replies }))
        }
      }
    } else {
      flash(errText(d, t), 'danger')
    }
  }

  // ── Like ──────────────────────────────────────────────────────────────────────
  const toggleLike = async (msgId, topLevelId) => {
    const d = await api.post('/api/feedback/messages/' + msgId + '/like')
    if (!d.ok) return
    const patch = (m) => m.id === msgId ? { ...m, like_count: d.like_count, liked_by_me: d.liked } : m

    if (!topLevelId) {
      // top-level message
      setMsgs(prev => prev?.map(patch))
    } else {
      // reply — update in top_replies and/or expanded
      setMsgs(prev => prev?.map(m =>
        m.id === topLevelId
          ? { ...m, top_replies: m.top_replies.map(patch) }
          : m
      ))
      setExpanded(prev => {
        const reps = prev[topLevelId]
        if (!reps || reps === 'loading') return prev
        return { ...prev, [topLevelId]: reps.map(patch) }
      })
    }
  }

  // ── Delete with undo ──────────────────────────────────────────────────────────
  const remove = (msgId, topLevelId) => {
    // Find the message
    let msg = null
    if (!topLevelId) {
      msg = messages.find(m => m.id === msgId)
    } else {
      const parent = messages.find(m => m.id === topLevelId)
      msg = parent?.top_replies?.find(r => r.id === msgId)
        || (expanded[topLevelId] !== 'loading' && expanded[topLevelId]?.find(r => r.id === msgId))
    }
    if (!msg) return

    if (pendingDel) {
      clearTimeout(pendingDel.timerId)
      api.delete('/api/feedback/messages/' + pendingDel.id)
      setPending(null)
    }

    // Optimistic remove
    if (!topLevelId) {
      setMsgs(prev => prev?.filter(m => m.id !== msgId))
      setTotal(t => t - 1)
    } else {
      setMsgs(prev => prev?.map(m =>
        m.id === topLevelId
          ? { ...m,
              reply_count: Math.max(0, m.reply_count - 1),
              top_replies: m.top_replies.filter(r => r.id !== msgId) }
          : m
      ))
      setExpanded(prev => {
        const reps = prev[topLevelId]
        if (!reps || reps === 'loading') return prev
        return { ...prev, [topLevelId]: reps.filter(r => r.id !== msgId) }
      })
    }

    const timerId = setTimeout(() => {
      api.delete('/api/feedback/messages/' + msgId)
      setPending(null)
    }, 5000)
    setPending({ id: msgId, msg, timerId, topLevelId })
  }

  const undoDelete = () => {
    if (!pendingDel) return
    clearTimeout(pendingDel.timerId)
    const { msg, topLevelId } = pendingDel
    if (!topLevelId) {
      setMsgs(prev => {
        const next = [...prev, msg]
        next.sort((a, b) => parseTs(b.created_at) - parseTs(a.created_at))
        return next
      })
      setTotal(t => t + 1)
    } else {
      setMsgs(prev => prev?.map(m => {
        if (m.id !== topLevelId) return m
        const next = [...m.top_replies, msg]
        next.sort((a, b) => (b.like_count - a.like_count) || parseTs(a.created_at) - parseTs(b.created_at))
        return { ...m, reply_count: m.reply_count + 1, top_replies: next.slice(0, 2) }
      }))
    }
    setPending(null)
  }

  // ── Expand / collapse replies ─────────────────────────────────────────────────
  const toggleExpand = async (msgId) => {
    if (expanded[msgId]) {
      setExpanded(prev => { const n = { ...prev }; delete n[msgId]; return n })
      return
    }
    setExpanded(prev => ({ ...prev, [msgId]: 'loading' }))
    const d = await api.get('/api/feedback/messages/' + msgId + '/replies')
    if (d.ok) setExpanded(prev => ({ ...prev, [msgId]: d.replies }))
    else setExpanded(prev => { const n = { ...prev }; delete n[msgId]; return n })
  }

  // ── Pagination ────────────────────────────────────────────────────────────────
  function Pagination() {
    if (totalPages <= 1) return null
    return (
      <nav className="d-flex justify-content-center align-items-center gap-2 mt-4" aria-label={t('board.pagination')}>
        <button type="button" className="btn btn-sm btn-outline-secondary" disabled={page <= 1}
          aria-label={t('board.prevPage')} onClick={() => load(page - 1)}>
          <i className="fas fa-chevron-left" aria-hidden="true" />
        </button>
        {Array.from({ length: totalPages }, (_, i) => i + 1).map(p => (
          <button key={p} type="button"
            className={'btn btn-sm ' + (p === page ? 'btn-primary' : 'btn-outline-secondary')}
            aria-current={p === page ? 'page' : undefined}
            aria-label={t('board.pageN', { n: p })}
            onClick={() => load(p)}>
            {p}
          </button>
        ))}
        <button type="button" className="btn btn-sm btn-outline-secondary" disabled={page >= totalPages}
          aria-label={t('board.nextPage')} onClick={() => load(page + 1)}>
          <i className="fas fa-chevron-right" aria-hidden="true" />
        </button>
      </nav>
    )
  }

  const replyName = replyTo?.is_anonymous ? t('common.anonymous') : replyTo?.display_name
  const sharedProps = { currentUser: user?.username, isAdmin, navigate, onNote: flash, onBlocked: () => board.reload() }

  // One top-level message with its replies. Shared by both layouts.
  const renderMessage = (m) => {
    const reps     = expanded[m.id]
    const isLoading = reps === 'loading'
    const allReps  = Array.isArray(reps) ? reps : null
    const showMore = m.reply_count > 2 && !allReps && !isLoading
    const showCollapse = Array.isArray(reps)

    return (
      <div key={m.id} className={'card fb-card shadow-sm px-4 py-3 fb-card--' + (m.color_key || 'default')}
           style={colorStyle(m.color_key || 'default')}>
        <MsgCard m={m} topLevelId={null}
          onLike={toggleLike} onReply={startReply} onDelete={remove}
          {...sharedProps} />

        {/* ── Reply section ── */}
        {(m.top_replies.length > 0 || m.reply_count > 0) && (
          <div className="fb-thread mt-2 ms-1">
            {/* show either expanded or top 2 */}
            {(allReps || m.top_replies).map(r => (
              <div key={r.id} className={'py-2 fb-reply fb-reply--' + (r.color_key || 'default')}
                style={colorStyle(r.color_key || 'default')}>
                <MsgCard m={r} topLevelId={m.id} isReply
                  onLike={toggleLike} onReply={startReply} onDelete={remove}
                  {...sharedProps} />
              </div>
            ))}

            {isLoading && (
              <div className="text-center py-2 text-muted small">
                <span className="spinner-border spinner-border-sm me-1" aria-hidden="true" />{t('common.loading')}
              </div>
            )}

            {showMore && (
              <button type="button" className="btn btn-link btn-sm p-0 mt-1 text-muted"
                style={{ fontSize: '.82rem', textDecoration: 'none' }}
                onClick={() => toggleExpand(m.id)}>
                <i className="fas fa-chevron-down me-1" aria-hidden="true" />
                {t('board.viewMore', { count: m.reply_count - 2, n: m.reply_count - 2 })}
              </button>
            )}

            {showCollapse && (
              <button type="button" className="btn btn-link btn-sm p-0 mt-1 text-muted"
                style={{ fontSize: '.82rem', textDecoration: 'none' }}
                onClick={() => toggleExpand(m.id)}>
                <i className="fas fa-chevron-up me-1" aria-hidden="true" />{t('board.collapse')}
              </button>
            )}
          </div>
        )}
      </div>
    )
  }

  return (
    <div className="page-shell page-shell--narrow fb-page">

      <Toast toast={toast} />

      {pendingDel && (
        <div className="alert alert-dark d-flex align-items-center gap-3 position-fixed bottom-0 start-50 translate-middle-x mb-4"
          style={{ zIndex: 9999, minWidth: 280, boxShadow: '0 4px 16px rgba(0,0,0,.2)' }} role="status">
          <i className="fas fa-trash-alt" aria-hidden="true" />
          <span className="flex-grow-1">{t('board.deleted')}</span>
          <button type="button" className="btn btn-sm btn-outline-light fw-semibold" onClick={undoDelete}>{t('board.undo')}</button>
        </div>
      )}

      <PageHead
        title={t('board.title')} icon={pageIcon('/feedback')}
        after={total > 0 && <span className="badge bg-secondary page-head__count" aria-label={t('board.total', { n: total })}>{total}</span>}
      />

      {/* ── Post box: wears the chosen tint, so this is the preview ── */}
      <div className={'card fb-card fb-card--compose p-3 mb-4 shadow-sm fb-card--' + (canColor ? colorKey : 'default')}
           style={colorStyle(canColor ? colorKey : 'default')}>
        {replyTo && (
          <div className="fb-quote d-flex align-items-start gap-2 rounded px-3 py-2 mb-2"
            style={{ background: 'var(--bg-subtle)', borderLeft: '3px solid var(--border-medium)', fontSize: '.85rem' }}>
            <div className="flex-grow-1 overflow-hidden">
              <span className="fw-semibold">{t('board.replyingTo', { name: replyName })}</span>
              <p className="mb-0 text-muted text-truncate"><StickerText text={replyTo.content} /></p>
            </div>
            <button type="button" className="btn btn-sm btn-link text-muted p-0 flex-shrink-0"
              onClick={() => setReplyTo(null)} title={t('board.cancelReply')} aria-label={t('board.cancelReply')}>
              <i className="fas fa-times" aria-hidden="true" />
            </button>
          </div>
        )}
        <form onSubmit={submit}>
          <div className="fb-compose-tools mb-2">
            <ColorPicker colors={colors} value={!anonymous && canColor ? colorKey : 'default'} canColor={canColor && !anonymous}
                         disabled={anonymous} onChange={setColorKey} onLocked={() => flash(t('board.colorLocked'), 'secondary')} />
            {user && <button type="button" className="fb-anon-toggle" aria-pressed={anonymous}
              aria-describedby="board-anon-hint board-anon-color-hint"
              onClick={() => { setAnonymous(a => !a); setColorKey('default') }}>
              <i className={'fas ' + (anonymous ? 'fa-check' : 'fa-user-secret')} aria-hidden="true" />{t('board.anonToggle')}
            </button>}
            <StickerToggle open={stickers.open} controls="fb-stickers" onToggle={stickers.toggle} />
            {/* What anonymous means, for screen readers. The visible preview
                block is gone; the pressed button carries the state. */}
            {user && <span className="visually-hidden">
              <span id="board-anon-hint">{t('board.anonHint')}</span>
              <span id="board-anon-color-hint">{t('board.anonColorHint')}</span>
            </span>}
          </div>
          {user && anonLeft !== null && anonLeft <= 1 && <p className="small mb-2" role="status">{t('board.anonLeft', { count: anonLeft })}</p>}
          <textarea ref={textareaRef}
            className="form-control stk-field border-0 mb-2" rows={3}
            placeholder={replyTo ? t('board.replyPlaceholder', { name: replyName }) : t('board.placeholder')}
            aria-label={replyTo ? t('board.replyPlaceholder', { name: replyName }) : t('board.placeholder')}
            {...stickers.fieldProps}
            style={{ resize: 'none', background: 'var(--bg-surface)', borderRadius: 8 }} />
          {stickers.note}
          {stickers.open && <StickerPicker id="fb-stickers" reveal onPick={stickers.insert} />}
          <div className="d-flex justify-content-between align-items-center">
            <span className="text-muted small">{t('board.counter', { n: stored.length, max: MAX_LEN })}</span>
            <button className="btn btn-primary btn-sm px-4"
              disabled={posting || !content.trim() || stickers.over}>
              {posting
                ? <span className="spinner-border spinner-border-sm" aria-hidden="true" />
                : <span><i className={'fas ' + (replyTo ? 'fa-reply' : 'fa-paper-plane') + ' me-1'} aria-hidden="true" />{t(replyTo ? 'board.reply' : 'board.post')}</span>
              }
            </button>
          </div>
        </form>
      </div>

      {/* ── Message list ──
          One column on a phone, two when the list is wide enough. The
          wrapper is always mounted so its width can be measured before the
          first message arrives. */}
      <div ref={listRef} className="fb-list-wrap">
        {!board.data ? <LoadState of={board} /> : messages.length === 0 ? (
          <div className="text-center text-muted py-5">
            <i className="fas fa-comment-slash fa-3x mb-3" aria-hidden="true" />
            <p>{t('board.empty')}</p>
          </div>
        ) : (
          <div className={'fb-list' + (cols > 1 ? ' fb-list--columns' : '')} data-columns={cols}>
            {dealColumns(messages, cols).map((col, i) => (
              <div key={i} className="fb-list__col">{col.map(renderMessage)}</div>
            ))}
          </div>
        )}
      </div>

      <Pagination />
    </div>
  )
}
