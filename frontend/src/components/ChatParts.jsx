import React, { useEffect, useRef, useState } from 'react'
import { useI18n } from '../i18n'
import { parseTs } from '../i18n/fmt'
import { StickerPicker } from './Stickers'

/* The pieces a chat with a friend and a chat with a group share. */

/** A friend is a circle, with a dot while online; a group (`square`) is its cover. */
export function Avatar({ display, avatar, size = 40, online = false, square = false }) {
  const { t } = useI18n()
  const box = { width: size, height: size }
  return (
    <span className={`fr-av${square ? ' fr-av--square' : ''}`} style={box}>
      {avatar
        ? <img src={avatar} alt="" />
        : (
          <span className="fr-av__fallback" aria-hidden="true" style={{ fontSize: size * 0.4 }}>
            {square ? <i className="fas fa-users" /> : display?.[0]?.toUpperCase() || '?'}
          </span>
        )}
      {online && <span className="fr-av__dot" aria-label={t('friends.online')} />}
    </span>
  )
}

/* A button that opens a small popover of full sentences. Outside click and
   Escape close it; the items are real buttons so the keyboard reaches them. */
export function RowMenu({ label, items, icon = 'fa-ellipsis-h', className = '' }) {
  const [open, setOpen] = useState(false)
  const ref = useRef(null)
  useEffect(() => {
    if (!open) return
    const onDoc = (e) => { if (!ref.current?.contains(e.target)) setOpen(false) }
    const onKey = (e) => { if (e.key === 'Escape') { e.stopPropagation(); setOpen(false) } }
    document.addEventListener('mousedown', onDoc)
    document.addEventListener('keydown', onKey)
    return () => { document.removeEventListener('mousedown', onDoc); document.removeEventListener('keydown', onKey) }
  }, [open])
  return (
    <span className={`fr-more ${className}`} ref={ref}>
      <button type="button" className="fr-more__btn" aria-haspopup="menu" aria-expanded={open}
              aria-label={label} onClick={() => setOpen(o => !o)}>
        <i className={`fas ${icon}`} aria-hidden="true" />
      </button>
      {open && (
        <div className="fr-menu" role="menu">
          {items.map((it, i) => (
            <button key={i} type="button" role="menuitem"
                    className={`fr-menu__item${it.danger ? ' is-danger' : ''}`}
                    onClick={() => { setOpen(false); it.onClick() }}>
              <i className={`fas ${it.icon}`} aria-hidden="true" />{it.label}
            </button>
          ))}
        </div>
      )}
    </span>
  )
}

const SWIPE = 72   // px, the width of .fr-swipe__act under a finger

/** A list row with one action under it. A finger drags the row left or right
    and the button shows; a mouse gets the same button on hover. Only a press
    on the button acts. */
export function SwipeRow({ icon, text, label, onAction, children }) {
  const ref  = useRef(null)
  const drag = useRef(null)
  const left = useRef(false)          // the side the button is on, kept while the row slides shut
  const [x, setX] = useState(0)
  if (x) left.current = x > 0
  useEffect(() => {
    if (!x) return
    const onDoc = (e) => { if (!ref.current.contains(e.target)) setX(0) }
    document.addEventListener('pointerdown', onDoc)
    return () => document.removeEventListener('pointerdown', onDoc)
  }, [x])
  const settle = () => {
    const to = drag.current?.to
    if (to !== undefined) setX(Math.abs(to) > SWIPE / 2 ? Math.sign(to) * SWIPE : 0)
    drag.current = null
  }
  return (
    <div ref={ref} className={`fr-swipe${x ? ' is-open' : ''}${left.current ? ' is-left' : ''}`}>
      <button type="button" className="fr-swipe__act" aria-label={label} title={label}
              onClick={() => { setX(0); onAction() }}>
        <i className={`fas ${icon}`} aria-hidden="true" /><span>{text}</span>
      </button>
      <div className="fr-swipe__row" style={x ? { transform: `translateX(${x}px)`, transition: drag.current ? 'none' : undefined } : undefined}
           onPointerDown={e => { if (e.pointerType !== 'mouse') drag.current = { from: e.clientX - x } }}
           onPointerMove={e => {
             const d = drag.current
             if (!d) return
             const to = e.clientX - d.from
             if (d.to === undefined && Math.abs(to - x) < 8) return
             d.to = Math.max(-SWIPE, Math.min(SWIPE, to))
             setX(d.to)
           }}
           onPointerUp={settle} onPointerCancel={settle}
           onClickCapture={e => { if (x) { e.stopPropagation(); setX(0) } }}>
        {children}
      </div>
    </div>
  )
}

/** The bar over the right pane: back on a phone, ✕ on a desktop. `children`
    sits next to the title. */
export function ChatHead({ avatar, title, sub, menu, onClose, children }) {
  const { t } = useI18n()
  return (
    <div className="fr-ph">
      <button type="button" className="btn btn-sm fr-back" onClick={onClose} aria-label={t('friends.pane.back')}>
        <i className="fas fa-arrow-left" aria-hidden="true" />
      </button>
      {avatar}
      <div className="fr-ph__who">
        <span className="fr-ph__title"><b>{title}</b>{children}</span>
        {sub && <span className="fr-sub">{sub}</span>}
      </div>
      {menu && <RowMenu label={t('friends.menu.moreFor', { name: title })} items={menu} />}
      {/* Desktop only: on a phone the pane is the screen and the arrow stands in. */}
      <button type="button" className="btn btn-sm fr-close" onClick={onClose}
              aria-label={t('friends.pane.close')} title={t('friends.pane.closeHint')}>
        <i className="fas fa-times" aria-hidden="true" />
      </button>
    </div>
  )
}

export function SendButton({ onClick, disabled }) {
  const { t } = useI18n()
  return (
    <button type="button" className="btn btn-primary" onClick={onClick} disabled={disabled} aria-label={t('friends.pane.send')}>
      <i className="fas fa-paper-plane" aria-hidden="true" /><span className="d-none d-sm-inline ms-1">{t('friends.pane.send')}</span>
    </button>
  )
}

/** The stickers slide open under the composer; the pictures load on first open. */
export function StickerPanel({ id, stickers, onSettled }) {
  const used = useRef(false)
  if (stickers.open) used.current = true
  const { open, setOpen } = stickers
  useEffect(() => {
    if (!open) return
    const onKey = (e) => { if (e.key === 'Escape') { e.stopPropagation(); setOpen(false) } }   // the chat stays
    document.addEventListener('keydown', onKey)
    return () => document.removeEventListener('keydown', onKey)
  }, [open, setOpen])
  return (
    <div className={`fr-plus-wrap fr-plus-wrap--stickers${stickers.open ? ' is-open' : ''}`}
         aria-hidden={!stickers.open}
         inert={stickers.open ? undefined : ''}
         onTransitionEnd={onSettled}>
      <div className="fr-plus-wrap__in">
        {used.current && <StickerPicker id={id} onPick={stickers.insert} />}
      </div>
    </div>
  )
}

// ── Time helpers (St. Louis) ─────────────────────────────────────────────────
const ctDay = (d) => d.toLocaleDateString('en-US', { timeZone: 'America/Chicago' })

/** Whole days between `iso` and now on the St. Louis calendar: 0 today, 1 yesterday. */
const daysAgo = (iso) => Math.round((Date.parse(ctDay(new Date())) - Date.parse(ctDay(parseTs(iso)))) / 86400000)

/** Day separators inside an open chat: today / yesterday / the full date. */
export function dayLabel(iso, t, fmt) {
  const n = daysAgo(iso)
  return n === 0 ? t('friends.today') : n === 1 ? t('friends.yesterday') : fmt.date(iso, 'long')
}

/** Time column of the list: the time, "Yesterday", a weekday this past week, then a date. */
export function listTime(iso, t, fmt) {
  if (!iso) return ''
  const n = daysAgo(iso)
  if (n === 0) return fmt.time(iso)
  if (n === 1) return t('friends.yesterday')
  return n > 1 && n < 7 ? fmt.weekday(iso) : fmt.monthDay(iso)
}
