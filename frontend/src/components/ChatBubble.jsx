import React, { useEffect, useLayoutEffect, useRef, useState } from 'react'
import { createPortal } from 'react-dom'
import { useI18n } from '../i18n'
import REACTIONS from '../lib/reactions.json'
import MORE_REACTIONS from '../lib/moreReactions.json'
import { nameStickers, typeStickers } from '../lib/stickers'
import { copyPicture } from '../lib/clipboardPicture'
import { isImeEnter } from '../lib/enterSubmit'

/* A message in a chat with a friend or a group: the bubble, the message it
   answers, its reactions, and the menu that a long press opens. */

const HOLD_MS = 450        // before Android's own long press (500), so only one of them acts
const HOLD_SLACK = 10      // px a resting finger may drift; more is a scroll

/* A reaction from the + is stored as the character itself, and a screen reader knows its name. */
const faceOf = (emoji) => REACTIONS[emoji] || emoji
const nameOfFace = (t, emoji) => REACTIONS[emoji] ? t(`friends.msg.react.${emoji}`) : emoji

/**
 * `message` needs id, reply_to and reactions; `isMe` puts it on the right.
 * `quote` is { name, text } for the message it answers, text null when that one
 * can no longer be shown. `actions` are the menu's rows ({ icon, label, danger,
 * onClick }); without them (a message still being sent) there is no menu.
 * `nameOf` turns a username into the name shown for who reacted.
 */
export function ChatBubble({ message, isMe, me, nameOf, quote, onQuote, actions, onReact, className = '', children, ...rest }) {
  const { t } = useI18n()
  const ref = useRef(null)
  const press = useRef({})
  const [menu, setMenu] = useState(null)      // null | { byKey }: opened without a finger, so it takes the focus
  const mine = message.reactions?.find(r => r.username === me)?.emoji
  const react = (emoji) => onReact(emoji === mine ? null : emoji)

  const letGo = () => clearTimeout(press.current.timer)
  useEffect(() => letGo, [])
  const hold = !actions ? {} : {
    onTouchStart: (e) => {
      letGo()
      press.current = {}
      if (e.touches.length > 1 || e.target.closest('input, textarea')) return
      const { clientX: x, clientY: y } = e.touches[0]
      press.current = { x, y, timer: setTimeout(() => { press.current.held = true; setMenu({}) }, HOLD_MS) }
    },
    onTouchMove: (e) => {
      const { clientX, clientY } = e.touches[0]
      if (Math.hypot(clientX - press.current.x, clientY - press.current.y) > HOLD_SLACK) letGo()
    },
    // The finger that opened the menu must not also click what was under it.
    onTouchEnd: (e) => { letGo(); if (press.current.held) e.preventDefault(); press.current = {} },
    onTouchCancel: () => { letGo(); press.current = {} },
    onContextMenu: (e) => {
      const touch = e.nativeEvent.pointerType === 'touch' || press.current.x != null
      // With a mouse, a link, a picture or marked text keeps the browser's own menu.
      if (!touch && (e.target.closest('a, img, input, textarea') || !window.getSelection().isCollapsed)) return
      e.preventDefault()
      if (!touch) setMenu({ byKey: true })
    },
  }

  const counts = [...new Set([...Object.keys(REACTIONS), ...(message.reactions || []).map(r => r.emoji)])]
    .map(emoji => ({ emoji, by: (message.reactions || []).filter(r => r.emoji === emoji).map(r => nameOf(r.username)) }))
    .filter(r => r.by.length > 0)

  return (
    <div ref={ref} id={`fr-msg-${message.id}`} {...rest} {...hold}
         className={`fr-msg${isMe ? ' is-me' : ''}${menu ? ' is-held' : ''} ${className}`}>
      {quote && (
        <button type="button" className="fr-quote" onClick={onQuote} disabled={quote.text == null}>
          {quote.text == null ? t('friends.msg.quoteGone') : <><b>{quote.name}</b><span>{quote.text}</span></>}
        </button>
      )}
      {children}
      {counts.length > 0 && (
        <span className="fr-reacts">
          {counts.map(({ emoji, by }) => {
            const who = t('friends.msg.reactedBy', { emoji: nameOfFace(t, emoji), names: by.join(t('common.listSep')) })
            return (
              <button key={emoji} type="button" className="fr-react" onClick={() => react(emoji)}
                      aria-pressed={mine === emoji} aria-label={who} title={who}>
                {faceOf(emoji)}{by.length > 1 && <span>{by.length}</span>}
              </button>
            )
          })}
        </span>
      )}
      {actions && (
        <button type="button" className="fr-msg__more" aria-haspopup="menu" aria-expanded={!!menu}
                aria-label={t('friends.msg.actions')} onClick={() => setMenu({ byKey: true })}>
          <i className="fas fa-ellipsis-h" aria-hidden="true" />
        </button>
      )}
      {menu && (
        <MessageMenu bubble={ref} isMe={isMe} takeFocus={!!menu.byKey} mine={mine} onReact={react}
                     actions={actions || []} onClose={() => setMenu(null)} />
      )}
    </div>
  )
}

/** The reactions over the message's actions, next to the bubble and inside the message column. */
function MessageMenu({ bubble, isMe, takeFocus, mine, onReact, actions, onClose }) {
  const { t } = useI18n()
  const ref = useRef(null)
  const [at, setAt] = useState({ opacity: 0 })   // not visibility: a hidden button can't take the focus
  const [more, setMore] = useState(false)

  useLayoutEffect(() => {
    // The column ends above the composer and the keyboard, so a menu inside it is always reachable.
    const box = bubble.current.getBoundingClientRect()
    const column = bubble.current.closest('.fr-msgs').getBoundingClientRect()
    const maxHeight = column.height - 16
    const w = ref.current.offsetWidth
    const h = Math.min(ref.current.offsetHeight, maxHeight)
    const above = box.top - h - 8
    const below = box.bottom + 8
    // Once open it stays where it is, so that the + does not move away from under the finger.
    const want = at.top ?? (above >= column.top + 8 ? above : below)
    const top = Math.max(column.top + 8, Math.min(want, column.bottom - h - 8))
    const left = isMe ? box.right - w : box.left
    setAt({ top, maxHeight, left: Math.max(8, Math.min(left, window.innerWidth - w - 8)) })
  }, [bubble, isMe, more])

  const opener = useRef(document.activeElement)
  const leave = () => { onClose(); if (takeFocus) opener.current?.focus({ preventScroll: true }) }
  const leaving = useRef(leave)
  leaving.current = leave
  useEffect(() => {
    if (takeFocus) ref.current.querySelector('button').focus({ preventScroll: true })
    // Capture, so that Escape closes this menu and not the chat under it. Tab and the arrows stay in the menu.
    const onKey = (e) => {
      if (e.key === 'Escape') { e.stopPropagation(); leaving.current(); return }
      if (!/^(Tab|Arrow)/.test(e.key)) return
      e.preventDefault()
      const items = [...ref.current.querySelectorAll('button')]
      const row = /Up|Down/.test(e.key) && ref.current.querySelector('.fr-act__more') ? 8 : 1
      const step = e.shiftKey || /Up|Left/.test(e.key) ? items.length - row : row
      items[(items.indexOf(document.activeElement) + step) % items.length].focus()
    }
    const onResize = () => leaving.current()
    document.addEventListener('keydown', onKey, true)
    window.addEventListener('resize', onResize)
    return () => { document.removeEventListener('keydown', onKey, true); window.removeEventListener('resize', onResize) }
  }, [takeFocus])

  const pick = (act) => () => { leave(); act() }
  const face = (emoji) => (
    <button key={emoji} type="button" role="menuitemcheckbox" aria-checked={mine === emoji}
            aria-label={nameOfFace(t, emoji)} onClick={pick(() => onReact(emoji))}>{faceOf(emoji)}</button>
  )
  // Portal events bubble to the bubble in React; without this the menu would hold and click its own message.
  const own = Object.fromEntries(['onTouchStart', 'onTouchMove', 'onTouchEnd', 'onClick'].map(k => [k, e => e.stopPropagation()]))
  return createPortal(
    <div className="fr-act" {...own} onContextMenu={e => { e.preventDefault(); e.stopPropagation() }}
         onMouseDown={e => { e.preventDefault(); if (e.target === e.currentTarget) leave() }}>
      <div ref={ref} className="fr-act__menu" role="menu" aria-label={t('friends.msg.actions')} style={at}>
        <div className="fr-act__reacts">
          {Object.keys(REACTIONS).map(face)}
          <button type="button" role="menuitem" aria-expanded={more} aria-label={t('friends.msg.moreReactions')}
                  onClick={() => setMore(!more)}>
            <i className="fas fa-plus" aria-hidden="true" />
          </button>
        </div>
        {more ? <div className="fr-act__more">{MORE_REACTIONS.map(face)}</div> : actions.map(a => (
          <button key={a.label} type="button" role="menuitem"
                  className={`fr-menu__item${a.danger ? ' is-danger' : ''}`} onClick={pick(a.onClick)}>
            <i className={`fas ${a.icon}`} aria-hidden="true" />{a.label}
          </button>
        ))}
      </div>
    </div>, document.body)
}

/** The rows every message has. `text` is null for one with no words to copy, `image` is a picture's address; `onRecall` only for your own. */
export function messageActions(t, { text, image, onReply, onRecall, notify }) {
  const copy = () => Promise.resolve()
    .then(() => image ? copyPicture(image) : navigator.clipboard.writeText(nameStickers(t, typeStickers(text))))
    .then(() => notify(t('friends.msg.copied')), () => notify(t('friends.msg.copyFailed'), 'danger'))
  return [
    { icon: 'fa-reply', label: t('friends.msg.reply'), onClick: onReply },
    (image || text != null) && { icon: 'fa-copy', label: t(image ? 'friends.msg.copyImage' : 'friends.msg.copy'), onClick: copy },
    onRecall && { icon: 'fa-rotate-left', label: t('friends.msg.recall'), danger: true, onClick: onRecall },
  ].filter(Boolean)
}

/** What stays where a recalled message was. */
export function RecalledLine({ children }) {
  return <p className="fr-recalled">{children}</p>
}

/** Over the composer: what goes with the next message. Escape or ✕ takes it off. */
function DraftBar({ label, cancelLabel, onCancel, className = '', children }) {
  const cancel = useRef(onCancel)
  cancel.current = onCancel
  useEffect(() => {
    const onKey = (e) => { if (e.key === 'Escape' && !isImeEnter(e)) { e.stopPropagation(); cancel.current() } }   // the chat stays
    document.addEventListener('keydown', onKey)
    return () => document.removeEventListener('keydown', onKey)
  }, [])
  return (
    <div className={`fr-draft ${className}`} role="group" aria-label={label}>
      {children}
      <button type="button" className="fr-draft__close" onMouseDown={e => e.preventDefault()} onClick={onCancel}
              aria-label={cancelLabel}>
        <i className="fas fa-times" aria-hidden="true" />
      </button>
    </div>
  )
}

/** While a reply is being written. */
export function ReplyBar({ name, text, onCancel }) {
  const { t } = useI18n()
  const label = t('friends.msg.replyTo', { name })
  return (
    <DraftBar label={label} cancelLabel={t('friends.msg.cancelReply')} onCancel={onCancel}>
      <div className="fr-draft__reply"><b>{label}</b><span>{text}</span></div>
    </DraftBar>
  )
}

/** A pasted picture (a File), to look at before it is sent. */
export function PictureBar({ file, onCancel }) {
  const { t } = useI18n()
  const [src, setSrc] = useState(null)
  useEffect(() => {
    const url = URL.createObjectURL(file)
    setSrc(url)
    return () => URL.revokeObjectURL(url)
  }, [file])
  return (
    <DraftBar className="fr-draft--picture" label={t('friends.msg.picture')} cancelLabel={t('friends.msg.removePicture')} onCancel={onCancel}>
      {src && <img src={src} alt="" />}
    </DraftBar>
  )
}

/** [id of the message being pointed out, jump(id)]; jump says whether the message is on the page. */
export function useJumpToMessage() {
  const [flashId, setFlashId] = useState(null)
  const timer = useRef(null)
  useEffect(() => () => clearTimeout(timer.current), [])
  const jump = (id) => {
    const el = document.getElementById(`fr-msg-${id}`)
    if (!el) return false
    el.scrollIntoView({ block: 'center', behavior: 'smooth' })
    setFlashId(id)
    clearTimeout(timer.current)
    timer.current = setTimeout(() => setFlashId(null), 1800)
    return true
  }
  return [flashId, jump]
}
