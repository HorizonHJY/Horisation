import React, { useEffect, useId, useLayoutEffect, useRef, useState } from 'react'
import { useI18n } from '../i18n'
import {
  STICKERS, composerMax, encodeStickers, nameStickers, splitStickers,
  stickerChar, stickerLabel, stickerName, stickerSrc, typeStickers,
} from '../lib/stickers'
import REACTIONS from '../lib/reactions.json'
import { revealCaret } from '../lib/revealCaret'
import './Stickers.css'

/* The one renderer, picker and composer hook for cat stickers. Friend chat,
   group chat and the Message Board all use these; see lib/stickers.js for how
   a sticker is stored. */

/** Message text with its sticker codes drawn. Sized in em, so it follows the
 *  text around it (bubble, quote, chat list). */
export function StickerText({ text }) {
  const { t } = useI18n()
  return splitStickers(text).map((part, i) => (
    typeof part === 'string' ? part : (
      <img key={i} className="stk" src={stickerSrc(part.sticker)} draggable="false"
           alt={stickerLabel(t, part.sticker)} title={stickerName(t, part.sticker)} />
    )
  ))
}

/** The button that opens the picker. `className` carries the page's own look. */
export function StickerToggle({ open, onToggle, className = '', controls }) {
  const { t } = useI18n()
  const label = t(open ? 'stickers.close' : 'stickers.open')
  return (
    <button type="button" className={`stk-toggle ${className}`} onClick={onToggle}
            onMouseDown={e => e.preventDefault()   /* the field keeps its caret */}
            aria-expanded={open} aria-controls={open ? controls : undefined}
            aria-label={label} title={label}>
      <i className="far fa-face-smile" aria-hidden="true" />
    </button>
  )
}

/** The reactions as ordinary emoji, then the cats. `onPick` gets the text to insert.
 *  `reveal`: scroll the page to it on open, where the page itself scrolls. */
export function StickerPicker({ id, onPick, reveal = false }) {
  const { t } = useI18n()
  const box = useRef(null)
  useEffect(() => { if (reveal) box.current.scrollIntoView({ block: 'nearest' }) }, [reveal])
  const item = (key, name, text, face) => (
    <button key={key} type="button" className="stk-picker__item"
            /* Keep the caret where it is: a tap must not blur the input. */
            onMouseDown={e => e.preventDefault()}
            onClick={() => onPick(text)}
            aria-label={name} title={name}>{face}</button>
  )
  return (
    <div ref={box} id={id} className="stk-picker" role="group" aria-label={t('stickers.title')}>
      <div className="stk-picker__emoji">
        {Object.entries(REACTIONS).map(([e, face]) => item(e, t(`friends.msg.react.${e}`), face, face))}
      </div>
      {STICKERS.map(s => item(s, stickerName(t, s), stickerChar(s),
        <img src={stickerSrc(s)} alt="" width="36" height="36" draggable="false" />))}
    </div>
  )
}

const isTouch = () => window.matchMedia?.('(pointer: coarse)').matches

/* An edit made the way typing makes it: at the selection, within maxLength,
   with an input event, and undoable. Setting the value instead would empty the
   field's undo history. False when the browser did not do it. Unlike typing,
   it leaves the field where it was scrolled. */
const edit = (el, command, text) => {
  const done = Boolean(document.execCommand?.(command, false, text))
  if (done) revealCaret(el, el.selectionEnd)
  return done
}

/** Sticker behaviour for one composer. Spread `fieldProps` on the field, whose
 *  class must include `stk-field`, and render `note` beside it. Send `stored`,
 *  unless `over` says it is longer than `max`. `onFull` runs when a sticker
 *  does not fit. */
export function useStickerInput({ inputRef, value, setValue, max, onFull }) {
  const { t } = useI18n()
  const noteId = useId()
  const [open, setOpen] = useState(false)
  // Where the caret was when the field lost focus, and in which text. On a
  // phone the field is always blurred while the picker is open.
  const left = useRef({ value: '', at: [0, 0] })
  const composing = useRef(false)
  const moveTo = useRef(null)

  // Only a focused field: Safari focuses the field when its selection is set,
  // which would bring the keyboard up over the picker.
  useLayoutEffect(() => {
    const el = inputRef.current
    const at = moveTo.current
    moveTo.current = null
    if (!el || at === null) return
    if (document.activeElement === el) el.setSelectionRange(at, at)
    revealCaret(el, at)
  }, [value])   // eslint-disable-line react-hooks/exhaustive-deps

  /** The selection: the field's own, or while it is blurred the last one. */
  const selection = (el) => {
    const end = el.value.length
    return document.activeElement === el ? [el.selectionStart, el.selectionEnd]
      : left.current.value === el.value ? left.current.at
      : [end, end]
  }

  const toggle = () => {
    const el = inputRef.current
    if (!open && el) {
      // On touch the picker takes the keyboard's place.
      if (isTouch()) { el.blur(); revealCaret(el, selection(el)[1]) }
      // So the first sticker picked does not wait for the font. One picked
      // sooner grows when the font comes.
      const font = '16px "Arch Bay Stickers"', char = stickerChar(STICKERS[0])
      if (document.fonts?.check(font, char) === false) {
        document.fonts.load(font, char).then(() => { if (inputRef.current === el) revealCaret(el, selection(el)[1]) }, () => {})
      }
    }
    setOpen(!open)
  }

  const replace = (el, [start, end], text) => {
    const caret = start + text.length
    left.current = { value: el.value.slice(0, start) + text + el.value.slice(end), at: [caret, caret] }
    // The same text again renders nothing, and would leave this for a later edit.
    if (left.current.value === value) revealCaret(el, caret)
    else moveTo.current = caret
    setValue(left.current.value)
  }
  const insert = (picked) => {
    const el = inputRef.current
    if (!el) return
    // Half-typed pinyin is settled first, or the sticker would replace it.
    if (composing.current && document.activeElement === el) {
      el.blur()
      el.focus()
      el.setSelectionRange(...left.current.at)
    }
    const text = el.value
    const at = selection(el)
    if (encodeStickers(text.slice(0, at[0]) + picked + text.slice(at[1])).length > max) { onFull?.(); return }
    if (isTouch()) { replace(el, at, picked); return }
    el.focus()
    el.setSelectionRange(...at)
    if (!edit(el, 'insertText', picked)) replace(el, at, picked)
  }

  // Outside this site nothing draws the character, so a copy carries names,
  // and a paste turns names back into stickers.
  const onCopy = (e) => {
    const el = e.currentTarget
    const picked = el.value.slice(el.selectionStart, el.selectionEnd)
    const named = nameStickers(t, picked)
    if (named === picked) return
    e.preventDefault()
    e.clipboardData.setData('text/plain', named)
    if (e.type === 'cut' && !edit(el, 'delete')) replace(el, [el.selectionStart, el.selectionEnd], '')
  }
  const onPaste = (e) => {
    const plain = e.clipboardData.getData('text/plain')
    const typed = typeStickers(plain)
    // Left to the browser, the names stay words here but still send as stickers.
    if (typed !== plain && edit(e.currentTarget, 'insertText', typed)) e.preventDefault()
  }

  const onBlur = (e) => {
    const el = e.currentTarget
    left.current = { value: el.value, at: [el.selectionStart, el.selectionEnd] }
  }
  // On touch, focus means the keyboard is coming back.
  const onFocus = () => { if (isTouch()) setOpen(false) }

  const stored = encodeStickers(value)
  const named = nameStickers(t, value)
  return {
    open, setOpen, toggle, insert, stored, over: stored.trim().length > max,
    // A screen reader cannot say the character, so the draft is also in words.
    note: named !== value && <span id={noteId} className="visually-hidden">{named}</span>,
    fieldProps: {
      value, onChange: e => setValue(e.target.value), onBlur, onFocus, onCopy, onCut: onCopy, onPaste,
      onCompositionStart: () => { composing.current = true },
      onCompositionEnd: () => { composing.current = false },
      maxLength: composerMax(value, max),
      'aria-describedby': named !== value ? noteId : undefined,
    },
  }
}
