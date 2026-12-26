import React, { useEffect, useLayoutEffect, useRef, useState } from 'react'
import { useI18n } from '../i18n'
import {
  STICKERS, composerMax, encodeStickers, insertSticker, splitStickers,
  stickerLabel, stickerName, stickerSrc, wholeStickerDeletion,
} from '../lib/stickers'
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

/** `reveal`: scroll the page to it on open, where the page itself scrolls. */
export function StickerPicker({ id, onPick, reveal = false }) {
  const { t } = useI18n()
  const box = useRef(null)
  useEffect(() => { if (reveal) box.current.scrollIntoView({ block: 'nearest' }) }, [reveal])
  return (
    <div ref={box} id={id} className="stk-picker" role="group" aria-label={t('stickers.title')}>
      {STICKERS.map(s => (
        <button key={s} type="button" className="stk-picker__item"
                /* Keep the caret where it is: a tap must not blur the input. */
                onMouseDown={e => e.preventDefault()}
                onClick={() => onPick(s)}
                aria-label={stickerName(t, s)} title={stickerName(t, s)}>
          <img src={stickerSrc(s)} alt="" width="36" height="36" draggable="false" />
        </button>
      ))}
    </div>
  )
}

const isTouch = () => window.matchMedia?.('(pointer: coarse)').matches

/** Sticker behaviour for one composer. Spread `fieldProps` on the field; send
 *  `stored`, unless `over` says it is longer than `max`. `onFull` runs when a
 *  sticker does not fit. */
export function useStickerInput({ inputRef, value, setValue, max, onFull }) {
  const { t } = useI18n()
  const [open, setOpen] = useState(false)
  // Where the caret was when the field lost focus, and in which text. On a
  // phone the field is always blurred while the picker is open.
  const left = useRef({ value: '', at: [0, 0] })
  const moveTo = useRef(null)

  // Only a focused field: Safari focuses the field when its selection is set,
  // which would bring the keyboard up over the picker.
  const placeCaret = (at) => {
    if (document.activeElement === inputRef.current) inputRef.current.setSelectionRange(at, at)
  }
  useLayoutEffect(() => {
    if (moveTo.current !== null) placeCaret(moveTo.current)
    moveTo.current = null
  }, [value])   // eslint-disable-line react-hooks/exhaustive-deps

  const apply = (next) => {
    left.current = { value: next.value, at: [next.caret, next.caret] }
    // The same text again renders nothing, so the effect would not run.
    if (next.value === value) { placeCaret(next.caret); return }
    moveTo.current = next.caret
    setValue(next.value)
  }
  const toggle = () => {
    // On touch the picker takes the keyboard's place.
    if (!open && isTouch()) inputRef.current?.blur()
    setOpen(!open)
  }
  const insert = (id) => {
    const el = inputRef.current
    const [start, end] = document.activeElement === el ? [el.selectionStart, el.selectionEnd]
      : left.current.value === value ? left.current.at
      : [value.length, value.length]
    const next = insertSticker(value, start, end, stickerLabel(t, id), max)
    if (!next) { onFull?.(); return }
    if (!isTouch()) el?.focus()
    apply(next)
  }
  const onChange = (e) => {
    const el = e.currentTarget
    const whole = wholeStickerDeletion(value, el.value, el.selectionStart)
    if (whole) apply(whole)
    else setValue(el.value)
  }
  const onBlur = (e) => {
    const el = e.currentTarget
    left.current = { value: el.value, at: [el.selectionStart, el.selectionEnd] }
  }
  // On touch, focus means the keyboard is coming back.
  const onFocus = () => { if (isTouch()) setOpen(false) }

  const stored = encodeStickers(value)
  return {
    open, setOpen, toggle, insert, stored, over: stored.trim().length > max,
    fieldProps: { value, onChange, onBlur, onFocus, maxLength: composerMax(value, max) },
  }
}
