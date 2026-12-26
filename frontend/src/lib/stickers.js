/* Cat stickers: small pictures that sit inside a line of text, shared by
   friend chat, group chat and the Message Board.

   Three forms of the same sticker:
     stored   [cat:cry]        in the message text, the same for every reader
     typed    [Crying cat]     what the composer shows, in the writer's language
     drawn    /stickers/cat/cry.webp

   The stored form is plain text in the content column every message already
   has, so there is no schema change, and an unknown code stays as it was
   written. Backend/Service/stickers.py holds the same ids and names for push
   notifications; tests/test_stickers.py keeps the two in step. */
import { translate } from '../i18n/dict.js'

/** Picker order. Ids are stored in messages: add freely, never rename or drop. */
export const STICKERS = [
  'smile', 'laugh', 'cry', 'sad', 'stars', 'smirk',
  'dunno', 'shock', 'angry', 'ears', 'meh', 'awkward',
  'sleep', 'yawn', 'eat', 'peek', 'cool',
]
const KNOWN = new Set(STICKERS)

export const stickerSrc = (id) => `/stickers/cat/${id}.webp`
export const stickerName = (t, id) => t(`stickers.cat.${id}`)
/** The composer's form, e.g. "[Crying cat]". */
export const stickerLabel = (t, id) => `[${stickerName(t, id)}]`

const CODE = /\[cat:([a-z]+)\]/g

/** Split stored text into strings and { sticker: id } parts, in order. */
export function splitStickers(text) {
  const out = []
  let last = 0
  for (const m of String(text ?? '').matchAll(CODE)) {
    if (!KNOWN.has(m[1])) continue
    if (m.index > last) out.push(text.slice(last, m.index))
    out.push({ sticker: m[1] })
    last = m.index + m[0].length
  }
  const rest = String(text ?? '').slice(last)
  if (rest) out.push(rest)
  return out
}

/* Both languages, so a draft survives a language switch half way through. */
const TYPED = new Map(['en', 'zh'].flatMap(lang =>
  STICKERS.map(id => [stickerLabel(key => translate(lang, key), id), id])))
const TYPED_RE = new RegExp(
  [...TYPED.keys()].map(s => s.replace(/[[\]\\^$.*+?(){}|]/g, '\\$&')).join('|'), 'g')

/** Composer text → stored text. */
export const encodeStickers = (text) => text.replace(TYPED_RE, s => `[cat:${TYPED.get(s)}]`)

/** `maxLength` for the composer, so that the stored text fits in `max`. */
export const composerMax = (text, max) => max + text.length - encodeStickers(text).length

/** The typed label that `at` is strictly inside of, as [from, to]. */
function labelAround(text, at) {
  for (const m of text.matchAll(TYPED_RE)) {
    const to = m.index + m[0].length
    if (m.index < at && at < to) return [m.index, to]
  }
  return null
}

/** Put a sticker at the caret, or over a selection. A position inside another
 *  sticker's name moves to its edge. Null when the stored text would pass `max`. */
export function insertSticker(text, start, end, label, max) {
  const to = labelAround(text, end)?.[1] ?? end
  const from = start === end ? to : labelAround(text, start)?.[0] ?? start
  const value = text.slice(0, from) + label + text.slice(to)
  if (encodeStickers(value).length > max) return null
  return { value, caret: from + label.length }
}

/** A deletion that took part of a sticker's name takes the whole sticker.
 *  `prev` → `next` is the field's change and `caret` where it left the caret.
 *  Works on the result, not on the key: Android keyboards do not report
 *  Backspace in keydown. Null when the change needs no help. */
export function wholeStickerDeletion(prev, next, caret) {
  const gone = prev.length - next.length
  if (gone <= 0 || prev.slice(0, caret) + prev.slice(caret + gone) !== next) return null
  const from = labelAround(prev, caret)?.[0] ?? caret
  const to = labelAround(prev, caret + gone)?.[1] ?? caret + gone
  if (from === caret && to === caret + gone) return null
  return { value: prev.slice(0, from) + prev.slice(to), caret: from }
}
