/* Cat stickers: small pictures that sit inside a line of text, shared by
   friend chat, group chat and the Message Board.

   Four forms of the same sticker:
     stored   [cat:cry]        in the message text, the same for every reader
     drawn    /stickers/cat/cry.webp, wherever a message is read
     typed    one private-use character in the composer, which the font
              components/cat-stickers.woff draws as the same picture
     named    [Crying cat]     where only words will do: a copy, a screen reader

   A text field holds characters and nothing else. One character per sticker
   leaves the caret, IME, selection, deletion and undo to the browser.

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

/** The typed character of the first sticker; the rest follow in the order above.
 *  scripts/build_sticker_font.py reads both from this file: run it after a change. */
const FIRST_CHAR = 0xEE00

const KNOWN = new Set(STICKERS)

export const stickerSrc = (id) => `/stickers/cat/${id}.webp`
export const stickerName = (t, id) => t(`stickers.cat.${id}`)
/** The named form, e.g. "[Crying cat]". */
export const stickerLabel = (t, id) => `[${stickerName(t, id)}]`
/** The typed form. */
export const stickerChar = (id) => String.fromCharCode(FIRST_CHAR + STICKERS.indexOf(id))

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

const CHARS = new RegExp(`[${stickerChar(STICKERS[0])}-${stickerChar(STICKERS[STICKERS.length - 1])}]`, 'g')
const idOf = (char) => STICKERS[char.charCodeAt(0) - FIRST_CHAR]

/* Both languages: what was copied in one may be pasted in the other. */
const NAMED = new Map(['en', 'zh'].flatMap(lang =>
  STICKERS.map(id => [stickerLabel(key => translate(lang, key), id), id])))
const NAMED_RE = new RegExp(
  [...NAMED.keys()].map(s => s.replace(/[[\]\\^$.*+?(){}|]/g, '\\$&')).join('|'), 'g')

/** Composer text → stored text. */
export const encodeStickers = (text) => text
  .replace(CHARS, c => `[cat:${idOf(c)}]`)
  .replace(NAMED_RE, s => `[cat:${NAMED.get(s)}]`)

/** Composer text → words, for the clipboard and screen readers. */
export const nameStickers = (t, text) => text.replace(CHARS, c => stickerLabel(t, idOf(c)))

/** Pasted text → composer text: names and codes become typed stickers. */
export const typeStickers = (text) => encodeStickers(text)
  .replace(CODE, (code, id) => (KNOWN.has(id) ? stickerChar(id) : code))

/** `maxLength` for the composer, so that the stored text fits in `max`. Never
 *  negative: the browser reads that as no limit. */
export const composerMax = (text, max) => Math.max(0, max + text.length - encodeStickers(text).length)
