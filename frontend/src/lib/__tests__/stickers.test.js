import test from 'node:test'
import assert from 'node:assert/strict'
import { existsSync } from 'node:fs'
import { parseJoinUrl, splitLinks } from '../chatText.js'
import { translate } from '../../i18n/dict.js'
import {
  STICKERS, composerMax, encodeStickers, insertSticker, splitStickers, stickerLabel, stickerName, stickerSrc, wholeStickerDeletion,
} from '../stickers.js'

const en = key => translate('en', key)
const zh = key => translate('zh', key)

test('every sticker has a picture and a distinct name in both languages', () => {
  for (const id of STICKERS) {
    assert.ok(existsSync(new URL(`../../../public${stickerSrc(id)}`, import.meta.url)), id)
    assert.match(id, /^[a-z]+$/)
  }
  for (const t of [en, zh]) {
    const names = STICKERS.map(id => stickerName(t, id))
    assert.ok(names.every(n => n && !n.includes('stickers.')))
    assert.equal(new Set(names).size, STICKERS.length)
  }
})

test('stored text splits into words and stickers, in order', () => {
  assert.deepEqual(splitStickers('hi [cat:cry][cat:eat] ok'), ['hi ', { sticker: 'cry' }, { sticker: 'eat' }, ' ok'])
  assert.deepEqual(splitStickers('[cat:cool]'), [{ sticker: 'cool' }])
})

test('old messages and unknown codes stay exactly as written', () => {
  for (const s of ['plain', '[img]https://x.test/a.png', '[cat:nope]', '[cat:CRY]', '[cat: cry]', '[sys:offer]{}', 'a [b] c'])
    assert.deepEqual(splitStickers(s), [s])
  assert.deepEqual(splitStickers('a [cat:nope] [cat:cry]'), ['a [cat:nope] ', { sticker: 'cry' }])
  assert.deepEqual(splitStickers(''), [])
  assert.deepEqual(splitStickers(null), [])
})

test('composer names of either language become the same stored code', () => {
  for (const id of STICKERS) for (const t of [en, zh])
    assert.equal(encodeStickers(`a ${stickerLabel(t, id)}b`), `a [cat:${id}]b`)
  assert.equal(encodeStickers('[something else]'), '[something else]')
})

test('insert goes at the caret, replaces a selection, and respects the stored limit', () => {
  const label = stickerLabel(zh, 'cry')
  assert.deepEqual(insertSticker('abcd', 2, 2, label, 100), { value: `ab${label}cd`, caret: 2 + label.length })
  assert.deepEqual(insertSticker('abcd', 1, 3, label, 100), { value: `a${label}d`, caret: 1 + label.length })
  const code = '[cat:cry]'.length
  assert.ok(insertSticker('x'.repeat(20 - code), 0, 0, label, 20))
  assert.equal(insertSticker('x'.repeat(21 - code), 0, 0, label, 20), null)
})

test('maxLength lets the composer hold exactly the stored limit', () => {
  for (const t of [en, zh]) {
    const label = stickerLabel(t, 'eat')
    const full = label + 'x'.repeat(composerMax(label, 50) - label.length)
    assert.equal(encodeStickers(full).length, 50)
  }
  assert.equal(composerMax('hello', 500), 500)
})

test('a caret inside a name moves to its edge, so names never nest', () => {
  const label = stickerLabel(en, 'cry')
  const both = `a${label}${label}b`
  assert.equal(insertSticker(`a${label}b`, 4, 4, label, 100).value, both)
  assert.equal(insertSticker(`a${label}b`, 4, 6, label, 100).value, `a${label}b`)
})

test('deleting any part of a sticker name deletes the sticker, whatever the key', () => {
  const label = stickerLabel(en, 'sleep')
  const text = `a${label}b`
  const cut = (from, to) => wholeStickerDeletion(text, text.slice(0, from) + text.slice(to), from)
  const end = 1 + label.length
  assert.deepEqual(cut(end - 1, end), { value: 'ab', caret: 1 })   // Backspace
  assert.deepEqual(cut(1, 2), { value: 'ab', caret: 1 })           // Delete
  assert.deepEqual(cut(5, end), { value: 'ab', caret: 1 })         // by word
  assert.deepEqual(cut(5, end + 1), { value: 'a', caret: 1 })      // selection
  assert.equal(cut(end, end + 1), null)
  assert.equal(cut(1, end), null)
  assert.equal(wholeStickerDeletion('ab', 'abc', 3), null)
  assert.equal(wholeStickerDeletion(text, 'typed over', 10), null)
})

test('a sticker right after a link stays a sticker', () => {
  assert.deepEqual(splitLinks('see https://a.com/x[cat:cry] ok'), ['see ', 'https://a.com/x', '[cat:cry]', ' ok'])
  assert.deepEqual(splitLinks('plain'), ['plain'])
})

test('an invite is found next to stickers, other links and broken links', () => {
  const url = 'https://horizonyhj.com/travel?join=ABC123'
  const want = { type: 'travel', code: 'ABC123', url }
  for (const text of [url, `${url}[cat:cry]`, `go ${url} now`, `https://[cat:cry] ${url}`,
    `http:[cat:cry] ${url}`, `https://a.com ${url}`]) assert.deepEqual(parseJoinUrl(text), want, text)
  assert.equal(parseJoinUrl('HTTPS://x.com/bill-split?join=a1').code, 'A1')
  for (const text of ['', 'https://', 'https://[cat:cry]', 'https://x.com/tra[cat:cry]vel?join=AB']) assert.equal(parseJoinUrl(text), null, text)
})
