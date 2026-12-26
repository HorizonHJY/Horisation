import test from 'node:test'
import assert from 'node:assert/strict'
import { existsSync } from 'node:fs'
import { parseJoinUrl, splitLinks } from '../chatText.js'
import { translate } from '../../i18n/dict.js'
import {
  STICKERS, composerMax, encodeStickers, nameStickers, splitStickers, stickerChar, stickerLabel, stickerName, stickerSrc, typeStickers,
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

test('in the composer a sticker is one character, and becomes the stored code', () => {
  assert.equal(new Set(STICKERS.map(stickerChar)).size, STICKERS.length)
  for (const id of STICKERS) {
    assert.equal(stickerChar(id).length, 1)
    assert.match(stickerChar(id), /^\p{Co}$/u)   // private use: no keyboard types it
    assert.equal(encodeStickers(`a ${stickerChar(id)}${stickerChar(id)}b`), `a [cat:${id}][cat:${id}]b`)
  }
  for (const s of ['', '[something else]', '\u4f60\u597d \u{1F44D} [cat:cry]', '\uE000\uEDFF\uEE11\uF8FF']) assert.equal(encodeStickers(s), s)
})

test('a copy carries names, and pasting names or codes gives the stickers back', () => {
  const all = STICKERS.map(stickerChar).join('') + ' ok'
  for (const t of [en, zh]) {
    const words = nameStickers(t, all)
    assert.equal(words, STICKERS.map(id => stickerLabel(t, id)).join('') + ' ok')
    assert.equal(typeStickers(words), all)
    assert.equal(encodeStickers(words), encodeStickers(all))   // typed out by hand it still sends
  }
  assert.equal(typeStickers(encodeStickers(all)), all)
  assert.equal(typeStickers(all), all)
  for (const s of ['plain\ntext', '[cat:nope]', '[\u732b\u732b]']) {
    assert.equal(typeStickers(s), s)
    assert.equal(nameStickers(zh, s), s)
  }
})

test('maxLength lets the composer hold exactly the stored limit', () => {
  const cat = stickerChar('eat')
  const full = cat + 'x'.repeat(composerMax(cat, 50) - 1)
  assert.equal(encodeStickers(full).length, 50)
  assert.equal(composerMax('hello', 500), 500)
  assert.equal(composerMax(cat.repeat(100), 50), 0)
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
