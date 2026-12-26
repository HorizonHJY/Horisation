// Cat stickers in friend chat, group chat and the Message Board.
// 390 + 1440 × light + dark, mocked API, fake socket (tests/smoke-lib.mjs).
//
// In every place: the picker opens by button, lists every sticker with a
// loaded picture and puts the picture itself at the caret, what is sent holds
// [cat:…] codes, and the conversation draws them. With a mouse and keyboard
// the field is also put through what a text field must do: pinyin input,
// typing around a sticker, selection, deletion, undo, copy, cut, paste, Enter,
// the length limit. With more text than the field shows, the sticker just
// picked and the caret must be in view. Nowhere may a raw [cat:…] code be visible, and nothing may
// widen the page. A phone's own keyboard cannot be tested here.
//
// Env: PLAYWRIGHT_MODULE, CHROME_PATH, TEST_URL, SHOT_DIR
import assert from 'node:assert/strict'
import fs from 'node:fs/promises'
import os from 'node:os'
import path from 'node:path'
import { USER, VIEWPORTS, collectErrors, ensureServer, json, launchBrowser, loadPlaywright, mockApi, quietInit } from './smoke-lib.mjs'
import { STICKERS, stickerChar } from '../src/lib/stickers.js'

const OUT = process.env.SHOT_DIR || path.join(os.tmpdir(), 'hz-cat-stickers')
await fs.mkdir(OUT, { recursive: true })
const ME = USER.username
const at = min => new Date(Date.now() - min * 60_000).toISOString()

const TALK = [
  ['mia', '今晚去吃火锅吗？'], [ME, '[cat:stars][cat:stars] 走'], ['mia', '我现在就想出门 [cat:eat]'],
  [ME, '还有两个会 [cat:cry]'], ['mia', '[cat:laugh][cat:laugh][cat:laugh]'], [ME, '几点散会我也 [cat:dunno]'],
  ['mia', 'https://horizonyhj.com/market[cat:sleep]'], [ME, '[cat:peek] 别睡过头'],
]
const HISTORY = TALK.map(([sender, content], i) => ({ id: i + 1, sender, room_key: `${ME}:mia`, content, created_at: at(40 - i * 4) }))
const CONVOS = [
  { username: 'mia', display_name: 'Mia', avatar_url: null, is_friend: true, unread: 0, last_sender: ME, last_content: '[cat:peek] 别睡过头', last_at: at(12) },
  { username: 'leo', display_name: 'Leo', avatar_url: null, is_friend: true, unread: 1, last_sender: 'leo', last_content: '[cat:shock][cat:shock]', last_at: at(90) },
]
const GID = '0f8b1c2d-1111-4222-8333-444455556666'
const GROUP = { id: GID, name: '周末吃饭小组', description: '', category: 'food', category_label: '', owner: 'mia', visibility: 'public', join_policy: 'open',
  my_status: 'member', member_count: 3, max_members: 20, members: [ME, 'mia', 'leo'].map(u => ({ username: u, display_name: u === ME ? 'Horizon' : u[0].toUpperCase() + u.slice(1) })), created_at: at(9000), cover_url: null }
const GTALK = [
  ['mia', '周六中午定好了，12 点'], ['leo', '[cat:cool] 收到'], [ME, '我可能晚十分钟 [cat:awkward]'], ['mia', '又来 [cat:angry][cat:angry]'],
  [ME, '[cat:sad] 地铁的锅'], ['leo', '[cat:meh]'],
]
const GMSG = GTALK.map(([sender, content], i) => ({ id: i + 1, sender, sender_display: sender === ME ? 'Horizon' : sender[0].toUpperCase() + sender.slice(1), content, created_at: at(60 - i * 5) }))
const post = (id, extra) => ({ id, username: 'mia', display_name: 'Mia', is_anonymous: false, is_mine: false, avatar_url: null, mbti_type: null, zodiac: null,
  color_key: 'default', created_at: at(200), like_count: 0, liked_by_me: false, reply_count: 0, top_replies: [], reply_to: null, ...extra })
const anon = { is_anonymous: true, username: null, display_name: '' }
const POSTS = [
  post('p1', { content: '新来的外卖店居然半夜两点还在送 [cat:shock][cat:eat]', like_count: 3, reply_count: 2, top_replies: [
    post('r1', { username: 'leo', display_name: 'Leo', content: '刚点完，[cat:yawn] 等着', reply_to: null }),
    post('r2', { ...anon, content: '减肥的人 [cat:cry]', reply_to: { display_name: 'Leo', is_anonymous: false, content: '刚点完，[cat:yawn] 等着' } })] }),
  post('p2', { ...anon, content: '谁把我的伞拿走了 [cat:ears]' }),
  post('p3', { content: '周末有人一起爬山吗 [cat:smile]', color_key: 'blue' }),
]

const PLACES = {
  friends: { url: '/friends', max: 1000, field: '.fr-compose__in', send: '.fr-compose .btn-primary', scope: '.fr-shell', drawn: '.fr-msg .stk' },
  group: { url: `/groups?g=${GID}`, max: 1000, field: '.gr-chat__input input', send: '.gr-chat__input .btn-primary', scope: '.gr-chat', drawn: '.gr-msg__bubble .stk' },
  board: { url: '/feedback', max: 500, field: '.fb-page textarea', send: '.fb-page form .btn-primary', scope: '.fb-page', drawn: '.fb-msg .stk' },
}

const { chromium } = await loadPlaywright()
const server = await ensureServer()
const browser = await launchBrowser(chromium)
const failures = []

/* The clipboard is one per browser, and the runs share it. */
let clipboard = Promise.resolve()
const withClipboard = (fn) => { const mine = clipboard.then(fn); clipboard = mine.catch(() => {}); return mine }

/** The font has loaded and gives this character colours, not a box or a shape. */
const drawnInField = (page, char) => page.evaluate(async c => {
  const font = '64px "Arch Bay Stickers"'
  await document.fonts.load(font, c)
  const g = Object.assign(document.createElement('canvas'), { width: 110, height: 110 }).getContext('2d')
  g.font = font
  g.fillText(c, 0, 75)
  const d = g.getImageData(0, 0, 110, 110).data
  const colours = new Set()
  for (let i = 0; i < d.length; i += 4) if (d[i + 3] === 255) colours.add(d[i] << 16 | d[i + 1] << 8 | d[i + 2])
  return { wide: g.measureText(c).width / 64, colours: colours.size }
}, char)

/** Everything a text field does, with stickers in it. Mouse and keyboard. */
async function checkField({ page, field, place, max, pick, lang, got }) {
  const [CRY, EAT] = ['cry', 'eat'].map(stickerChar)
  const cry = lang === 'zh' ? '[猫猫大哭]' : '[Crying cat]'
  const is = async (value, caret, what) => assert.deepEqual(
    await field.evaluate(el => [el.value, el.selectionStart, el.selectionEnd]),
    [value, ...[caret].flat().length === 2 ? caret : [caret, caret]], what)
  const press = async (...keys) => { for (const k of keys) await page.keyboard.press(k) }
  const caretTo = at => field.evaluate((el, i) => { el.focus(); el.setSelectionRange(i, i) }, at)
  const start = async (value, caret) => { await field.fill(value); await caretTo(caret) }

  // Undo and redo, then typing on both sides and between two stickers.
  await start('ab', 1)
  await pick('cry');                       await is(`a${CRY}b`, 2, 'insert')
  await press('ControlOrMeta+z');                await is('ab', 1, 'undo a sticker')
  await press('ControlOrMeta+Shift+z');          assert.equal(await field.inputValue(), `a${CRY}b`, 'redo')
  await start(`a${CRY}b`, 2)
  await pick('eat')
  await press('ArrowLeft', 'x');           await is(`a${CRY}x${EAT}b`, 3, 'type between')
  await press('ArrowLeft', 'ArrowLeft', 'y'); await is(`ay${CRY}x${EAT}b`, 2, 'one step per sticker')

  // Selecting and deleting take whole stickers.
  await press('Shift+ArrowRight');         await is(`ay${CRY}x${EAT}b`, [2, 3], 'select one')
  await press('z');                        await is(`ayzx${EAT}b`, 3, 'type over it')
  await caretTo(5); await press('Backspace');   await is('ayzxb', 4, 'Backspace')
  await press('ControlOrMeta+z');                assert.equal(await field.inputValue(), `ayzx${EAT}b`, 'undo a deletion')
  await start(`${CRY}${EAT}`, 0)
  await press('Delete');                   await is(EAT, 0, 'Delete')
  await press('ControlOrMeta+a'); await pick('cry'); await is(CRY, 1, 'over a selection')

  // Pinyin: the half-typed letters, the word, and Enter while composing.
  const ime = await page.context().newCDPSession(page)
  const compose = text => ime.send('Input.imeSetComposition', { text, selectionStart: text.length, selectionEnd: text.length })
  await start(`${CRY}${EAT}`, 1)
  for (const text of ['n', 'ni', "ni'h", "ni'hao"]) { await compose(text); await is(`${CRY}${text}${EAT}`, 1 + text.length, 'composing') }
  const before = (await got()).length
  await field.evaluate(el => el.dispatchEvent(new KeyboardEvent('keydown', { key: 'Enter', keyCode: 229, isComposing: true, bubbles: true, cancelable: true })))
  assert.equal((await got()).length, before, 'Enter sent a half-typed word')
  await ime.send('Input.insertText', { text: '你好' })
  await is(`${CRY}你好${EAT}`, 3, 'word chosen')
  await compose('ma')
  await pick('cry')
  await is(`${CRY}你好ma${CRY}${EAT}`, 6, 'a sticker picked while composing keeps the letters')

  // Copy and cut carry names; pasting them, or plain text, gives them back.
  await withClipboard(async () => {
    const copied = () => page.evaluate(() => navigator.clipboard.readText())
    const putClip = text => page.evaluate(v => navigator.clipboard.writeText(v), text)
    await start(`a${CRY}b`, 0)
    await press('ControlOrMeta+a', 'ControlOrMeta+c')
    assert.equal(await copied(), `a${cry}b`, 'copy')
    await caretTo(3); await press('ControlOrMeta+v');       await is(`a${CRY}ba${CRY}b`, 6, 'paste')
    await press('ControlOrMeta+z');              assert.equal(await field.inputValue(), `a${CRY}b`, 'undo a paste')
    await press('ControlOrMeta+a', 'ControlOrMeta+x'); await is('', 0, 'cut')
    assert.equal(await copied(), `a${cry}b`, 'cut')
    await press('ControlOrMeta+z');              assert.equal(await field.inputValue(), `a${CRY}b`, 'undo a cut')
    await putClip('1\n[Eating cat][猫猫大哭][cat:cry][cat:nope]')
    await start('', 0)
    await press('ControlOrMeta+v')
    const pasted = await field.inputValue()
    assert.ok(pasted.endsWith(`${EAT}${CRY}${CRY}[cat:nope]`), `paste names and codes: ${JSON.stringify(pasted)}`)
    assert.equal(pasted.includes('\n'), place === 'board', 'line breaks')
    await page.evaluate(() => navigator.clipboard.write([new ClipboardItem({
      'text/html': new Blob(['<b>bold</b><img src="/stickers/cat/cry.webp">'], { type: 'text/html' }),
      'text/plain': new Blob(['bold'], { type: 'text/plain' }) })]))
    await start('', 0)
    await press('ControlOrMeta+v');              await is('bold', 4, 'only text is pasted')
  })

  // The limit counts what is stored: nine characters for [cat:cry].
  await start('x'.repeat(max - 8), 0)
  await pick('cry');                       await is('x'.repeat(max - 8), 0, 'no room')
  await start('x'.repeat(max - 9), 0)
  await pick('cry');                       await is(CRY + 'x'.repeat(max - 9), 1, 'just fits')
  await page.keyboard.type('y');           await is(CRY + 'x'.repeat(max - 9), 1, 'full')
  if (place === 'board') assert.match(await page.locator('.fb-page form').innerText(), new RegExp(`${max} / ${max}`))

  // Words for a screen reader, and only while there is something to say.
  const described = () => field.evaluate(el => document.getElementById(el.getAttribute('aria-describedby'))?.textContent ?? null)
  await start('ab', 1);                    assert.equal(await described(), null)
  await pick('cry');                       assert.equal(await described(), `a${cry}b`)

  // Enter: a new line on the board, send in a chat.
  if (place === 'board') {
    await press('Enter');                  await is(`a${CRY}\nb`, 3, 'new line')
    assert.equal((await got()).length, before)
  } else {
    await press('Enter')
    await page.waitForFunction(sel => document.querySelector(sel).value === '', PLACES[place].field, { timeout: 2000 })
    assert.equal((await got()).at(-1), 'a[cat:cry]b')
  }
  await field.fill('')
  assert.equal(await field.evaluate(el => el.matches(':placeholder-shown')), true, 'placeholder')
}

/** More text than the field shows: a sticker picked at the end or in the
 *  middle is in view afterwards, wherever the field was scrolled before. */
async function checkInView({ page, field, place, pick, openPicker, shot }) {
  const board = place === 'board'
  const axis = board ? 'scrollTop' : 'scrollLeft'
  const read = () => field.evaluate((el, k) => el[k], axis)
  const scrollTo = v => field.evaluate((el, [k, to]) => { el[k] = to; return el[k] }, [axis, v])
  const start = async (value, caret, from) => {
    await field.fill(value)
    await field.evaluate((el, i) => { el.focus(); el.setSelectionRange(i, i) }, caret)
    await openPicker()
    await scrollTo(from)
  }
  const words = '一二三四五六七八九十'

  // At the end, three in a row: the field is as far along as it goes.
  const long = board ? '一\n二\n三\n' : words.repeat(12)
  await start(long, long.length, 0)
  for (const id of ['cry', 'eat', 'cool']) await pick(id)
  const end = await read()
  await page.screenshot({ path: shot })
  const furthest = await scrollTo(1e6)
  assert.ok(furthest > 8, 'the text fits, so this proves nothing')
  assert.ok(furthest - end <= 2, `picked at the end, ${furthest - end}px out of view`)

  // In the middle. The browser scrolls to the caret when a letter is typed, so
  // if it has to move then, the caret was out of view.
  const middle = words.repeat(30)
  for (const from of [0, 1e6]) {
    await start(board ? middle.slice(0, 200) : middle, board ? 100 : 150, from)
    await pick('cry')
    const mine = await read()
    await field.evaluate((el, i) => { el.focus({ preventScroll: true }); el.setSelectionRange(i, i) }, board ? 101 : 151)
    await page.keyboard.type('x')
    const typed = await read()
    assert.ok(Math.abs(typed - mine) <= 2, `picked in the middle, from ${from}: ${mine}, typing moves it to ${typed}`)
  }
  if (board) for (const from of [0, 1e6]) {
    await start('一\n'.repeat(9) + '一', 9, from)   // the end of the fifth line
    await pick('cry')
    const cut = await field.evaluate(el => {
      const c = getComputedStyle(el), line = parseFloat(c.lineHeight), top = parseFloat(c.paddingTop) + 4 * line
      return { above: el.scrollTop - top, below: top + line - el.scrollTop - el.clientHeight }
    })
    assert.ok(cut.above <= 1 && cut.below <= 1, `the line is cut off, from ${from}: ${JSON.stringify(cut)}`)
  }
  // A sticker that ends the second line, with the caret already on the third.
  if (board) for (const from of [0, 1e6]) {
    const fit = await field.evaluate(el => {
      const c = getComputedStyle(el)
      return Math.floor((el.clientWidth - parseFloat(c.paddingLeft) - parseFloat(c.paddingRight)) / parseFloat(c.fontSize))
    })
    const at = 2 * fit - 2
    await start('字'.repeat(Math.min(8 * fit, 400)), at, from)
    await pick('cry')
    const mine = await read()
    await field.evaluate((el, i) => { el.focus({ preventScroll: true }); el.setSelectionRange(i, i) }, at)
    await page.keyboard.type('x')
    const typed = await read()
    assert.ok(Math.abs(typed - mine) <= 2, `the sticker ends a line out of view, from ${from}: ${mine}, typing before it moves it to ${typed}`)
  }
}

async function run(place, width, theme, lang) {
  const P = PLACES[place]
  const tag = `${place}-${width}-${theme}-${lang}`
  const touch = width < 500
  const context = await browser.newContext({ viewport: VIEWPORTS[width] || { width, height: touch ? 844 : 900 }, hasTouch: touch, isMobile: touch, deviceScaleFactor: 2,
    permissions: ['clipboard-read', 'clipboard-write'] })
  const sent = []
  await mockApi(context)
  await context.route('**/api/friends/conversations', json({ ok: true, conversations: CONVOS }))
  await context.route('**/api/friends/list', json({ ok: true, friends: CONVOS.map(c => ({ username: c.username, display_name: c.display_name, avatar_url: null })) }))
  await context.route('**/api/friends/mia/history*', json({ ok: true, messages: HISTORY, has_more: false }))
  await context.route('**/api/groups**', json({ ok: true, groups: [GROUP], categories: [], has_more: false }))
  await context.route(`**/api/groups/${GID}`, json({ ok: true, group: GROUP }))
  await context.route(`**/api/groups/${GID}/preview`, json({ ok: true, group: GROUP }))
  await context.route(`**/api/groups/${GID}/messages*`, r => {
    if (r.request().method() === 'POST') { sent.push(r.request().postDataJSON().content); return json({ ok: true, message: {} })(r) }
    return json({ ok: true, messages: GMSG })(r)
  })
  await context.route('**/api/feedback/messages*', r => {
    if (r.request().method() === 'POST') {
      const b = r.request().postDataJSON(); sent.push(b.content)
      return json({ ok: true, message: post('new', { username: ME, display_name: 'Horizon', is_mine: true, content: b.content }) })(r)
    }
    return json({ ok: true, messages: POSTS, total: POSTS.length, page: 1, per_page: 10, can_color: true, anon_left: 2, colors: [{ key: 'default' }, { key: 'blue' }] })(r)
  })
  const page = await context.newPage()
  const errors = collectErrors(page)
  await quietInit(page, lang, theme)
  try {
    await page.goto(server.base + P.url, { waitUntil: 'networkidle' })
    if (place === 'friends') {
      assert.equal(await page.locator('.fr-conv__last .stk').count(), 3, 'chat list preview not drawn')
      await page.locator('.fr-conv').first().click()
    }
    await page.locator(P.drawn).first().waitFor({ timeout: 8000 })
    // Drawn, at the size of the words around it, and no code left as text.
    const seen = await page.evaluate(sel => [...document.querySelectorAll(sel)].map(i => ({ ok: i.naturalWidth > 0, w: i.getBoundingClientRect().width, alt: i.alt })), P.drawn)
    assert.ok(seen.every(s => s.ok && s.alt), 'a sticker picture did not load')
    assert.ok(seen.every(s => s.w >= 24 && s.w <= 34), `sticker size ${seen.map(s => s.w)}`)
    const noCode = async () => assert.doesNotMatch(await page.locator('body').innerText(), /\[cat:/, 'raw code visible')
    await noCode()
    await page.screenshot({ path: path.join(OUT, `${tag}-1-chat.png`) })

    const field = page.locator(P.field)
    await field.fill('ab')
    await field.evaluate(el => { el.focus(); el.setSelectionRange(1, 1) })
    await page.locator(`${P.scope} .stk-toggle`).click()
    const items = page.locator('.stk-picker__item')
    assert.equal(await items.count(), STICKERS.length)
    await page.waitForFunction(() => [...document.querySelectorAll('.stk-picker img')].every(i => i.complete && i.naturalWidth))
    await page.waitForTimeout(300)
    const box = await items.first().boundingBox()
    assert.ok(box.width >= 44 && box.height >= 44, `tap target ${box.width}×${box.height}`)
    const last = await items.last().boundingBox()
    if (place !== 'board') assert.ok(last.y + last.height <= page.viewportSize().height + 1, 'picker runs off the screen')
    if (touch) assert.equal(await field.evaluate(el => document.activeElement === el), false, 'keyboard stays up over the picker')

    const pick = id => items.nth(STICKERS.indexOf(id)).click()
    const got = async () => (place === 'friends'
      ? page.evaluate(() => window.__hzFakeSocket.emitted.filter(e => e.event === 'chat_send').map(e => e.args[0].content))
      : sent)
    const tall = () => field.evaluate(el => el.getBoundingClientRect().height)
    const [CRY, EAT, COOL] = ['cry', 'eat', 'cool'].map(stickerChar)

    const plain = await tall()
    await pick('cry')
    assert.equal(await field.inputValue(), `a${CRY}b`)
    assert.equal(await tall(), plain, 'the field changed height')
    const ink = await drawnInField(page, CRY)
    assert.ok(Math.abs(ink.wide - 1.6) < .02 && ink.colours > 8, `not drawn in the field: ${JSON.stringify(ink)}`)
    const line = await field.evaluate(el => { const c = getComputedStyle(el); return parseFloat(c.lineHeight) / parseFloat(c.fontSize) })
    assert.ok(line > 1.55, `line height ${line} cuts the picture off`)

    if (touch) {
      // The next one goes after the first, though the field is not focused;
      // touching the field swaps the picker for the keyboard, and back.
      await pick('eat')
      assert.equal(await field.inputValue(), `a${CRY}${EAT}b`)
      await field.tap()
      await page.waitForTimeout(300)
      assert.equal(await field.evaluate(el => document.activeElement === el), true)
      assert.equal(await page.locator(`${P.scope} .stk-toggle[aria-expanded=true]`).count(), 0, 'picker stays open over the keyboard')
      await field.evaluate(el => el.setSelectionRange(3, 3))
      await page.keyboard.press('Backspace')
      assert.equal(await field.inputValue(), `a${CRY}b`)
      await page.locator(`${P.scope} .stk-toggle`).tap()
      await page.waitForTimeout(300)
      assert.equal(await field.evaluate(el => document.activeElement === el), false)
      await pick('cool')
      assert.equal(await field.inputValue(), `a${CRY}${COOL}b`)
    } else {
      await checkField({ page, field, place, max: P.max, pick, lang, got })
    }

    const openPicker = async () => {
      await page.locator(`${P.scope} .stk-toggle[aria-expanded=false]`).click({ timeout: 500 }).catch(() => {})
      await page.waitForTimeout(300)
    }
    await checkInView({ page, field, place, pick, openPicker, shot: path.join(OUT, `${tag}-4-long.png`) })

    // What goes to Horizon: words and stickers together in the field.
    const words = lang === 'zh' ? ['开完会就去吃饭', '快点'] : ['Lunch right after this', 'hurry']
    await field.fill(words[0] + EAT + COOL + words[1] + CRY)
    await openPicker()
    await page.screenshot({ path: path.join(OUT, `${tag}-2-field.png`) })
    await noCode()
    await field.fill('')
    await openPicker()
    await pick('eat'); await pick('cool')
    await page.locator(P.send).click()
    await page.waitForTimeout(200)
    assert.equal((await got()).at(-1), '[cat:eat][cat:cool]')
    assert.equal(await field.inputValue(), '')
    if (place === 'board') {
      await page.locator('.fb-reply .btn-link', { hasText: lang === 'zh' ? '回复' : 'Reply' }).first().click()
      // The strip is above the form, not in it.
      await page.locator('.fb-card--compose > .fb-quote .stk').waitFor({ timeout: 2000 })
      await page.locator('.fb-anon-toggle').click()
      await field.fill(words[1])
      await openPicker()
      await pick('cry')
      await noCode()
      await page.screenshot({ path: path.join(OUT, `${tag}-3-reply.png`) })
      await page.locator(P.send).click()
      await page.waitForTimeout(200)
      assert.equal(sent.at(-1), `${words[1]}[cat:cry]`)
    }
    if (place === 'friends') assert.equal(await page.locator('.fr-msg a[href="https://horizonyhj.com/market"]').count(), 1, 'link before a sticker')
    const wide = await page.evaluate(() => document.documentElement.scrollWidth - innerWidth)
    assert.ok(wide <= 0, `page is ${wide}px too wide`)
    assert.deepEqual(errors.pageerrors, [])
    assert.deepEqual(errors.consoleErrors, [])
    console.log('PASS', tag)
  } catch (e) {
    failures.push(tag); console.log('FAIL', tag, e.message.split('\n').slice(0, 6).join(' | '))
    await page.screenshot({ path: path.join(OUT, `${tag}-FAIL.png`) }).catch(() => {})
  } finally { await context.close() }
}

const jobs = []
for (const place of Object.keys(PLACES)) for (const width of [390, 1440]) for (const theme of ['light', 'dark']) jobs.push([place, width, theme, theme === 'light' ? 'zh' : 'en'])
await Promise.all([0, 1, 2].map(async () => { for (let j; (j = jobs.shift());) await run(...j) }))
await browser.close(); await server.stop()
console.log(failures.length ? `${failures.length} failed` : 'all passed', OUT)
process.exit(failures.length ? 1 : 0)
