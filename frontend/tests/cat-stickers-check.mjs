// Cat stickers in friend chat, group chat and the Message Board.
// 390 + 1440 × light + dark, mocked API, fake socket (tests/smoke-lib.mjs).
//
// In every place: the picker opens by button, lists every sticker with a
// loaded picture, puts the sticker's name at the caret, Backspace removes it
// whole, what is sent holds [cat:…] codes, and the conversation draws them.
// Nowhere may a raw [cat:…] code be visible, and nothing may widen the page.
//
// Env: PLAYWRIGHT_MODULE, CHROME_PATH, TEST_URL, SHOT_DIR
import assert from 'node:assert/strict'
import fs from 'node:fs/promises'
import os from 'node:os'
import path from 'node:path'
import { USER, VIEWPORTS, collectErrors, ensureServer, json, launchBrowser, loadPlaywright, mockApi, quietInit } from './smoke-lib.mjs'
import { STICKERS } from '../src/lib/stickers.js'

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
  friends: { url: '/friends', field: '.fr-compose__in', send: '.fr-compose .btn-primary', scope: '.fr-shell', drawn: '.fr-msg .stk' },
  group: { url: `/groups?g=${GID}`, field: '.gr-chat__input input', send: '.gr-chat__input .btn-primary', scope: '.gr-chat', drawn: '.gr-msg__bubble .stk' },
  board: { url: '/feedback', field: '.fb-page textarea', send: '.fb-page form .btn-primary', scope: '.fb-page', drawn: '.fb-msg .stk' },
}

const { chromium } = await loadPlaywright()
const server = await ensureServer()
const browser = await launchBrowser(chromium)
const failures = []

async function run(place, width, theme, lang) {
  const P = PLACES[place]
  const tag = `${place}-${width}-${theme}-${lang}`
  const touch = width < 500
  const context = await browser.newContext({ viewport: VIEWPORTS[width] || { width, height: touch ? 844 : 900 }, hasTouch: touch, isMobile: touch, deviceScaleFactor: 2 })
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

    await items.nth(STICKERS.indexOf('cry')).click()
    const label = lang === 'zh' ? '[猫猫大哭]' : '[Crying cat]'
    assert.equal(await field.inputValue(), `a${label}b`)
    if (!touch) {
      await page.keyboard.press('Backspace')   // on touch the picker is what is open, not the keyboard
      assert.equal(await field.inputValue(), 'ab')
      assert.equal(await page.locator('.stk-picker__item').first().isVisible(), true)
    }
    await field.fill('')
    await page.locator(`${P.scope} .stk-toggle[aria-expanded=false]`).click({ timeout: 500 }).catch(() => {})
    await page.waitForTimeout(300)
    await items.nth(STICKERS.indexOf('eat')).click()
    await items.nth(STICKERS.indexOf('cool')).click()
    await page.screenshot({ path: path.join(OUT, `${tag}-2-picker.png`) })
    await noCode()
    await page.locator(P.send).click()
    await page.waitForTimeout(200)
    const got = place === 'friends'
      ? await page.evaluate(() => window.__hzFakeSocket.emitted.filter(e => e.event === 'chat_send').map(e => e.args[0].content))
      : sent
    assert.equal(got.at(-1), '[cat:eat][cat:cool]')
    assert.equal(await field.inputValue(), '')
    if (place === 'board') {
      await page.locator('.fb-reply .btn-link', { hasText: lang === 'zh' ? '回复' : 'Reply' }).first().click()
      // The strip is above the form, not in it.
      await page.locator('.fb-card--compose > .fb-quote .stk').waitFor({ timeout: 2000 })
      await noCode()
      await page.screenshot({ path: path.join(OUT, `${tag}-3-reply.png`) })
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
