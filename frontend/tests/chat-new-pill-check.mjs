// Friend chat → "↓ n new messages" pill check (390 + 1440, zh + en).
// Mocked API; socket.io-client is replaced by tests/fake-socket-io.js via
// tests/vite.chatpill.config.js, so incoming lines are pushed with
// window.__hzFakeSocket.receive('chat_message', …).
//
//  1. Open a conversation that contains a card message (AI_TEAM rule): the
//     list is at the bottom, no pill, no console error.
//  2. At the bottom an incoming line auto-follows (scrollTop stays pinned),
//     and no pill appears.
//  3. Scroll up, receive two partner lines: scrollTop does not move, the
//     pill reads the count, is ≥44px tall, sits inside the message column
//     and above the composer, and the page never widens past the viewport.
//  4. Click the pill: list lands on the newest message, pill gone.
//  5. Send a line of my own (pending bubble → server echo with client_id),
//     scroll up, receive one partner line: the count is exactly 1 — the
//     echo's id swap must not make the whole history count as unseen.
//  6. Switch to another conversation while the pill is up: pill gone.
//
// Env: PLAYWRIGHT_MODULE, CHROME_PATH, TEST_URL (default :5189), SHOT_DIR
//   npx vite --config tests/vite.chatpill.config.js --host 127.0.0.1 --port 5189
import fs from 'node:fs/promises'
import path from 'node:path'
import { fileURLToPath } from 'node:url'

const PW = process.env.PLAYWRIGHT_MODULE
const EXE = process.env.CHROME_PATH
if (!PW || !EXE) { console.error('Set PLAYWRIGHT_MODULE and CHROME_PATH'); process.exit(2) }
const { chromium } = await import(PW)
const HERE = path.dirname(fileURLToPath(import.meta.url))
const BASE = process.env.TEST_URL || 'http://127.0.0.1:5189'
const OUT = process.env.SHOT_DIR || path.resolve(HERE, '../../Doc/fix-shots/20261209')
await fs.mkdir(OUT, { recursive: true })

const ME = 'horizon'
const USER = { id: 1, username: ME, display_name: 'Horizon', role: 'horizon', lang: null, avatar_url: null }
const now = Date.now()
const at = (minAgo) => new Date(now - minAgo * 60_000).toISOString()
const room = (a, b) => [a, b].sort().join(':')
const line = (id, sender, other, content, minAgo) => ({ id, sender, room_key: room(ME, other), content, created_at: at(minAgo) })

// 40 lines so the column overflows at both sizes; a contact card in the middle.
const MIA = []
for (let i = 0; i < 40; i++) {
  const mine = i % 3 === 0
  MIA.push(line(100 + i, mine ? ME : 'mia', 'mia', `${mine ? 'me' : 'mia'} line ${i} — some longer text so the bubble wraps on a phone`, 400 - i * 5))
}
MIA[20] = line(120, 'mia', 'mia', '[sys:contact]' + JSON.stringify({ owner: 'mia', owner_name: 'Mia', scope: 'contact', fields: { phone: '+1 314 555 0100', wechat: 'mia_wx' } }), 300)
const SAM = [line(300, 'sam', 'sam', 'hey from sam', 30), line(301, ME, 'sam', 'hi sam', 20)]
const CONVOS = [
  { username: 'mia', display_name: 'Mia', avatar_url: null, is_friend: true, unread: 0, last_sender: 'mia', last_content: 'mia line 39', last_at: at(205) },
  { username: 'sam', display_name: 'Sam', avatar_url: null, is_friend: true, unread: 0, last_sender: ME, last_content: 'hi sam', last_at: at(20) },
]
const FRIENDS = CONVOS.map(c => ({ username: c.username, display_name: c.display_name, avatar_url: null, contact_access: false }))

async function mock(context) {
  const json = (body) => (r) => r.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify(body) })
  await context.route('**/api/**', json({ ok: true, requests: [], friends: [], conversations: [], groups: [], messages: [], suggestions: [], users: [], online: [], deals: [], result: null }))
  await context.route('**/api/auth/check-session', json({ ok: true, logged_in: true, local_dev: false, user: USER }))
  await context.route('**/api/friends/notifications', json({ ok: true, unread: { total: 0, by_friend: {} }, friend_requests: [], contact_requests: [] }))
  await context.route('**/api/friends/conversations', json({ ok: true, conversations: CONVOS }))
  await context.route('**/api/friends/list', json({ ok: true, friends: FRIENDS }))
  await context.route('**/api/friends/mia/history*', json({ ok: true, messages: MIA, has_more: false }))
  await context.route('**/api/friends/sam/history*', json({ ok: true, messages: SAM, has_more: false }))
}

const browser = await chromium.launch({ headless: true, executablePath: EXE })
const failures = []
const report = []

for (const lang of ['zh', 'en']) {
  for (const width of [390, 1440]) {
    const tag = `${lang}@${width}`
    const check = (cond, msg) => { if (!cond) failures.push(`${tag}: ${msg}`) }
    const context = await browser.newContext({ viewport: { width, height: width === 390 ? 844 : 900 } })
    await mock(context)
    const page = await context.newPage()
    const errors = []
    page.on('console', m => { if (m.type() === 'error' && !/Failed to load resource/.test(m.text())) errors.push(m.text()) })
    page.on('pageerror', e => errors.push(String(e)))
    await page.addInitScript((l) => {
      localStorage.setItem('archbay.lang', l)
      localStorage.setItem('theme', 'light')
      localStorage.setItem('archbay.nav', 'closed')
      // The push-alerts banner would push the chat pane below a phone fold.
      localStorage.setItem('archbay.push_prompt.snoozed_until', String(Date.now() + 864e5))
    }, lang)
    await page.goto(`${BASE}/friends`, { waitUntil: 'networkidle' })
    await page.waitForSelector('.fr-conv', { timeout: 10_000 })
    await page.click('.fr-conv:has-text("Mia")')
    await page.waitForSelector('.fr-msgs .fr-msg--card', { timeout: 10_000 })
    await page.waitForTimeout(400)

    const state = () => page.evaluate(() => {
      const el = document.querySelector('.fr-msgs')
      const btn = document.querySelector('.fr-newpill__btn')
      const live = document.querySelector('.fr-newpill')
      const compose = document.querySelector('.fr-compose')
      const r = (n) => n ? n.getBoundingClientRect().toJSON() : null
      return {
        scrollTop: Math.round(el.scrollTop), scrollHeight: el.scrollHeight, clientHeight: el.clientHeight,
        gap: Math.round(el.scrollHeight - el.scrollTop - el.clientHeight),
        pill: btn ? { text: btn.textContent.trim(), rect: r(btn) } : null,
        liveRole: live?.getAttribute('role'), liveAria: live?.getAttribute('aria-live'), liveH: live ? live.getBoundingClientRect().height : null,
        list: r(el), compose: r(compose),
        docW: document.documentElement.scrollWidth, clientW: document.documentElement.clientWidth,
        cards: document.querySelectorAll('.fr-msg--card').length,
      }
    })
    const receive = (id, sender, other, text) => page.evaluate(([id, sender, other, text, me]) => {
      const key = [me, other].sort().join(':')
      window.__hzFakeSocket.receive('chat_message', { id, sender, room_key: key, content: text, created_at: new Date().toISOString() })
    }, [id, sender, other, text, ME])

    // 1. opened at the bottom, card rendered, no pill
    let s = await state()
    check(s.cards === 1, `card message not rendered (${s.cards})`)
    check(s.gap <= 2, `not at bottom on open (gap ${s.gap})`)
    check(s.scrollHeight > s.clientHeight + 200, `column does not overflow (${s.scrollHeight}/${s.clientHeight})`)
    check(!s.pill, 'pill shown at bottom on open')
    check(s.liveRole === 'status' && s.liveAria === 'polite', `live region ${s.liveRole}/${s.liveAria}`)
    check(s.liveH === 0, `empty live region has height ${s.liveH}`)
    const openScrollHeight = s.scrollHeight

    // 2. at the bottom: auto-follow, no pill
    await receive(900, 'mia', 'mia', 'follow me please')
    await page.waitForTimeout(300)
    s = await state()
    check(s.scrollHeight > openScrollHeight, 'incoming line not appended')
    check(s.gap <= 2, `auto-follow broke (gap ${s.gap})`)
    check(!s.pill, 'pill shown while following')

    // 3. scrolled up: no jump, pill with count
    await page.evaluate(() => { const el = document.querySelector('.fr-msgs'); el.scrollTop = Math.round(el.scrollHeight * 0.3) })
    await page.waitForTimeout(250)
    const before = await state()
    check(before.gap > 80, `scroll-up did not take (gap ${before.gap})`)
    await receive(901, 'mia', 'mia', 'first unseen line')
    await page.waitForTimeout(200)
    await receive(902, 'mia', 'mia', 'second unseen line')
    await page.waitForTimeout(400)
    s = await state()
    check(s.scrollTop === before.scrollTop, `list jumped ${before.scrollTop} → ${s.scrollTop}`)
    check(!!s.pill, 'pill missing after two unseen lines')
    if (s.pill) {
      check(/\b2\b/.test(s.pill.text), `pill text "${s.pill.text}" lacks the count 2`)
      check(s.pill.rect.height >= 44, `pill height ${s.pill.rect.height} < 44`)
      check(s.pill.rect.bottom <= s.list.bottom + 0.5 && s.pill.rect.top >= s.list.top, 'pill outside the message column')
      check(!s.compose || s.pill.rect.bottom <= s.compose.top + 0.5, `pill overlaps composer (${s.pill.rect.bottom} > ${s.compose?.top})`)
      check(s.pill.rect.left >= 0 && s.pill.rect.right <= width, 'pill outside viewport (x)')
      check(s.pill.rect.top >= 0 && s.pill.rect.bottom <= (width === 390 ? 844 : 900), `pill outside viewport (y: ${s.pill.rect.top}–${s.pill.rect.bottom})`)
    }
    check(s.docW <= s.clientW, `page overflow ${s.docW} > ${s.clientW}`)
    const pillText = s.pill?.text
    const pillH = s.pill?.rect.height
    const pillW = s.pill?.rect.width
    await page.screenshot({ path: path.join(OUT, `chat-pill-${lang}-${width}.png`) })

    // own line while scrolled up: still following off, count unchanged
    // (own sends re-pin the list by design; here only partner lines are pushed)

    // 4. click → bottom, pill gone
    await page.click('.fr-newpill__btn')
    await page.waitForTimeout(900)
    s = await state()
    check(s.gap <= 2, `click did not reach bottom (gap ${s.gap})`)
    check(!s.pill, 'pill still shown after click')
    await page.screenshot({ path: path.join(OUT, `chat-pill-after-${lang}-${width}.png`) })

    // 5. my own line + its echo, then scrolled up + one partner line → exactly 1
    await page.fill('.fr-compose__in', 'my own line')
    await page.click('.fr-compose .btn-primary')
    await page.waitForSelector('.fr-msg.is-me.is-pending', { timeout: 5_000 })
    const sent = await page.evaluate(() => window.__hzFakeSocket.emitted.filter(e => e.event === 'chat_send').pop()?.args[0])
    check(sent && sent.client_id && sent.content === 'my own line', `chat_send not emitted (${JSON.stringify(sent)})`)
    await page.evaluate(([me, cid]) => {
      window.__hzFakeSocket.receive('chat_message', { id: 950, sender: me, room_key: [me, 'mia'].sort().join(':'), content: 'my own line', client_id: cid, created_at: new Date().toISOString() })
    }, [ME, sent?.client_id])
    await page.waitForTimeout(300)
    s = await state()
    check(s.gap <= 2 && !s.pill, `after own echo: gap ${s.gap}, pill ${!!s.pill}`)
    check(await page.locator('.fr-msg.is-me.is-pending').count() === 0, 'pending bubble not swapped by echo')
    await page.evaluate(() => { const el = document.querySelector('.fr-msgs'); el.scrollTop = 0 })
    await page.waitForTimeout(250)
    await receive(903, 'mia', 'mia', 'third unseen line')
    await page.waitForTimeout(300)
    s = await state()
    check(s.pill && s.pill.text.replace(/\D/g, '') === '1', `pill after own echo + one partner line: "${s.pill?.text}" (expected exactly 1)`)

    // 6. switch conversation → reset
    if (width === 390) await page.click('.fr-back')
    await page.click('.fr-conv:has-text("Sam")')
    await page.waitForSelector('.fr-msgs .fr-msg', { timeout: 10_000 })
    await page.waitForTimeout(300)
    s = await state()
    check(!s.pill, 'pill survived a conversation switch')
    check(s.gap <= 2, `new conversation not at bottom (gap ${s.gap})`)

    check(errors.length === 0, `console: ${errors.join(' | ')}`)
    report.push({ tag, pillText, pillH, pillW, listBottom: Math.round(before.list.bottom), composeTop: Math.round(before.compose?.top ?? -1), errors: errors.length })
    await context.close()
  }
}

await browser.close()
console.log(JSON.stringify(report, null, 2))
if (failures.length) { console.error('FAILURES:\n' + failures.join('\n')); process.exit(1) }
console.log(`OK — screenshots in ${OUT}`)
