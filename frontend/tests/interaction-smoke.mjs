// Interaction smoke gate (mocked API, fake socket.io, 390 + 1440):
//
//  tarot  open /tarot, press Start, take three cards; the fan must open, each
//         card must land and turn over, three labelled entries must appear, and
//         there must be no pageerror / console error. This is the exact path
//         the `pick` shadow (db58b79) broke: the page went blank on Start.
//  chat   open /friends → the Mia conversation, which holds a contact card
//         message; type and send a line (pending bubble, chat_send emitted,
//         echo swaps it in), open the + panel, close it again; no pageerror.
//  boundary  src/pages/Feedback.jsx is swapped at the dev server for a
//         component that throws on render; /feedback must show the
//         ErrorBoundary fallback with a title, Reload button and error id, log
//         to console.error, and send no POST while REPORT_CLIENT_ERRORS is off.
//  daily  the home-page daily card with POST /api/tarot/daily/reveal mocked to
//         500: the card must turn face up at once (the flip never waits on the
//         server), exactly one POST goes out, a second click sends none, and
//         the unsent flip is parked in localStorage under the signed-in
//         person's key so a reload (server still says face down) re-sends it
//         once and shows the card face up.
//
//   npm run test:interaction
//   PLAYWRIGHT_MODULE=… CHROME_PATH=… node tests/interaction-smoke.mjs [--only tarot,chat,boundary,daily]
import {
  DECK, ME, POSITIONS, VIEWPORTS, collectErrors, ensureServer, json, launchBrowser,
  loadPlaywright, mockApi, printTable, quietInit, sleep,
} from './smoke-lib.mjs'

const only = (() => {
  const i = process.argv.indexOf('--only')
  return i > 0 ? new Set(process.argv[i + 1].split(',')) : null
})()

// ── chat fixtures (same shape as chat-new-pill-check.mjs) ─────────────────
const now = Date.now()
const at = (minAgo) => new Date(now - minAgo * 60_000).toISOString()
const room = (a, b) => [a, b].sort().join(':')
const line = (id, sender, other, content, minAgo) => ({ id, sender, room_key: room(ME, other), content, created_at: at(minAgo) })
const MIA = []
for (let i = 0; i < 12; i++) {
  const mine = i % 3 === 0
  MIA.push(line(100 + i, mine ? ME : 'mia', 'mia', `${mine ? 'me' : 'mia'} line ${i}`, 200 - i * 5))
}
MIA[6] = line(106, 'mia', 'mia', '[sys:contact]' + JSON.stringify({ owner: 'mia', owner_name: 'Mia', scope: 'contact', fields: { phone: '+1 314 555 0100', wechat: 'mia_wx' } }), 170)
const CONVOS = [{ username: 'mia', display_name: 'Mia', avatar_url: null, is_friend: true, unread: 0, last_sender: 'mia', last_content: 'mia line 11', last_at: at(145) }]
const FRIENDS = CONVOS.map(c => ({ username: c.username, display_name: c.display_name, avatar_url: null, contact_access: false }))

async function mockChat(context) {
  await context.route('**/api/friends/conversations', json({ ok: true, conversations: CONVOS }))
  await context.route('**/api/friends/list', json({ ok: true, friends: FRIENDS }))
  await context.route('**/api/friends/mia/history*', json({ ok: true, messages: MIA, has_more: false }))
}

// ── tarot fixtures: a stateful spread, as tarot_controller would keep it ──
function mockTarot(context) {
  const state = { readingId: null, picks: [] }
  context.route('**/api/tarot/draw', json(() => { state.readingId = 'smoke-reading'; state.picks = []; return { ok: true, reading_id: state.readingId } }))
  context.route('**/api/tarot/pick', (route) => {
    const body = route.request().postDataJSON()
    const seat = body?.seat
    if (body?.reading_id !== state.readingId || !Number.isInteger(seat) || seat < 0 || seat >= DECK.length) {
      return route.fulfill({ status: 400, contentType: 'application/json', body: JSON.stringify({ ok: false, error: `bad pick ${JSON.stringify(body)}` }) })
    }
    const entry = { position: POSITIONS[state.picks.length], card: DECK[seat], seat }
    state.picks.push(entry)
    return route.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify({ ok: true, pick: entry, done: state.picks.length === POSITIONS.length }) })
  })
  context.route('**/api/tarot/readings/*/followups', json({ ok: true, followups: [] }))
  return state
}

const { chromium } = await loadPlaywright()
const server = await ensureServer()
const browser = await launchBrowser(chromium)
const rows = []

async function scenario(name, width, fn) {
  if (only && !only.has(name)) return
  const context = await browser.newContext({ viewport: VIEWPORTS[width] })
  await mockApi(context)
  const page = await context.newPage()
  const errs = collectErrors(page)
  await quietInit(page)
  const problems = []
  const check = (cond, msg) => { if (!cond) problems.push(msg) }
  let detail = ''
  try {
    detail = (await fn({ page, context, check, errs })) || ''
  } catch (e) {
    problems.push(`threw: ${String(e.message || e).split('\n')[0].slice(0, 200)}`)
    // A timed-out wait is usually the symptom; the page error is the cause.
    if (errs.pageerrors.length) problems.push(`pageerror: ${errs.pageerrors[0].split('\n')[0].slice(0, 160)}`)
  }
  rows.push({ scenario: name, width, result: problems.length ? 'FAIL' : 'PASS', detail: problems.join(' | ') || detail })
  await context.close()
}

const tarot = async ({ page, context, check, errs }) => {
  const state = mockTarot(context)
  await page.goto(server.base + '/tarot', { waitUntil: 'networkidle' })
  await page.waitForSelector('.tarot__card', { timeout: 15_000 })
  const fan = await page.locator('.tarot__card').count()
  check(fan === DECK.length, `fan has ${fan} cards, deck has ${DECK.length}`)

  await page.click('.tarot__actions .tarot__btn')
  // The riffle plays while /draw answers; choosing starts when a card is enabled.
  await page.waitForSelector('.tarot__card:not([disabled])', { timeout: 20_000 })
  const rootAfterStart = await page.evaluate(() => document.getElementById('root').innerText.trim().length)
  check(rootAfterStart > 0, '#root blank after Start')

  for (let i = 0; i < POSITIONS.length; i++) {
    // Take the first card still in the fan. The fan overlaps on purpose, so a
    // pointer click would hit a neighbour; the element's own click() reaches
    // takeCard(card, el) for exactly this card, as the row's nearest-card
    // pointerdown fallback does for a finger. Then wait for it to land and turn.
    await page.locator('.tarot__card:not([disabled])').first().evaluate(el => el.click())
    await page.waitForFunction((n) => document.querySelectorAll('.tarot__slot--revealed').length >= n, i + 1, { timeout: 15_000 })
    await sleep(150)
  }
  const revealed = await page.locator('.tarot__slot--revealed').count()
  const entries = await page.locator('.tarot__entry').count()
  const labels = await page.locator('.tarot__slot-label').allInnerTexts()
  const names = await page.locator('.tarot__card-name').allInnerTexts()
  check(revealed === 3, `${revealed} slots revealed`)
  check(entries === 3, `${entries} reading entries`)
  check(labels.every(Boolean) && labels.length === 3, `slot labels: ${JSON.stringify(labels)}`)
  check(names.every(Boolean), `card names: ${JSON.stringify(names)}`)
  check(state.picks.length === 3, `${state.picks.length} picks reached the API`)
  check(await page.locator('.tarot__error, .alert-danger').count() === 0, 'error text shown')
  check(errs.pageerrors.length === 0, `pageerror: ${errs.pageerrors[0]?.split('\n')[0]}`)
  check(errs.consoleErrors.length === 0, `console: ${errs.consoleErrors[0]?.slice(0, 160)}`)
  return `3 cards: ${names.join(' / ')}`
}

const chat = async ({ page, context, check, errs }) => {
  await mockChat(context)
  await page.goto(server.base + '/friends', { waitUntil: 'networkidle' })
  await page.waitForSelector('.fr-conv', { timeout: 10_000 })
  await page.click('.fr-conv:has-text("Mia")')
  await page.waitForSelector('.fr-msgs .fr-msg--card', { timeout: 10_000 })
  check(await page.locator('.fr-msg--card').count() === 1, 'card message not rendered')

  // Type and send: pending bubble, chat_send on the socket, echo swaps it.
  await page.fill('.fr-compose__in', 'smoke line')
  await page.click('.fr-compose .btn-primary')
  await page.waitForSelector('.fr-msg.is-me.is-pending', { timeout: 5_000 })
  const sent = await page.evaluate(() => window.__hzFakeSocket.emitted.filter(e => e.event === 'chat_send').pop()?.args[0])
  check(sent && sent.content === 'smoke line' && sent.client_id, `chat_send not emitted: ${JSON.stringify(sent)}`)
  await page.evaluate(([me, cid]) => {
    window.__hzFakeSocket.receive('chat_message', { id: 950, sender: me, room_key: [me, 'mia'].sort().join(':'), content: 'smoke line', client_id: cid, created_at: new Date().toISOString() })
  }, [ME, sent?.client_id])
  await sleep(300)
  check(await page.locator('.fr-msg.is-me.is-pending').count() === 0, 'pending bubble not swapped by echo')
  check(await page.locator('.fr-compose__in').inputValue() === '', 'composer not cleared after send')

  // + panel open → close
  const plus = page.locator('.fr-compose__plus')
  await plus.click()
  await page.waitForSelector('.fr-plus-wrap.is-open', { timeout: 3_000 })
  // The panel animates its height open; wait for the transition to settle.
  await page.waitForFunction(() => (document.querySelector('.fr-plus-wrap')?.getBoundingClientRect().height || 0) > 40, null, { timeout: 3_000 }).catch(() => {})
  check((await plus.getAttribute('aria-expanded')) === 'true', 'aria-expanded not true when open')
  const items = await page.locator('.fr-plus-wrap.is-open .fr-plus-menu__item').count()
  check(items >= 3, `${items} panel items`)
  const panelBox = await page.locator('.fr-plus-wrap').boundingBox()
  check(panelBox && panelBox.height > 40, `open panel height ${panelBox?.height}`)
  await plus.click()
  await page.waitForFunction(() => !document.querySelector('.fr-plus-wrap.is-open'), null, { timeout: 3_000 })
  check((await plus.getAttribute('aria-expanded')) === 'false', 'aria-expanded not false when closed')
  await sleep(400)
  check((await page.locator('.fr-plus-wrap').getAttribute('aria-hidden')) === 'true', 'closed panel not aria-hidden')

  check(errs.pageerrors.length === 0, `pageerror: ${errs.pageerrors[0]?.split('\n')[0]}`)
  check(errs.consoleErrors.length === 0, `console: ${errs.consoleErrors[0]?.slice(0, 160)}`)
  return `sent + echoed, panel ${items} items`
}

const boundary = async ({ page, context, check, errs }) => {
  // Swap one routed page at the module level so the real boundary in
  // main.jsx catches a real render error.
  await context.route('**/src/pages/Feedback.jsx*', (route) => route.fulfill({
    status: 200, contentType: 'application/javascript',
    body: "export default function Boom() { throw new Error('smoke: forced render error') }\n",
  }))
  const posts = []
  await context.route('**/api/client-errors', (route) => { posts.push(route.request().postDataJSON()); route.fulfill({ status: 204, body: '' }) })
  await page.goto(server.base + '/feedback', { waitUntil: 'networkidle' })
  await page.waitForSelector('[data-testid="error-boundary"]', { timeout: 10_000 })
  const title = (await page.locator('[data-testid="error-boundary"] h1').innerText()).trim()
  const idText = (await page.locator('[data-testid="error-boundary-id"]').innerText()).trim()
  const reload = page.locator('.error-boundary__reload')
  check(title.length > 0, 'fallback has no title')
  check(/[0-9a-z]+-[0-9a-z]{4}$/.test(idText), `error id missing: "${idText}"`)
  check(await reload.count() === 1, 'no reload button')
  const box = await reload.boundingBox()
  check(box && box.height >= 44, `reload button ${box?.height}px tall`)
  check(errs.consoleErrors.some(t => /\[ErrorBoundary [0-9a-z]+-[0-9a-z]{4}\]/.test(t)), 'boundary did not console.error with its id')
  check(errs.consoleErrors.some(t => /forced render error/.test(t)), 'original error not in console')
  await sleep(300)
  check(posts.length === 0, `${posts.length} POST(s) to /api/client-errors while REPORT_CLIENT_ERRORS is off`)
  // Reload leaves the fallback (the route still throws, so it comes back).
  await Promise.all([page.waitForEvent('load'), reload.click()])
  await page.waitForSelector('[data-testid="error-boundary"]', { timeout: 10_000 })
  return `fallback "${title}", ${idText}`
}

const DAILY_DAY = new Date().toISOString().slice(0, 10)
const daily = async ({ page, context, check, errs }) => {
  const card = DECK[0]
  const posts = []
  await context.route('**/api/tarot/daily', json({
    ok: true, cached: true,
    daily: { day: DAILY_DAY, card: { id: card.id, name: card.name, name_zh: card.name_zh, img: card.img, arcana: card.arcana },
             upright: true, text: 'smoke: a short line for today.', source: 'fallback', revealed: false },
  }))
  await context.route('**/api/tarot/daily/followups', json({ ok: true, day: DAILY_DAY, followups: [], quota: { used: 0, limit: 3, remaining: 3 } }))
  await context.route('**/api/auth/xp', json({ ok: true, xp: 0, level: 1, streak_days: 1, week: [] }))
  await context.route('**/api/tarot/daily/reveal', (route) => {
    posts.push(route.request().method())
    route.fulfill({ status: 500, contentType: 'application/json', body: JSON.stringify({ ok: false, error: 'smoke: reveal down' }) })
  })

  await page.goto(server.base + '/home', { waitUntil: 'networkidle' })
  await page.waitForSelector('.tarot-flip:not(.is-revealed)', { timeout: 15_000 })

  // Click and time the class change inside the page, so the Playwright
  // round trip is not part of the number. The flip is a synchronous React
  // state change; the POST is fire-and-forget behind it.
  const flipMs = await page.evaluate(() => new Promise((resolve) => {
    const btn = document.querySelector('.tarot-flip')
    const t0 = performance.now()
    const tick = () => {
      if (btn.classList.contains('is-revealed')) return resolve(performance.now() - t0)
      if (performance.now() - t0 > 2000) return resolve(Infinity)
      requestAnimationFrame(tick)
    }
    btn.click()
    tick()
  }))
  check(flipMs <= 150, `card turned after ${Math.round(flipMs)}ms (limit 150ms)`)
  await page.waitForFunction(() => document.querySelector('.tarot-flip__front img'), null, { timeout: 3_000 })
  await sleep(400)                                     // let the failed POST settle
  check(posts.length === 1, `${posts.length} POST(s) after the first flip`)
  check(posts.every(m => m === 'POST'), `reveal methods: ${posts.join(',')}`)
  check(await page.locator('.tarot-flip.is-revealed').count() === 1, 'card not face up after the failed POST')

  // A second click on the face-up card is a no-op: no flip back, no POST.
  await page.locator('.tarot-flip').evaluate(el => el.click())
  await sleep(400)
  check(posts.length === 1, `${posts.length} POST(s) after the second click`)
  check(await page.locator('.tarot-flip.is-revealed').count() === 1, 'card flipped back on second click')

  // The unsent flip is parked under this person's key for this card today.
  const pending = await page.evaluate(() => localStorage.getItem('archbay.dailyReveal.pending'))
  check(pending === `${ME}:${DAILY_DAY}:${card.id}`, `pending marker ${JSON.stringify(pending)}`)

  // Next visit (a second tab in the same context shares the origin's
  // localStorage; a reload while a routed request is still in flight trips
  // an interception assertion in playwright-core, so a new page it is): the
  // server still says face down, the marker says this person flipped this
  // card today, so the card opens face up and the reveal is re-sent exactly
  // once (and fails again, so the marker stays).
  await page.close()
  const again = await context.newPage()
  const errs2 = collectErrors(again)
  await quietInit(again)
  await again.goto(server.base + '/home', { waitUntil: 'networkidle' })
  await again.waitForSelector('.tarot-flip.is-revealed', { timeout: 15_000 })
  await sleep(400)
  check(posts.length === 2, `${posts.length} POST(s) after the next visit (expected the one re-send)`)
  check(await again.evaluate(() => localStorage.getItem('archbay.dailyReveal.pending')) === pending, 'pending marker dropped although the re-send failed')
  await again.close()

  const pageerrors = [...errs.pageerrors, ...errs2.pageerrors]
  const consoleErrors = [...errs.consoleErrors, ...errs2.consoleErrors]
  check(pageerrors.length === 0, `pageerror: ${pageerrors[0]?.split('\n')[0]}`)
  check(consoleErrors.length === 0, `console: ${consoleErrors[0]?.slice(0, 160)}`)
  return `flip ${Math.round(flipMs)}ms, ${posts.length} POSTs incl. re-send`
}

try {
  for (const width of [390, 1440]) {
    await scenario('tarot', width, tarot)
    await scenario('chat', width, chat)
    await scenario('boundary', width, boundary)
    await scenario('daily', width, daily)
  }
} finally {
  await browser.close()
  await server.stop()
}

printTable(rows, ['scenario', 'width', 'result', 'detail'])
const failed = rows.filter(r => r.result === 'FAIL')
console.log(`\n${rows.length - failed.length}/${rows.length} passed`)
process.exit(failed.length ? 1 : 0)
