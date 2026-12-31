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
//         once and shows the card face up. The streak strip shows the step
//         GET /daily gave and leads to /tarot/deck.
//  gift   the flip that wins an upgraded face: the dialog opens with the won
//         face, Esc closes it, and the home card wears that face. GET /daily
//         answers as it did before the streak strip: none until the flip's answer.
//
//   npm run test:interaction
//   PLAYWRIGHT_MODULE=… CHROME_PATH=… node tests/interaction-smoke.mjs [--only tarot,chat,boundary,daily,gift,deck]
import { mkdirSync } from 'node:fs'
import path from 'node:path'
import en from '../src/i18n/en.js'
import zh from '../src/i18n/zh.js'
import { mockWeather } from './weather-fixtures.mjs'

import { mockOffers } from './offer-fixtures.mjs'
import {
  FRONTEND, DECK, ME, POSITIONS, VIEWPORTS, collectErrors, ensureServer, json, launchBrowser,
  loadPlaywright, mockApi, printTable, quietInit, sleep,
} from './smoke-lib.mjs'

const SHOTS = path.resolve(FRONTEND, '../Doc/fix-shots/20261217')
mkdirSync(SHOTS, { recursive: true })
const DICTS = { en, zh }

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

async function scenario(name, width, fn, lang = 'en') {
  if (only && !only.has(name)) return
  const context = await browser.newContext({ viewport: VIEWPORTS[width] })
  await mockApi(context)
  const page = await context.newPage()
  page.setDefaultTimeout(10_000)
  const errs = collectErrors(page)
  await quietInit(page, lang)
  const problems = []
  const check = (cond, msg) => { if (!cond) problems.push(msg) }
  let detail = ''
  try {
    detail = (await fn({ page, context, check, errs, lang, dict: DICTS[lang],
      shot: name => page.screenshot({ path: path.join(SHOTS, `${name}-${lang}-${width}.png`), fullPage: true }),
    })) || ''
    if (name.startsWith('offers-')) {
      check(errs.pageerrors.length === 0, `pageerror: ${errs.pageerrors[0]?.split('\n')[0]}`)
      check(errs.consoleErrors.length === 0, `console: ${errs.consoleErrors[0]?.slice(0, 160)}`)
      check(await page.locator('#root').innerText() !== '', '#root blank')
    }
  } catch (e) {
    problems.push(`threw: ${String(e.message || e).split('\n')[0].slice(0, 200)}`)
    // A timed-out wait is usually the symptom; the page error is the cause.
    if (errs.pageerrors.length) problems.push(`pageerror: ${errs.pageerrors[0].split('\n')[0].slice(0, 160)}`)
  }
  if (name.startsWith('offers-') && problems.length) {
    await page.screenshot({ path: path.join(SHOTS, `${name}-failure-${lang}-${width}.png`), fullPage: true }).catch(() => {})
  }
  rows.push({ scenario: name, width, lang, result: problems.length ? 'FAIL' : 'PASS', detail: problems.join(' | ') || detail })
  await context.close()
}

// A taken card must leave nothing behind it: no card still up, no neighbour still parted.
const STRAY = '.tarot__card.is-raised, .tarot__card[style*="--push-x"]'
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

  // A finger on the first card still in the fan, as events on the element: the
  // fan overlaps on purpose, so a real pointer would hit a neighbour. `dx` is
  // how far it slides before release. Returns how many cards were up meanwhile.
  const finger = (dx) => page.locator('.tarot__card:not([disabled])').first().evaluate((el, dx) => {
    const r = el.getBoundingClientRect()
    const at = { bubbles: true, cancelable: true, pointerType: 'touch', clientX: r.left + 4, clientY: r.top + 20 }
    el.dispatchEvent(new PointerEvent('pointerdown', { ...at, buttons: 1 }))
    if (dx) el.dispatchEvent(new PointerEvent('pointermove', { ...at, buttons: 1, clientX: at.clientX + dx }))
    const up = document.querySelectorAll('.tarot__card.is-raised').length
    el.dispatchEvent(new PointerEvent('pointerup', { ...at, clientX: at.clientX + dx }))
    el.dispatchEvent(new MouseEvent('click', { ...at, detail: 1, clientX: at.clientX + dx }))
    return up
  }, dx)

  check(await finger(40) === 1, 'a sliding finger did not keep exactly one card up')
  await sleep(150)
  check(state.picks.length === 0, 'a slide took a card')
  check(await page.locator(STRAY).count() === 0, 'a slide left a card raised or pushed aside')

  for (let i = 0; i < POSITIONS.length; i++) {
    // Tap the first card still in the fan, then wait for it to land and turn.
    check(await finger(0) === 1, `tap ${i + 1} did not raise exactly one card`)
    await page.waitForFunction((n) => document.querySelectorAll('.tarot__slot--revealed').length >= n, i + 1, { timeout: 15_000 })
    await sleep(150)
    check(await page.locator(STRAY).count() === 0, `pick ${i + 1} left a card raised or pushed aside`)
    if (i === 0) {
      // One card up: stepping on from it has nowhere to go, least of all to
      // a slot with no card yet (that used to take the whole page down).
      await page.click('.tarot__slot-frame:not([disabled])')
      await page.keyboard.press('ArrowRight')
      check(await page.locator('.tarot-inspect__name').count() === 1, 'stepping past the only face-up card lost the inspector')
      await page.keyboard.press('Escape')
      await page.waitForSelector('.tarot-inspect', { state: 'detached', timeout: 5_000 })
    }
  }
  check(await page.locator('.tarot__deck--gathered').count() === 1, 'deck not gathered after the third card')
  check(await page.locator(STRAY).count() === 0, 'a card raised or pushed aside in the gathered pile')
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
  const panelBox = await page.locator('.fr-plus-wrap:not(.fr-plus-wrap--stickers)').boundingBox()
  check(panelBox && panelBox.height > 40, `open panel height ${panelBox?.height}`)
  await plus.click()
  await page.waitForFunction(() => !document.querySelector('.fr-plus-wrap.is-open'), null, { timeout: 3_000 })
  check((await plus.getAttribute('aria-expanded')) === 'false', 'aria-expanded not false when closed')
  await sleep(400)
  check((await page.locator('.fr-plus-wrap:not(.fr-plus-wrap--stickers)').getAttribute('aria-hidden')) === 'true', 'closed panel not aria-hidden')

  check(errs.pageerrors.length === 0, `pageerror: ${errs.pageerrors[0]?.split('\n')[0]}`)
  check(errs.consoleErrors.length === 0, `console: ${errs.consoleErrors[0]?.slice(0, 160)}`)
  return `sent + echoed, panel ${items} items`
}

// Offers run in both languages at each viewport, against stateful API fixtures.
const offersMarket = async ({ page, context, check, dict, shot }) => {
  const { listing, posts } = await mockOffers(context)
  await page.goto(server.base + '/market/l/1', { waitUntil: 'networkidle' })
  const make = page.getByRole('button', { name: dict.market.offer.make, exact: true })
  await make.waitFor({ timeout: 10_000 })
  check(await page.getByRole('button', { name: dict.market.card.messageSeller, exact: true }).isVisible(), 'Message seller missing beside Make an offer')
  await shot('offers-detail-buyer')
  await make.click()
  const sheet = page.getByRole('dialog').last()
  const amount = sheet.locator('input[name="amount"]')
  await amount.waitFor()
  const send = sheet.getByRole('button', { name: dict.market.offer.send, exact: true })
  check(await amount.getAttribute('inputmode') === 'decimal', 'amount lacks decimal keypad hint')
  await amount.fill(String(listing.price))
  check(await send.isDisabled(), 'Send enabled at the list price')
  check(await sheet.locator('.field-error').innerText() === dict.errors.OFFER_EQUALS_PRICE, 'equal-price hint missing or untranslated')
  for (const invalid of ['0', '-1', '200.01', '80.001']) {
    await amount.fill(invalid)
    check(await send.isDisabled(), `Send enabled for invalid amount ${invalid}`)
  }
  await amount.fill('80')
  await sheet.locator('textarea[name="message"]').fill('Can collect tomorrow')
  check(await send.isEnabled(), 'valid offer cannot be sent')
  await shot('offers-sheet')
  await send.click()
  await page.waitForURL('**/friends*', { timeout: 10_000 })
  check(posts.length === 1 && posts[0].amount === 80 && posts[0].message === 'Can collect tomorrow', `expected one offer POST: ${JSON.stringify(posts)}`)
  return 'bounds + hint; one valid POST; lands in chat'
}

const offersChatSeller = async ({ page, context, check, dict, shot }) => {
  const { offer, posts } = await mockOffers(context, { owner: true })
  await page.goto(server.base + '/friends', { waitUntil: 'networkidle' })
  await page.locator('.fr-conv').filter({ hasText: 'Mia' }).click()
  const card = page.locator('.offer-card:not(.offer-card--update)').first()
  await card.waitFor()
  const accept = card.getByRole('button', { name: dict.market.offer.accept, exact: true })
  check(await accept.isVisible(), 'seller Accept missing')
  check(await card.getByRole('button', { name: dict.market.offer.decline, exact: true }).isVisible(), 'seller Decline missing')
  check(!(await page.locator('.fr-msgs').innerText()).includes('[sys:offer]'), 'raw offer JSON in chat')
  check(!(await card.innerText()).includes(ME), 'seller username leaked into card')
  await shot('offers-chat-seller')
  await accept.click()
  await page.waitForFunction(() => ![...document.querySelectorAll('.offer-card button')].length)
  check(posts.length === 1 && posts[0].action === 'accept', `expected one accept POST: ${JSON.stringify(posts)}`)
  // The server broadcasts its persisted answer card to both participants.
  await page.evaluate(update => window.__hzFakeSocket.receive('chat_message', update), {
    id: 503, sender: ME, room_key: [ME, 'mia'].sort().join(':'),
    content: '[sys:offer_update]' + JSON.stringify({ ...offer, status: 'accepted' }), created_at: new Date().toISOString(),
  })
  await page.locator('.offer-card--update').waitFor()
  check(!(await page.locator('.fr-msgs').innerText()).includes('[sys:offer_update]'), 'raw update JSON in chat')
  await shot('offers-chat-seller-accepted')
  return 'Accept / Decline render; accept POST; update folds'
}

const offersChatBuyer = async ({ page, context, check, dict, shot }) => {
  await mockOffers(context, { status: 'accepted' })
  await page.goto(server.base + '/friends', { waitUntil: 'networkidle' })
  await page.locator('.fr-conv').filter({ hasText: 'Mia' }).click()
  const card = page.locator('.offer-card:not(.offer-card--update)').first()
  await card.waitFor()
  await page.locator('.offer-card--update').waitFor()
  check(await card.getByRole('button').count() === 0, 'accepted buyer card still actionable')
  const text = await card.innerText()
  check(text.includes(dict.friends.card.offerReservedForYou.split('{amount}')[0]), 'buyer reservation confirmation missing')
  check(!text.includes('[sys:') && !text.includes(ME), 'raw data or username in buyer card')
  await shot('offers-chat-buyer-accepted')
  return 'accepted buyer confirmation + folded update'
}

const offersOwner = async ({ page, context, check, dict, shot }) => {
  await mockOffers(context, { owner: true })
  await page.goto(server.base + '/market?tab=create', { waitUntil: 'networkidle' })
  const fixed = page.getByRole('radio', { name: dict.market.enum.negotiable.no, exact: true })
  const negotiable = page.getByRole('radio', { name: dict.market.enum.negotiable.yes, exact: true })
  await fixed.waitFor()
  check(await fixed.isChecked(), 'new listings do not default to Fixed price')
  await negotiable.check()
  check(await negotiable.isChecked() && !(await fixed.isChecked()), 'price-mode radios not exclusive')
  await shot('offers-create-price-mode')
  await page.goto(server.base + '/market?tab=mylistings', { waitUntil: 'networkidle' })
  const badge = page.locator('.market-card__meta button.badge-pill--warn').first()
  await badge.waitFor()
  check((await badge.innerText()).includes('1'), 'owner pending-offer count missing')
  await shot('offers-my-listings-badge')
  await badge.click()
  const dialog = page.getByRole('dialog').last()
  await dialog.getByRole('button', { name: dict.market.offer.accept, exact: true }).waitFor()
  check(await dialog.getByText('Mia', { exact: true }).count() > 0, 'owner strip lacks buyer display name')
  await shot('offers-detail-owner')
  return 'create radio default/toggle; My Listings badge opens seller offer strip'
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
             upright: true, text: 'smoke: a short line for today.', source: 'fallback', revealed: false,
             faces: { due: false, step: 2, reward_days: [3, 5, 7] } },
  }))
  await context.route('**/api/tarot/daily/followups', json({ ok: true, day: DAILY_DAY, followups: [], quota: { used: 0, limit: 3, remaining: 3 } }))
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
  check(await page.locator('a.daily-streak[href="/tarot/deck"] .face-streak__day.is-on').count() === 2, 'the streak strip is not on day 2, or does not lead to the deck')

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

// The flip that wins a face: the gift dialog comes up, Esc closes it, and the
// card behind it now wears the new face. GET /daily answers as it did before the
// streak strip (a deploy in progress): no strip, no crash, until the flip's answer.
const gift = async ({ page, context, check }) => {
  const card = DECK[0]
  const day = (img, faces) => ({ day: DAILY_DAY, card: { ...card, img }, upright: true, text: 'smoke', source: 'fallback', revealed: img !== card.img, faces })
  const upgraded_img = `upgraded/${card.id}.jpg`
  await context.route('**/api/tarot/daily', json({ ok: true, daily: day(card.img, { due: true, next_in: 1 }) }))
  await context.route('**/api/tarot/daily/followups', json({ ok: true, day: DAILY_DAY, followups: [], quota: { used: 0, limit: 3, remaining: 3 } }))
  await context.route('**/api/tarot/daily/reveal', json({ ok: true, won: [{ ...card, upgraded_img }], daily: day(upgraded_img, { due: false, step: 3, reward_days: [3, 5, 7] }) }))
  await page.goto(server.base + '/home', { waitUntil: 'networkidle' })
  check(await page.locator('.daily-gift').count() === 1, 'no gift line on the face-down card')
  await page.locator('button.tarot-flip').evaluate(el => el.click())
  check(await page.locator('.daily-ask__toggle').count() === 1 && await page.locator('.daily-streak').count() === 0, 'an answer without reward_days still draws a strip')
  await page.waitForSelector('.face-reward', { timeout: 5_000 })
  check(await page.locator(`.face-reward img[src$="${upgraded_img}"]`).count() === 1, 'won face not in the dialog')
  await page.keyboard.press('Escape')
  await page.waitForSelector('.face-reward', { state: 'detached', timeout: 3_000 })
  check(await page.locator(`button.tarot-flip img[src$="${upgraded_img}"]`).count() === 1, 'home card kept the classic face')
  check(await page.locator('a.daily-streak[href="/tarot/deck"] .face-streak__day.is-on').count() === 3, 'the streak strip is not on day 3 after the flip')
  return 'dialog, new face, streak strip'
}

// 牌组: a won card switches to its classic face; one not won yet offers only a
// silhouette. 图鉴 lists both series, each with its own count, and ×2 on a card
// with a spare, which can be given to one of many friends. The face not won is never loaded.
const deck = async ({ page, context, check }) => {
  const loaded = []
  page.on('request', r => loaded.push(r.url()))
  await context.route('**/api/tarot/faces/*', json({ ok: true }))
  await context.route('**/api/tarot/spares/*/give', json({ ok: true }))
  await context.route('**/api/friends/list', json({ ok: true, friends: Array.from({ length: 100 }, (_, i) => ({ username: `login_${i}`, display_name: `Friend ${i}` })) }))
  await page.goto(server.base + '/tarot/deck', { waitUntil: 'networkidle' })
  const tile = (i) => page.locator('.face-tile').nth(i)
  check(await page.locator('.face-tile').count() === DECK.length, 'not every card is in the grid')
  await tile(0).click()
  await page.locator('.face-option').nth(1).click()
  await page.locator('.face-option[aria-pressed="true"]').locator(`img[src="/tarot/${DECK[0].img}"]`).waitFor({ timeout: 3_000 })
  await page.keyboard.press('Escape')
  check(await tile(0).locator(`img[src="/tarot/${DECK[0].img}"]`).count() === 1, 'the grid kept the other face')
  await tile(1).click()
  check(await page.locator('.face-option').first().isDisabled(), 'a face not won can be chosen')
  check(await page.locator(`.face-option img[src$="silhouette/${DECK[1].id}.webp"]`).count() === 1, 'no silhouette')
  await page.keyboard.press('Escape')
  await page.locator('a[href="/tarot/album"]').click()
  await page.locator('.face-progress').nth(1).waitFor({ timeout: 3_000 })
  const counts = (await page.locator('.face-group span').allInnerTexts()).join()
  check(counts === `${DECK.length} / ${DECK.length},${Math.ceil(DECK.length / 3)} / ${DECK.length}`, `album counts ${counts}`)
  check(await tile(DECK.length + 1).locator(`img[src$="silhouette/${DECK[1].id}.webp"]`).count() === 1, 'the album shows a face not won')
  check((await page.locator('.face-tile__count').allInnerTexts()).join() === '×2', 'the spare is not marked')
  await tile(DECK.length).click()
  await page.locator('.face-picker__give').click()
  await page.locator('.face-give').waitFor({ timeout: 3_000 })
  check(await page.evaluate(() => parseInt(document.body.style.top)) < 0, 'the page jumped to the top behind the dialog')
  const send = page.locator('.face-give .btn-primary')
  const search = page.locator('.face-give input[type=search]')
  const rows = page.locator('.face-give .bill-friends__row')
  await rows.nth(99).waitFor({ timeout: 3_000 })
  const at = await search.boundingBox()
  const box = await send.boundingBox()
  check(box.y + box.height <= page.viewportSize().height, 'a long friend list pushes the send button off the screen')
  await search.fill('friend 57')
  check((await rows.allInnerTexts()).join() === 'Friend 57', 'the search did not narrow the list')
  check((await search.boundingBox()).y === at.y, 'the search box moved while typing')
  await rows.first().click()
  check(await send.isEnabled(), 'a friend found by search cannot be picked')
  await search.fill('friend 58')
  await search.fill('')
  check(await send.isDisabled(), 'a friend the search hid would still get the card')
  await search.fill('friend 58')
  await rows.first().click()
  const [sent] = await Promise.all([page.waitForRequest('**/api/tarot/spares/*/give'), send.click()])
  check(sent.postDataJSON().to === 'login_58', `the card went to ${sent.postData()}`)
  check(!loaded.some(u => u.includes(`upgraded/${DECK[1].id}`)), 'the hidden face was loaded')
  return 'switch, silhouette, album, give, search'
}

try {
  for (const width of [390, 1440]) {
    await scenario('tarot', width, tarot)
    await scenario('chat', width, chat)
    await scenario('boundary', width, boundary)
    await scenario('daily', width, daily)
    await scenario('gift', width, gift)
    await scenario('deck', width, deck)
    for (const lang of ['en', 'zh']) {
      await scenario('weather', width, weather, lang)
      await scenario('offers-market', width, offersMarket, lang)
      await scenario('offers-chat-seller', width, offersChatSeller, lang)
      await scenario('offers-chat-buyer', width, offersChatBuyer, lang)
      await scenario('offers-owner', width, offersOwner, lang)
    }
  }
} finally {
  await browser.close()
  await server.stop()
}

printTable(rows, ['scenario', 'width', 'lang', 'result', 'detail'])
const failed = rows.filter(r => r.result === 'FAIL')
console.log(`\n${rows.length - failed.length}/${rows.length} passed`)
process.exit(failed.length ? 1 : 0)

async function weather({ page, context, check, dict }) {
  await mockWeather(context)
  await page.goto(server.base + '/home')
  const pill = page.locator('.awc-unit')
  const temp = page.locator('.awc-temp')
  check(await temp.innerText() === '13°', 'initial temperature')
  check(await pill.innerText() === dict.weather.unitC, 'initial unit')
  await pill.click()
  check(await temp.innerText() === '56°', 'Fahrenheit temperature')
  check(await pill.innerText() === dict.weather.unitF, 'Fahrenheit label')
  const line = await page.locator('.awc-small').innerText()
  check(line.includes('52°') && line.includes('62°/29°'), line)
  check(await page.evaluate(() => localStorage.getItem('archbay.weather.tempUnit')) === 'f', 'storage')
  await page.reload()
  check(await temp.innerText() === '56°', 'reload')
  await page.locator('.wg-trend-toggle').click()
  for (const unit of ['F', 'C']) {
    if (unit === 'C') await pill.click()
    await page.locator('.ytitle').filter({ hasText: '°' + unit }).waitFor()
    const row = await page.locator('.weather-chart tbody tr').first().textContent()
    check(row.includes(unit === 'F' ? '50°F36°F' : '10°C2°C'), row)
  }
}
