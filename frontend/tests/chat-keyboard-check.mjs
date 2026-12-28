// Friend chat → iPhone keyboard layout check (390×844 light/dark + 1440).
// Mocked API; socket.io-client is replaced by tests/fake-socket-io.js via
// tests/vite.chatpill.config.js (same harness as chat-safearea-check.mjs).
//
// One number sizes the phone chat pane: visualViewport.height, published by
// Friends.jsx as --vvh on <html>; the pane is `position: fixed` under the
// topbar with height --vvh − topbar and the page behind it is locked
// (useScrollLock). iOS already takes the keyboard out of
// visualViewport.height, so the keyboard must be counted exactly once: no
// --kbh, no dvh on top of --vvh.
//
// Headless Chromium has no on-screen keyboard. The keyboard is simulated at
// the source: `VisualViewport.prototype.height` (and offsetTop / scale) are
// overridden through an init script and a real `resize` / `scroll` event is
// dispatched on window.visualViewport, so the Friends.jsx listener does the
// publishing, exactly as on a phone. The iOS "reveal the focused input"
// scroll is simulated with window.scrollTo(0, 200), a real focus() on the
// composer and on the file input, and a visual-viewport pan (offsetTop 100).
//
//  390 (iPhone 13 emulation, 34px bottom inset through CDP), light + dark:
//   - open chat: --vvh 844px, pane fixed 60–844, body locked, --kbh absent;
//   - window.scrollTo(0, 200): scrollY stays 0, back arrow / pane top fixed;
//   - keyboard up (visualViewport.height 544): --vvh 544px, pane 60–544
//     (height 484), topbar 0–60 and back arrow unchanged, composer bottom
//     544 with its input ending 8px above the keyboard line, scrollTo /
//     focus() still leave scrollY at 0, messages scroll internally;
//   - visual-viewport pan of 100px with the keyboard up: Friends.jsx calls
//     window.scrollTo(0, 0) once; the same pan at pinch scale 2 is left alone;
//   - '+' panel open with the keyboard up: composer rises by the panel
//     height, panel ends at the pane bottom (544);
//   - "↓ n new messages" pill with the keyboard up: inside the message
//     column, above the composer, inside the visible band;
//   - keyboard down (height 844 again): pane back to 60–844;
//   - close chat: body lock released, Chats list visible.
//  1440 light: pane is position:relative (desktop untouched), body not
//   locked, composer bottom 888 / '+' panel 91px; a smaller --vvh on desktop
//   does not change the pane height.
//  Resize 1440 → 390 with the chat open: lock engages; 390 → 1440: released.
//
// Env: PLAYWRIGHT_MODULE, CHROME_PATH, TEST_URL (default :5193), SHOT_DIR
//   npx vite --config tests/vite.chatpill.config.js --host 127.0.0.1 --port 5193
import fs from 'node:fs/promises'
import path from 'node:path'
import { fileURLToPath } from 'node:url'

const PW = process.env.PLAYWRIGHT_MODULE
const EXE = process.env.CHROME_PATH
if (!PW || !EXE) { console.error('Set PLAYWRIGHT_MODULE and CHROME_PATH'); process.exit(2) }
const { chromium } = await import(PW)
const HERE = path.dirname(fileURLToPath(import.meta.url))
const BASE = process.env.TEST_URL || 'http://127.0.0.1:5193'
const OUT = process.env.SHOT_DIR || path.resolve(HERE, '../../Doc/fix-shots/20261209')
await fs.mkdir(OUT, { recursive: true })

const TOPBAR = 60
const KB_VVH = 544 // visualViewport.height with a 300px keyboard on an 844px screen
const IPHONE_INSET = 34
const GAP = 8 // .fr-shell.is-chat .fr-compose padding-bottom

const ME = 'horizon'
const USER = { id: 1, username: ME, display_name: 'Horizon', role: 'horizon', lang: null, avatar_url: null }
const now = Date.now()
const at = (minAgo) => new Date(now - minAgo * 60_000).toISOString()
const room = (a, b) => [a, b].sort().join(':')
const line = (id, sender, other, content, minAgo) => ({ id, sender, room_key: room(ME, other), content, created_at: at(minAgo) })
const MIA = []
for (let i = 0; i < 30; i++) {
  const mine = i % 3 === 0
  MIA.push(line(100 + i, mine ? ME : 'mia', 'mia', `${mine ? 'me' : 'mia'} line ${i} — some longer text so the bubble wraps on a phone`, 400 - i * 5))
}
const CONVOS = [{ username: 'mia', display_name: 'Mia', avatar_url: null, is_friend: true, unread: 0, last_sender: 'mia', last_content: 'mia line 29', last_at: at(255) }]
const FRIENDS = CONVOS.map(c => ({ username: c.username, display_name: c.display_name, avatar_url: null, contact_access: false }))

async function mock(context) {
  const json = (body) => (r) => r.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify(body) })
  await context.route('**/api/**', json({ ok: true, requests: [], friends: [], conversations: [], groups: [], messages: [], suggestions: [], users: [], online: [], deals: [], result: null }))
  await context.route('**/api/auth/check-session', json({ ok: true, logged_in: true, local_dev: false, user: USER }))
  await context.route('**/api/friends/notifications', json({ ok: true, unread: { total: 0, by_friend: {} }, friend_requests: [], contact_requests: [] }))
  await context.route('**/api/friends/conversations', json({ ok: true, conversations: CONVOS }))
  await context.route('**/api/friends/list', json({ ok: true, friends: FRIENDS }))
  await context.route('**/api/friends/mia/history*', json({ ok: true, messages: MIA, has_more: false }))
}

const browser = await chromium.launch({ headless: true, executablePath: EXE })
const failures = []
const report = []
const near = (a, b, tol = 1.5) => Math.abs(a - b) <= tol

async function openPage({ theme, width, height, inset }) {
  const context = await browser.newContext({ viewport: { width, height } })
  await mock(context)
  const page = await context.newPage()
  const errors = []
  page.on('console', m => { if (m.type() === 'error' && !/Failed to load resource/.test(m.text())) errors.push(m.text()) })
  page.on('pageerror', e => errors.push(String(e)))
  await page.addInitScript((th) => {
    localStorage.setItem('archbay.lang', 'zh')
    localStorage.setItem('theme', th)
    localStorage.setItem('archbay.nav', 'closed')
    localStorage.setItem('archbay.push_prompt.snoozed_until', String(Date.now() + 864e5))
    // Keyboard simulation at the source: window.__vv overrides what the
    // page reads from visualViewport; the real values apply otherwise.
    const proto = window.VisualViewport && window.VisualViewport.prototype
    if (proto) {
      for (const key of ['height', 'offsetTop', 'scale']) {
        const real = Object.getOwnPropertyDescriptor(proto, key).get
        Object.defineProperty(proto, key, { configurable: true, get() { return window.__vv && window.__vv[key] != null ? window.__vv[key] : real.call(this) } })
      }
    }
    window.__scrollToCalls = []
    const realScrollTo = window.scrollTo.bind(window)
    window.scrollTo = (...args) => { window.__scrollToCalls.push(args); return realScrollTo(...args) }
  }, theme)
  const cdp = await context.newCDPSession(page)
  await cdp.send('Emulation.setSafeAreaInsetsOverride', { insets: { top: 0, topMax: 0, left: 0, leftMax: 0, right: 0, rightMax: 0, bottom: inset, bottomMax: inset } })
  await page.goto(`${BASE}/friends`, { waitUntil: 'networkidle' })
  await page.waitForSelector('.fr-conv', { timeout: 10_000 })
  return { context, page, errors }
}

async function openChat(page) {
  await page.click('.fr-conv:has-text("Mia")')
  await page.waitForSelector('.fr-msgs .fr-msg', { timeout: 10_000 })
  await page.waitForTimeout(500)
}

const state = (page) => page.evaluate(() => {
  const q = (s) => document.querySelector(s)
  const r = (n) => n ? n.getBoundingClientRect().toJSON() : null
  const pane = q('.fr-pane'), compose = q('.fr-compose'), wrap = q('.fr-plus-wrap'), msgs = q('.fr-msgs'), pill = q('.fr-newpill__btn')
  const back = q('.fr-back'), topbar = q('.topbar'), input = q('.fr-compose__in'), avatar = q('.fr-ph .fr-av')
  const cs = pane ? getComputedStyle(pane) : null
  const root = getComputedStyle(document.documentElement)
  return {
    scrollY: window.scrollY,
    bodyPos: document.body.style.position || '',
    panePos: cs ? cs.position : null, paneZ: cs ? cs.zIndex : null,
    composePad: compose ? getComputedStyle(compose).paddingBottom : null,
    pane: r(pane), compose: r(compose), wrap: r(wrap), msgs: r(msgs), pill: r(pill), back: r(back), topbar: r(topbar), input: r(input), avatar: r(avatar),
    backVisible: !!back && back.getClientRects().length > 0,
    pillVisible: !!pill && pill.getClientRects().length > 0,
    msgsScrollTop: msgs ? msgs.scrollTop : null,
    msgsScrollable: msgs ? msgs.scrollHeight > msgs.clientHeight + 1 : null,
    gap: msgs ? Math.round(msgs.scrollHeight - msgs.scrollTop - msgs.clientHeight) : null,
    vvh: root.getPropertyValue('--vvh').trim(),
    kbh: root.getPropertyValue('--kbh').trim(),
    scrollToCalls: window.__scrollToCalls.length,
    docW: document.documentElement.scrollWidth, clientW: document.documentElement.clientWidth,
    docH: document.documentElement.scrollHeight, clientH: document.documentElement.clientHeight,
    activeEl: document.activeElement ? (document.activeElement.className || document.activeElement.tagName) : null,
  }
})

const tryScroll = (page) => page.evaluate(() => { window.scrollTo(0, 200); document.documentElement.scrollTop = 200; document.body.scrollTop = 200; return window.scrollY })
// Keyboard / pan simulation: set the override, then fire the event the way
// the browser would (resize for a height change, scroll for a pan).
const setViewport = (page, vv, event) => page.evaluate(([vv, event]) => {
  window.__vv = vv
  window.visualViewport.dispatchEvent(new Event(event))
}, [vv, event])

// ── phone ────────────────────────────────────────────────────────────────────
async function phone(theme) {
  const width = 390, height = 844
  const tag = `${theme}@390`
  const check = (cond, msg) => { if (!cond) failures.push(`${tag}: ${msg}`) }
  const { context, page, errors } = await openPage({ theme, width, height, inset: IPHONE_INSET })

  const listBefore = await page.evaluate(() => ({ rail: !!document.querySelector('.fr-rail'), bodyPos: document.body.style.position || '' }))
  check(listBefore.rail && listBefore.bodyPos === '', `Chats list: body already locked (${listBefore.bodyPos})`)

  await openChat(page)
  const base = await state(page)
  check(base.vvh === `${height}px`, `--vvh ${base.vvh} with the keyboard down, wanted ${height}px`)
  check(base.kbh === '', `--kbh is still published (${base.kbh})`)
  check(base.panePos === 'fixed', `pane position ${base.panePos}, wanted fixed`)
  check(Number(base.paneZ) < 99, `pane z-index ${base.paneZ} not below the topbar (99)`)
  check(near(base.pane.top, TOPBAR, 0.5), `pane top ${base.pane.top}, wanted ${TOPBAR}`)
  check(near(base.pane.bottom, height, 0.5), `pane bottom ${base.pane.bottom}, wanted ${height}`)
  check(near(base.pane.left, 0, 0.5) && near(base.pane.right, width, 0.5), `pane not full width (${base.pane.left}–${base.pane.right})`)
  check(near(base.topbar.top, 0, 0.5) && near(base.topbar.bottom, TOPBAR, 0.5), `topbar ${base.topbar.top}–${base.topbar.bottom}`)
  check(base.backVisible && base.back.top >= TOPBAR, `back arrow not visible under the topbar (${JSON.stringify(base.back)})`)
  check(base.bodyPos === 'fixed', `body not locked while the chat is open (position "${base.bodyPos}")`)
  check(base.composePad === `${GAP}px`, `composer padding-bottom ${base.composePad}, wanted ${GAP}px`)
  check(near(base.compose.bottom, height, 0.5), `composer bottom ${base.compose.bottom}, wanted ${height}`)
  check(near(base.input.bottom, height - GAP, 1), `input bottom ${base.input.bottom}, wanted ${height - GAP}`)
  check(base.docW <= base.clientW, `horizontal overflow ${base.docW} > ${base.clientW}`)
  check(base.activeEl === 'fr-compose__in', `composer not focused after opening (${base.activeEl})`)
  check(base.scrollY === 0, `scrollY ${base.scrollY} right after opening`)

  // iOS-style "reveal the input" scroll, keyboard down.
  const y1 = await tryScroll(page)
  await page.waitForTimeout(100)
  const afterScroll = await state(page)
  check(y1 === 0 && afterScroll.scrollY === 0, `document scrolled with the keyboard down (scrollY ${afterScroll.scrollY})`)
  check(near(afterScroll.back.top, base.back.top, 0.5), `back arrow moved on scroll (${base.back.top} → ${afterScroll.back.top})`)
  check(near(afterScroll.pane.top, TOPBAR, 0.5), `pane top moved on scroll (${afterScroll.pane.top})`)
  await page.screenshot({ path: path.join(OUT, `chat-keyboard-${theme}-390-down.png`) })

  // Keyboard up: visualViewport.height 544, then the iOS scroll + real focus on both inputs.
  const callsBeforeKeyboard = afterScroll.scrollToCalls
  await setViewport(page, { height: KB_VVH }, 'resize')
  await page.waitForTimeout(150)
  await page.focus('.fr-compose__in')
  await page.evaluate(() => document.querySelector('.fr-compose__in').scrollIntoView({ block: 'center' }))
  const y2 = await tryScroll(page)
  await page.evaluate(() => { const f = document.querySelector('.fr-compose input[type="file"]'); f.style.display = ''; f.focus(); f.style.display = 'none' })
  await page.waitForTimeout(150)
  const up = await state(page)
  check(up.vvh === `${KB_VVH}px`, `--vvh not published from visualViewport (${up.vvh})`)
  check(up.kbh === '', `--kbh published with the keyboard up (${up.kbh})`)
  check(y2 === 0 && up.scrollY === 0, `document scrolled with the keyboard up (scrollY ${up.scrollY})`)
  check(near(up.pane.top, TOPBAR, 0.5), `pane top ${up.pane.top} with the keyboard up, wanted ${TOPBAR}`)
  check(near(up.pane.height, KB_VVH - TOPBAR, 0.5), `pane height ${up.pane.height}, wanted ${KB_VVH - TOPBAR}`)
  check(near(up.pane.bottom, KB_VVH, 0.5), `pane bottom ${up.pane.bottom}, wanted ${KB_VVH}`)
  check(near(up.back.top, base.back.top, 0.5) && near(up.back.left, base.back.left, 0.5), `back arrow moved with the keyboard (${base.back.top} → ${up.back.top})`)
  check(near(up.topbar.top, 0, 0.5) && near(up.topbar.bottom, TOPBAR, 0.5), `topbar moved with the keyboard (${up.topbar.top}–${up.topbar.bottom})`)
  check(!!base.avatar && !!up.avatar, 'header avatar (.fr-ph .fr-av) not found')
  if (base.avatar && up.avatar) check(near(up.avatar.top, base.avatar.top, 0.5) && near(up.avatar.left, base.avatar.left, 0.5), `header avatar moved with the keyboard (${base.avatar.top} → ${up.avatar.top})`)
  check(near(up.compose.bottom, KB_VVH, 0.5), `composer bottom ${up.compose.bottom}, wanted the keyboard line ${KB_VVH}`)
  check(near(up.input.bottom, KB_VVH - GAP, 1), `input bottom ${up.input.bottom}, wanted ${KB_VVH - GAP} (8px above the keyboard)`)
  check(up.input.top >= TOPBAR, `composer input above the pane (${up.input.top})`)
  check(up.msgsScrollable, 'message list not scrollable with the keyboard up')
  check(up.gap <= 2, `message list not pinned to the bottom after the keyboard rose (gap ${up.gap})`)
  check(up.docW <= up.clientW, `horizontal overflow with the keyboard up ${up.docW} > ${up.clientW}`)
  // Messages scroll internally, the document still does not.
  const internal = await page.evaluate(() => { const el = document.querySelector('.fr-msgs'); const before = el.scrollTop; el.scrollTop = 0; return { before, after: el.scrollTop, scrollY: window.scrollY } })
  check(internal.before > 0 && internal.after === 0 && internal.scrollY === 0, `internal scroll failed (${JSON.stringify(internal)})`)
  const afterInternal = await state(page)
  check(near(afterInternal.back.top, base.back.top, 0.5) && near(afterInternal.pane.top, TOPBAR, 0.5), 'pane or back arrow moved while scrolling messages')
  await page.evaluate(() => { const el = document.querySelector('.fr-msgs'); el.scrollTop = el.scrollHeight })
  await page.waitForTimeout(100)
  await page.screenshot({ path: path.join(OUT, `chat-keyboard-${theme}-390-up.png`) })

  // iOS pans the visual viewport to reveal the input: Friends.jsx snaps it
  // back once (scrollTo(0, 0)); a pinch-zoomed pan is the user's and stays.
  const callsBeforePan = (await state(page)).scrollToCalls
  await setViewport(page, { height: KB_VVH, offsetTop: 100 }, 'scroll')
  await page.waitForTimeout(100)
  const panned = await page.evaluate(() => window.__scrollToCalls.slice())
  const snapCalls = panned.slice(callsBeforePan).filter(a => a[0] === 0 && a[1] === 0)
  check(snapCalls.length === 1, `expected one scrollTo(0, 0) after a 100px visual-viewport pan, got ${snapCalls.length} (${JSON.stringify(panned.slice(callsBeforePan))})`)
  await setViewport(page, { height: KB_VVH, offsetTop: 100, scale: 2 }, 'scroll')
  await page.waitForTimeout(100)
  const zoomed = await page.evaluate(() => window.__scrollToCalls.length)
  check(zoomed === panned.length, `scrollTo called ${zoomed - panned.length}× for a pinch-zoomed pan; should be left alone`)
  await setViewport(page, { height: KB_VVH }, 'scroll')
  await page.waitForTimeout(100)
  const afterPan = await state(page)
  check(afterPan.vvh === `${KB_VVH}px` && near(afterPan.pane.bottom, KB_VVH, 0.5), `pane changed by the pan simulation (${afterPan.vvh}, bottom ${afterPan.pane.bottom})`)

  // '+' panel with the keyboard up.
  await page.click('.fr-compose__plus')
  await page.waitForTimeout(600)
  const open = await state(page)
  check(open.wrap.height > 60, `open panel height ${open.wrap.height}`)
  check(near(open.compose.top, up.compose.top - open.wrap.height, 2), `composer did not move up by the panel height (${up.compose.top} → ${open.compose.top}, panel ${open.wrap.height})`)
  check(near(open.wrap.top, open.compose.bottom, 1), `panel not directly below composer (${open.wrap.top} vs ${open.compose.bottom})`)
  check(near(open.wrap.bottom, KB_VVH, 1), `panel bottom ${open.wrap.bottom}, wanted ${KB_VVH}`)
  check(near(open.pane.top, TOPBAR, 0.5) && open.scrollY === 0, 'pane moved when the + panel opened')
  check(open.gap <= 2, `list not re-pinned after opening the panel (gap ${open.gap})`)
  await page.screenshot({ path: path.join(OUT, `chat-keyboard-${theme}-390-plus.png`) })
  await page.click('.fr-compose__plus')
  await page.waitForTimeout(500)

  // New-message pill with the keyboard up.
  await page.evaluate(() => { const el = document.querySelector('.fr-msgs'); el.scrollTop = Math.round(el.scrollHeight * 0.3) })
  await page.waitForTimeout(250)
  for (const [id, text] of [[901, 'first unseen line'], [902, 'second unseen line']]) {
    await page.evaluate(([id, text, rk, ts]) => window.__hzFakeSocket.receive('chat_message', { id, sender: 'mia', room_key: rk, content: text, created_at: ts }), [id, text, room(ME, 'mia'), new Date().toISOString()])
    await page.waitForTimeout(200)
  }
  await page.waitForTimeout(300)
  const withPill = await state(page)
  check(withPill.pillVisible, 'new-message pill not shown after scrolling up')
  if (withPill.pill) {
    check(withPill.pill.bottom <= withPill.msgs.bottom + 0.5, `pill ${withPill.pill.bottom} leaves the message column ${withPill.msgs.bottom}`)
    check(withPill.pill.bottom <= withPill.compose.top + 0.5, `pill ${withPill.pill.bottom} overlaps the composer ${withPill.compose.top}`)
    check(withPill.pill.bottom <= KB_VVH && withPill.pill.top >= TOPBAR, `pill outside the visible band (${withPill.pill.top}–${withPill.pill.bottom})`)
  }
  check(withPill.scrollY === 0, `document scrolled when messages arrived (${withPill.scrollY})`)
  await page.screenshot({ path: path.join(OUT, `chat-keyboard-${theme}-390-pill.png`) })
  await page.click('.fr-newpill__btn')
  await page.waitForTimeout(500)

  // Keyboard down again.
  await setViewport(page, null, 'resize')
  await page.waitForTimeout(150)
  const down = await state(page)
  check(down.vvh === `${height}px`, `--vvh ${down.vvh} after the keyboard went down`)
  check(near(down.pane.top, TOPBAR, 0.5) && near(down.pane.bottom, height, 0.5), `pane did not return to 60–844 after the keyboard went down (${down.pane.top}–${down.pane.bottom})`)
  check(near(down.compose.bottom, height, 0.5), `composer bottom ${down.compose.bottom} after the keyboard went down`)
  check(down.scrollY === 0 && down.bodyPos === 'fixed', 'lock lost or document scrolled after the keyboard went down')

  // Close the chat: lock released, list back.
  await page.click('.fr-back')
  await page.waitForTimeout(300)
  const closed = await page.evaluate(() => ({ rail: !!document.querySelector('.fr-rail') && document.querySelector('.fr-rail').getClientRects().length > 0, bodyPos: document.body.style.position || '', scrollY: window.scrollY, pane: getComputedStyle(document.querySelector('.fr-pane')).display }))
  check(closed.rail, 'Chats list not visible after closing the chat')
  check(closed.bodyPos === '', `body still locked after closing the chat (${closed.bodyPos})`)
  check(closed.pane === 'none', `pane still displayed after closing (${closed.pane})`)

  check(errors.length === 0, `console: ${errors.join(' | ')}`)
  const rect = (r) => r && { top: +r.top.toFixed(1), bottom: +r.bottom.toFixed(1), left: +r.left.toFixed(1), right: +r.right.toFixed(1), height: +r.height.toFixed(1) }
  report.push({
    tag, panePos: base.panePos, paneZ: base.paneZ, bodyLocked: base.bodyPos === 'fixed', kbhPublished: base.kbh !== '' || up.kbh !== '',
    keyboardDown: { vvh: base.vvh, scrollY: base.scrollY, pane: rect(base.pane), topbar: rect(base.topbar), back: rect(base.back), avatar: rect(base.avatar), compose: rect(base.compose), input: rect(base.input), scrollYAfterScrollTo: afterScroll.scrollY },
    keyboardUp: { vvh: up.vvh, scrollY: up.scrollY, pane: rect(up.pane), topbar: rect(up.topbar), back: rect(up.back), avatar: rect(up.avatar), compose: rect(up.compose), input: rect(up.input), msgs: rect(up.msgs), scrollYAfterScrollTo: up.scrollY, snapBackCallsOnPan: snapCalls.length, callsOnZoomedPan: zoomed - panned.length },
    plusPanel: { height: Math.round(open.wrap.height), bottom: Math.round(open.wrap.bottom), composeTop: Math.round(open.compose.top) },
    pill: withPill.pill ? { bottom: Math.round(withPill.pill.bottom), msgsBottom: Math.round(withPill.msgs.bottom) } : null,
    keyboardDownAgain: { vvh: down.vvh, pane: rect(down.pane), compose: rect(down.compose) },
    bodyAfterClose: closed.bodyPos, errors: errors.length, scrollToCallsBeforeKeyboard: callsBeforeKeyboard,
  })
  await context.close()
}

// ── desktop ──────────────────────────────────────────────────────────────────
async function desktop() {
  const width = 1440, height = 900
  const tag = 'light@1440'
  const check = (cond, msg) => { if (!cond) failures.push(`${tag}: ${msg}`) }
  const { context, page, errors } = await openPage({ theme: 'light', width, height, inset: IPHONE_INSET })
  await openChat(page)
  const base = await state(page)
  check(base.panePos === 'relative', `desktop pane position ${base.panePos}, wanted relative`)
  check(base.bodyPos === '', `desktop body locked (${base.bodyPos})`)
  check(!base.backVisible, 'back arrow visible on desktop')
  check(near(base.compose.bottom, 888, 1), `desktop composer bottom ${base.compose.bottom}, was 888 before this change`)
  await setViewport(page, { height: 600 }, 'resize') // a shorter visual viewport on desktop must not move anything either
  await page.waitForTimeout(100)
  const withVvh = await state(page)
  check(withVvh.vvh === '600px', `--vvh not published on desktop (${withVvh.vvh})`)
  check(near(withVvh.pane.height, base.pane.height, 0.5), `desktop pane height changed with --vvh (${base.pane.height} → ${withVvh.pane.height})`)
  check(withVvh.scrollToCalls === base.scrollToCalls, 'desktop called scrollTo on a visual viewport change')
  await setViewport(page, null, 'resize')
  await page.click('.fr-compose__plus')
  await page.waitForTimeout(600)
  const open = await state(page)
  check(near(open.wrap.height, 91, 2), `desktop panel height ${open.wrap.height}, was 91 before this change`)
  check(near(open.compose.top, base.compose.top - open.wrap.height, 2), 'desktop composer did not move by the panel height')
  await page.screenshot({ path: path.join(OUT, 'chat-keyboard-light-1440.png') })
  await page.click('.fr-compose__plus')
  await page.waitForTimeout(400)

  // Resize across the breakpoint with the chat open.
  await page.setViewportSize({ width: 390, height: 844 })
  await page.waitForTimeout(400)
  const narrow = await state(page)
  check(narrow.panePos === 'fixed' && narrow.bodyPos === 'fixed', `lock did not engage after resizing to 390 (pane ${narrow.panePos}, body "${narrow.bodyPos}")`)
  check(near(narrow.pane.top, TOPBAR, 0.5) && near(narrow.pane.bottom, 844, 0.5), `pane ${narrow.pane.top}–${narrow.pane.bottom} after resizing to 390`)
  await page.setViewportSize({ width: 1440, height: 900 })
  await page.waitForTimeout(400)
  const wide = await state(page)
  check(wide.panePos === 'relative' && wide.bodyPos === '', `lock did not release after resizing back to 1440 (pane ${wide.panePos}, body "${wide.bodyPos}")`)
  check(near(wide.compose.bottom, 888, 1), `desktop composer bottom ${wide.compose.bottom} after resizing back`)

  check(errors.length === 0, `console: ${errors.join(' | ')}`)
  report.push({ tag, panePos: base.panePos, bodyLocked: base.bodyPos === 'fixed', composeBottom: Math.round(base.compose.bottom), paneHeight: base.pane.height, paneHeightWithVvh600: withVvh.pane.height, panelHeight: Math.round(open.wrap.height), afterResize390: { panePos: narrow.panePos, body: narrow.bodyPos }, afterResize1440: { panePos: wide.panePos, body: wide.bodyPos }, errors: errors.length })
  await context.close()
}

await phone('light')
await phone('dark')
await desktop()

await browser.close()
console.log(JSON.stringify(report, null, 2))
if (failures.length) { console.error('FAILURES:\n' + failures.join('\n')); process.exit(1) }
console.log(`OK — screenshots in ${OUT}`)
