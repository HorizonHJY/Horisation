// Friend chat → iPhone safe-area lift check (390 light/dark + 1440).
// Mocked API; socket.io-client is replaced by tests/fake-socket-io.js via
// tests/vite.chatpill.config.js (same harness as chat-composer-ui-check.mjs).
//
// Headless Chromium has no notch, so env(safe-area-inset-bottom) resolves to
// its 0px fallback. The check drives the real inset through CDP
// `Emulation.setSafeAreaInsetsOverride` (bottom = 34px, the iPhone 13/14 home
// indicator) and proves it took with a probe element whose height IS the env()
// value. The stylesheet under test is the real one; no CSS is substituted.
//
//  390, inset 34px (iPhone):
//   - the open pane's computed padding-bottom is 8px (min(8px, 34px)), not 34;
//   - the composer's bottom edge sits 8px above the pane bottom; against the
//     same page with inset 0 it moved up by 8px (5–10 range), where the 1.0.24
//     rule — replayed here as an override for the "before" number — moved it 34;
//   - '+' panel open: the panel ends 8px above the pane bottom, the composer
//     moved up by exactly the panel height, nothing below the viewport;
//   - "↓ n new messages" pill: inside the message column, above the composer,
//     inside the viewport;
//   - no horizontal overflow, the page itself does not scroll.
//  390, inset 0px (Android / no notch): padding-bottom 0, composer at the pane
//   bottom — same as before this change.
//  1440, inset 34px: the pane's padding-bottom and the composer position equal
//   the inset-0 values; the rule lives inside the ≤1023px media query.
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

const IPHONE_INSET = 34
const WANT = 8 // clamp in index.css: min(8px, env(safe-area-inset-bottom))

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

// The 1.0.24 rule, replayed as an override only to measure the "before" lift.
const RULE_1_0_24 = '@media (max-width: 1023.98px) { .fr-shell.is-chat .fr-pane { padding-bottom: env(safe-area-inset-bottom, 0px) !important; } }'

const browser = await chromium.launch({ headless: true, executablePath: EXE })
const failures = []
const report = []
const near = (a, b, tol = 1.5) => Math.abs(a - b) <= tol

// One page per scenario: theme × width × inset × (real rule | 1.0.24 rule).
async function scenario({ theme, width, inset, replayOld = false, shots = false }) {
  const height = width === 390 ? 844 : 900
  const tag = `${theme}@${width} inset=${inset}${replayOld ? ' (1.0.24 rule)' : ''}`
  const check = (cond, msg) => { if (!cond) failures.push(`${tag}: ${msg}`) }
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
  }, theme)
  const cdp = await context.newCDPSession(page)
  await cdp.send('Emulation.setSafeAreaInsetsOverride', { insets: { top: 0, topMax: 0, left: 0, leftMax: 0, right: 0, rightMax: 0, bottom: inset, bottomMax: inset } })
  await page.goto(`${BASE}/friends`, { waitUntil: 'networkidle' })
  if (replayOld) await page.addStyleTag({ content: RULE_1_0_24 })
  await page.waitForSelector('.fr-conv', { timeout: 10_000 })
  await page.click('.fr-conv:has-text("Mia")')
  await page.waitForSelector('.fr-msgs .fr-msg', { timeout: 10_000 })
  await page.waitForTimeout(500)

  const state = () => page.evaluate(() => {
    const q = (s) => document.querySelector(s)
    const r = (n) => n ? n.getBoundingClientRect().toJSON() : null
    let probe = q('#hz-sab-probe')
    if (!probe) { probe = document.createElement('div'); probe.id = 'hz-sab-probe'; probe.style.cssText = 'position:fixed;left:-9999px;top:0;width:1px;height:env(safe-area-inset-bottom, 0px)'; document.body.appendChild(probe) }
    const pane = q('.fr-pane'), compose = q('.fr-compose'), wrap = q('.fr-plus-wrap'), msgs = q('.fr-msgs'), pill = q('.fr-newpill__btn')
    return {
      envBottom: probe.getBoundingClientRect().height,
      panePad: pane ? getComputedStyle(pane).paddingBottom : null,
      pane: r(pane), compose: r(compose), wrap: r(wrap), msgs: r(msgs), pill: r(pill),
      pillVisible: !!pill && pill.getClientRects().length > 0,
      gap: msgs ? Math.round(msgs.scrollHeight - msgs.scrollTop - msgs.clientHeight) : null,
      docW: document.documentElement.scrollWidth, clientW: document.documentElement.clientWidth,
      docH: document.documentElement.scrollHeight, clientH: document.documentElement.clientHeight,
    }
  })

  // ── closed ──────────────────────────────────────────────────────────────
  const closed = await state()
  check(near(closed.envBottom, inset, 0.5), `safe-area emulation did not take (env()=${closed.envBottom}, wanted ${inset})`)
  check(closed.docW <= closed.clientW, `page overflow ${closed.docW} > ${closed.clientW}`)
  if (width === 390) {
    const wantPad = replayOld ? inset : Math.min(WANT, inset)
    check(closed.panePad === `${wantPad}px`, `pane padding-bottom ${closed.panePad}, wanted ${wantPad}px`)
    check(near(closed.pane.bottom, height), `pane bottom ${closed.pane.bottom} vs viewport ${height}`)
    check(near(closed.compose.bottom, closed.pane.bottom - wantPad, 1), `composer bottom ${closed.compose.bottom} vs pane bottom ${closed.pane.bottom} − ${wantPad}`)
    check(closed.docH <= closed.clientH + 1, `page scrolls vertically (${closed.docH} > ${closed.clientH})`)
  }
  if (shots) await page.screenshot({ path: path.join(OUT, `chat-safearea-${theme}-${width}-closed.png`) })

  // ── '+' panel open ─────────────────────────────────────────────────────
  await page.click('.fr-compose__plus')
  await page.waitForTimeout(600)
  const open = await state()
  check(open.wrap.height > 60, `open panel height ${open.wrap.height}`)
  check(near(open.compose.top, closed.compose.top - open.wrap.height, 2), `composer did not move up by the panel height (${closed.compose.top} → ${open.compose.top}, panel ${open.wrap.height})`)
  check(near(open.wrap.top, open.compose.bottom, 1), `panel not directly below composer (${open.wrap.top} vs ${open.compose.bottom})`)
  check(near(open.wrap.bottom, closed.compose.bottom, 1), `panel bottom ${open.wrap.bottom} vs closed composer bottom ${closed.compose.bottom}`)
  check(open.wrap.bottom <= height + 0.5, `panel below the viewport (${open.wrap.bottom} > ${height})`)
  check(open.gap <= 2, `list not re-pinned to bottom after opening (gap ${open.gap})`)
  check(open.docW <= open.clientW, `page overflow with panel open ${open.docW} > ${open.clientW}`)
  if (shots) await page.screenshot({ path: path.join(OUT, `chat-safearea-${theme}-${width}-open.png`) })
  await page.click('.fr-compose__plus')
  await page.waitForTimeout(500)

  // ── new-message pill: scroll up, receive two lines ─────────────────────
  await page.evaluate(() => { const el = document.querySelector('.fr-msgs'); el.scrollTop = Math.round(el.scrollHeight * 0.3) })
  await page.waitForTimeout(250)
  for (const [id, text] of [[901, 'first unseen line'], [902, 'second unseen line']]) {
    await page.evaluate(([id, text, rk, ts]) => window.__hzFakeSocket.receive('chat_message', { id, sender: 'mia', room_key: rk, content: text, created_at: ts }), [id, text, room(ME, 'mia'), new Date().toISOString()])
    await page.waitForTimeout(200)
  }
  await page.waitForTimeout(300)
  const withPill = await state()
  check(withPill.pillVisible, 'new-message pill not shown after scrolling up')
  if (withPill.pill) {
    check(withPill.pill.bottom <= withPill.msgs.bottom + 0.5, `pill ${withPill.pill.bottom} leaves the message column ${withPill.msgs.bottom}`)
    check(withPill.pill.bottom <= withPill.compose.top + 0.5, `pill ${withPill.pill.bottom} overlaps the composer ${withPill.compose.top}`)
    check(withPill.pill.bottom <= height && withPill.pill.top >= 0, `pill outside the viewport (${withPill.pill.top}–${withPill.pill.bottom})`)
  }
  if (shots) await page.screenshot({ path: path.join(OUT, `chat-safearea-${theme}-${width}-pill.png`) })

  check(errors.length === 0, `console: ${errors.join(' | ')}`)
  const row = {
    tag, envBottom: closed.envBottom, panePad: closed.panePad,
    paneBottom: Math.round(closed.pane.bottom), composeBottom: Math.round(closed.compose.bottom),
    composeTopClosed: Math.round(closed.compose.top), composeTopOpen: Math.round(open.compose.top), panelHeight: Math.round(open.wrap.height), panelBottom: Math.round(open.wrap.bottom),
    pillBottom: withPill.pill ? Math.round(withPill.pill.bottom) : null, msgsBottom: Math.round(withPill.msgs.bottom),
    errors: errors.length,
  }
  report.push(row)
  await context.close()
  return row
}

for (const theme of ['light', 'dark']) {
  const ref = await scenario({ theme, width: 390, inset: 0 })                       // Android / no notch
  const old = await scenario({ theme, width: 390, inset: IPHONE_INSET, replayOld: true }) // 1.0.24 (before)
  const cur = await scenario({ theme, width: 390, inset: IPHONE_INSET, shots: true })  // this change (after)
  const liftOld = ref.composeBottom - old.composeBottom
  const liftNew = ref.composeBottom - cur.composeBottom
  if (liftOld !== IPHONE_INSET) failures.push(`${theme}@390: 1.0.24 replay lifted the composer ${liftOld}px, expected ${IPHONE_INSET}`)
  if (!(liftNew >= 5 && liftNew <= 10)) failures.push(`${theme}@390: composer lift ${liftNew}px is outside 5–10px`)
  if (liftNew !== WANT) failures.push(`${theme}@390: composer lift ${liftNew}px, expected ${WANT}`)
  report.push({ tag: `${theme}@390 lift vs inset 0`, before_1_0_24: liftOld, after: liftNew })
}
{
  const ref = await scenario({ theme: 'light', width: 1440, inset: 0 })
  const cur = await scenario({ theme: 'light', width: 1440, inset: IPHONE_INSET, shots: true })
  if (ref.panePad !== cur.panePad) failures.push(`light@1440: pane padding changed with inset (${ref.panePad} → ${cur.panePad})`)
  if (ref.composeBottom !== cur.composeBottom) failures.push(`light@1440: composer moved with inset (${ref.composeBottom} → ${cur.composeBottom})`)
  report.push({ tag: 'light@1440 desktop unchanged', panePad: cur.panePad, composeBottom: cur.composeBottom })
}

await browser.close()
console.log(JSON.stringify(report, null, 2))
if (failures.length) { console.error('FAILURES:\n' + failures.join('\n')); process.exit(1) }
console.log(`OK — screenshots in ${OUT}`)
