// Friend chat → '+' panel placement + chat surface check (390 + 1440, light + dark).
// Mocked API; socket.io-client is replaced by tests/fake-socket-io.js via
// tests/vite.chatpill.config.js (same harness as chat-new-pill-check.mjs).
//
//  Surface (problem 2)
//   - The message column's background differs from the page and from the
//     pane surface; partner bubble, own bubble and the day pill keep ≥4.5:1
//     text contrast in both themes; the column is visibly distinct from the
//     bubbles sitting on it.
//   - 390: the page title is gone, both layers of page padding are 0, the
//     pane spans the full width and runs from the topbar to the bottom of the
//     viewport, the page itself does not scroll, nothing widens the page.
//   - 1440: the title is still there, the two-pane shell is unchanged, the
//     page padding is the desktop value.
//  '+' panel (problem 1)
//   - .fr-plus-wrap is after .fr-compose in the DOM; closed it is 0px tall,
//     aria-hidden and inert (its buttons cannot take focus); the '+' says
//     aria-expanded=false.
//   - Opening: the composer moves UP by the panel's height, the panel sits
//     directly below the composer and ends at the pane's bottom edge, the
//     list stays pinned to its newest line, aria-expanded=true, inert gone,
//     a menu item can take focus. Mid-transition the menu's top edge rides
//     with the wrapper's top edge (content slides up with the composer).
//   - Closing returns the composer to where it was and the panel to 0.
//   - prefers-reduced-motion: the panel is at full height right away.
//
// Env: PLAYWRIGHT_MODULE, CHROME_PATH, TEST_URL (default :5190), SHOT_DIR
//   npx vite --config tests/vite.chatpill.config.js --host 127.0.0.1 --port 5190
import fs from 'node:fs/promises'
import path from 'node:path'
import { fileURLToPath } from 'node:url'

const PW = process.env.PLAYWRIGHT_MODULE
const EXE = process.env.CHROME_PATH
if (!PW || !EXE) { console.error('Set PLAYWRIGHT_MODULE and CHROME_PATH'); process.exit(2) }
const { chromium } = await import(PW)
const HERE = path.dirname(fileURLToPath(import.meta.url))
const BASE = process.env.TEST_URL || 'http://127.0.0.1:5190'
const OUT = process.env.SHOT_DIR || path.resolve(HERE, '../../Doc/fix-shots/20261209')
await fs.mkdir(OUT, { recursive: true })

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
// A card message (AI_TEAM rule): contact card in the middle of the history.
MIA[15] = line(115, 'mia', 'mia', '[sys:contact]' + JSON.stringify({ owner: 'mia', owner_name: 'Mia', scope: 'contact', fields: { phone: '+1 314 555 0100', wechat: 'mia_wx' } }), 325)
const CONVOS = [
  { username: 'mia', display_name: 'Mia', avatar_url: null, is_friend: true, unread: 0, last_sender: 'mia', last_content: 'mia line 29', last_at: at(255) },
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
}

const browser = await chromium.launch({ headless: true, executablePath: EXE })
const failures = []
const report = []
const near = (a, b, tol = 1.5) => Math.abs(a - b) <= tol

for (const theme of ['light', 'dark']) {
  for (const width of [390, 1440]) {
    const height = width === 390 ? 844 : 900
    const tag = `${theme}@${width}`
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
    await page.goto(`${BASE}/friends`, { waitUntil: 'networkidle' })
    await page.waitForSelector('.fr-conv', { timeout: 10_000 })
    await page.click('.fr-conv:has-text("Mia")')
    await page.waitForSelector('.fr-msgs .fr-msg--card', { timeout: 10_000 })
    await page.waitForTimeout(500)

    const state = () => page.evaluate(() => {
      const q = (s) => document.querySelector(s)
      const r = (n) => n ? n.getBoundingClientRect().toJSON() : null
      const bg = (n) => n ? getComputedStyle(n).backgroundColor : null
      const parse = (c) => { const m = c && c.match(/rgba?\(([^)]+)\)/); if (!m) return null; const p = m[1].split(',').map(Number); return p.length === 4 && p[3] === 0 ? null : p.slice(0, 3) }
      const lum = ([r, g, b]) => { const f = (v) => { v /= 255; return v <= 0.03928 ? v / 12.92 : Math.pow((v + 0.055) / 1.055, 2.4) }; return 0.2126 * f(r) + 0.7152 * f(g) + 0.0722 * f(b) }
      const ratio = (a, b) => { if (!a || !b) return null; const [l1, l2] = [lum(a), lum(b)].sort((x, y) => y - x); return +((l1 + 0.05) / (l2 + 0.05)).toFixed(2) }
      // walk up to the first opaque background behind a node
      const behind = (n) => { let e = n; while (e) { const c = parse(bg(e)); if (c) return c; e = e.parentElement } return parse(bg(document.body)) || [255, 255, 255] }
      const msgs = q('.fr-msgs'), pane = q('.fr-pane'), compose = q('.fr-compose'), wrap = q('.fr-plus-wrap'), menu = q('.fr-plus-menu')
      const plus = q('.fr-compose__plus'), head = q('.fr-page .page-head'), shell = q('.fr-shell'), pc = q('.page-content'), fp = q('.fr-page'), topbar = q('.topbar')
      const partner = q('.fr-msg:not(.is-me):not(.fr-msg--card)'), mine = q('.fr-msg.is-me:not(.fr-msg--card)'), day = q('.fr-day'), card = q('.fr-msg--card')
      const txt = (n) => n ? parse(getComputedStyle(n).color) : null
      const msgsBg = parse(bg(msgs)), pageBg = parse(bg(document.body)) || behind(document.body), paneBg = parse(bg(pane)) || behind(pane)
      return {
        cards: document.querySelectorAll('.fr-msg--card').length,
        order: compose && wrap ? (compose.compareDocumentPosition(wrap) & Node.DOCUMENT_POSITION_FOLLOWING ? 'compose-then-wrap' : 'wrap-then-compose') : null,
        msgs: r(msgs), pane: r(pane), compose: r(compose), wrap: r(wrap), menu: r(menu), shell: r(shell), head: r(head), topbar: r(topbar),
        headDisplay: head ? getComputedStyle(head).display : null,
        shellDisplay: shell ? getComputedStyle(shell).display : null,
        pcPad: pc ? getComputedStyle(pc).padding : null, fpPad: fp ? getComputedStyle(fp).padding : null,
        paneBorderTop: pane ? getComputedStyle(pane).borderTopWidth : null, paneRadius: pane ? getComputedStyle(pane).borderTopLeftRadius : null,
        scrollTop: Math.round(msgs.scrollTop), gap: Math.round(msgs.scrollHeight - msgs.scrollTop - msgs.clientHeight),
        expanded: plus?.getAttribute('aria-expanded'), inert: wrap?.hasAttribute('inert'), ariaHidden: wrap?.getAttribute('aria-hidden'),
        menuItems: document.querySelectorAll('.fr-plus-menu__item').length,
        menuOpacity: menu ? +getComputedStyle(menu).opacity : null,
        docW: document.documentElement.scrollWidth, clientW: document.documentElement.clientWidth,
        docH: document.documentElement.scrollHeight, clientH: document.documentElement.clientHeight,
        colors: {
          page: pageBg, pane: paneBg, msgs: msgsBg,
          partnerBg: partner ? behind(partner) : null, partnerText: txt(partner),
          mineBg: mine ? behind(mine) : null, mineText: txt(mine),
          dayBg: day ? behind(day) : null, dayText: txt(day),
          cardSmallText: card ? txt(card.querySelector('small')) : null,
        },
        contrast: {
          partner: partner ? ratio(txt(partner), behind(partner)) : null,
          mine: mine ? ratio(txt(mine), behind(mine)) : null,
          day: day ? ratio(txt(day), behind(day)) : null,
          cardTime: card ? ratio(txt(card.querySelector('small')), msgsBg) : null,
          msgsVsPage: ratio(msgsBg, pageBg), msgsVsPane: ratio(msgsBg, paneBg), msgsVsPartner: partner ? ratio(msgsBg, behind(partner)) : null,
        },
      }
    })

    // ── surface ──────────────────────────────────────────────────────────
    let s = await state()
    check(s.cards === 1, `card message not rendered (${s.cards})`)
    check(s.gap <= 2, `not at bottom on open (gap ${s.gap})`)
    check(s.colors.msgs && String(s.colors.msgs) !== String(s.colors.page), `message column bg ${s.colors.msgs} equals page bg ${s.colors.page}`)
    check(String(s.colors.msgs) !== String(s.colors.pane), `message column bg ${s.colors.msgs} equals pane bg ${s.colors.pane}`)
    check(s.contrast.msgsVsPartner >= 1.08, `partner bubble barely distinct from column (${s.contrast.msgsVsPartner})`)
    check(s.contrast.partner >= 4.5, `partner bubble text contrast ${s.contrast.partner}`)
    check(s.contrast.mine >= 4.5, `own bubble text contrast ${s.contrast.mine}`)
    check(s.contrast.day >= 4.5, `day pill text contrast ${s.contrast.day}`)
    check(s.contrast.cardTime >= 4.5, `card timestamp contrast on column ${s.contrast.cardTime}`)
    check(s.docW <= s.clientW, `page overflow ${s.docW} > ${s.clientW}`)
    if (width === 390) {
      check(s.headDisplay === 'none', `page title still shown (${s.headDisplay})`)
      check(s.pcPad === '0px' && s.fpPad === '0px', `page padding not collapsed (page-content ${s.pcPad}, fr-page ${s.fpPad})`)
      check(near(s.pane.left, 0) && near(s.pane.right, width), `pane not full width (${s.pane.left}–${s.pane.right})`)
      check(near(s.pane.top, s.topbar.bottom), `pane top ${s.pane.top} vs topbar bottom ${s.topbar.bottom}`)
      check(near(s.pane.bottom, height), `pane bottom ${s.pane.bottom} vs viewport ${height}`)
      check(s.docH <= s.clientH + 1, `page scrolls vertically (${s.docH} > ${s.clientH})`)
      check(s.paneRadius === '0px', `pane still rounded (${s.paneRadius})`)
      check(s.paneBorderTop === '1px', `pane top border ${s.paneBorderTop}`)
    } else {
      check(s.headDisplay === 'flex', `desktop title missing (${s.headDisplay})`)
      check(s.shellDisplay === 'grid', `desktop shell not two-pane (${s.shellDisplay})`)
      check(s.fpPad === '24px 0px', `desktop page padding changed (${s.fpPad})`)
      check(s.pane.left > s.shell.left + 300, `chat pane not beside the rail (${s.pane.left} vs ${s.shell.left})`)
    }

    // ── '+' panel: closed ─────────────────────────────────────────────────
    check(s.order === 'compose-then-wrap', `DOM order is ${s.order}`)
    check(s.wrap && s.wrap.height === 0, `closed panel height ${s.wrap?.height}`)
    check(s.expanded === 'false' && s.inert && s.ariaHidden === 'true', `closed state expanded=${s.expanded} inert=${s.inert} aria-hidden=${s.ariaHidden}`)
    check(s.menuItems === 4, `menu items ${s.menuItems}`)
    check(near(s.compose.bottom, s.pane.bottom - 1, 2), `composer not at pane bottom while closed (${s.compose.bottom} vs ${s.pane.bottom})`)
    const focusedClosed = await page.evaluate(() => { const b = document.querySelector('.fr-plus-menu__item'); b.focus(); return document.activeElement === b })
    check(!focusedClosed, 'inert menu item took focus while closed')
    const closed = s
    await page.screenshot({ path: path.join(OUT, `chat-ui-${theme}-${width}-closed.png`) })

    // ── '+' panel: mid-transition (content rides with the wrapper top) ───
    await page.click('.fr-compose__plus')
    await page.waitForTimeout(90)
    const mid = await state()
    const midPartial = mid.wrap.height > 0 && mid.wrap.height < closed.pane.height * 0.5
    if (midPartial) {
      check(near(mid.menu.top, mid.wrap.top, 2), `mid-transition: menu top ${mid.menu.top} not riding wrapper top ${mid.wrap.top}`)
      check(near(mid.wrap.top, mid.compose.bottom, 2), `mid-transition: panel not right under composer (${mid.wrap.top} vs ${mid.compose.bottom})`)
    }
    await page.waitForTimeout(500)

    // ── '+' panel: open ───────────────────────────────────────────────────
    s = await state()
    check(s.wrap.height > 60, `open panel height ${s.wrap.height}`)
    check(near(s.compose.top, closed.compose.top - s.wrap.height, 2), `composer did not move up by the panel height (${closed.compose.top} → ${s.compose.top}, panel ${s.wrap.height})`)
    check(near(s.wrap.top, s.compose.bottom, 1), `panel not directly below composer (${s.wrap.top} vs ${s.compose.bottom})`)
    check(near(s.wrap.bottom, s.pane.bottom - 1, 2), `panel not at pane bottom (${s.wrap.bottom} vs ${s.pane.bottom})`)
    check(near(s.msgs.bottom, s.compose.top, 1), `message column not ending at composer (${s.msgs.bottom} vs ${s.compose.top})`)
    check(near(s.msgs.height, closed.msgs.height - s.wrap.height, 2), `message column did not shrink by panel height (${closed.msgs.height} → ${s.msgs.height})`)
    check(s.gap <= 2, `list not re-pinned to bottom after opening (gap ${s.gap})`)
    check(s.expanded === 'true' && !s.inert && s.ariaHidden === 'false', `open state expanded=${s.expanded} inert=${s.inert} aria-hidden=${s.ariaHidden}`)
    check(s.menuOpacity === 1, `menu opacity ${s.menuOpacity}`)
    check(s.wrap.bottom <= height + 0.5, `panel below the viewport (${s.wrap.bottom} > ${height})`)
    const focusedOpen = await page.evaluate(() => { const b = document.querySelector('.fr-plus-menu__item'); b.focus(); return document.activeElement === b })
    check(focusedOpen, 'menu item cannot take focus while open')
    check(s.docW <= s.clientW, `page overflow with panel open ${s.docW} > ${s.clientW}`)
    const open = s
    await page.screenshot({ path: path.join(OUT, `chat-ui-${theme}-${width}-open.png`) })

    // ── close ─────────────────────────────────────────────────────────────
    await page.click('.fr-compose__plus')
    await page.waitForTimeout(500)
    s = await state()
    check(s.wrap.height === 0, `panel did not close (${s.wrap.height})`)
    check(near(s.compose.top, closed.compose.top, 1), `composer did not return (${s.compose.top} vs ${closed.compose.top})`)
    check(s.expanded === 'false' && s.inert, `closed again: expanded=${s.expanded} inert=${s.inert}`)

    // ── reduced motion: no transition ─────────────────────────────────────
    await page.emulateMedia({ reducedMotion: 'reduce' })
    await page.click('.fr-compose__plus')
    await page.waitForTimeout(30)
    s = await state()
    check(near(s.wrap.height, open.wrap.height, 1), `reduced motion: panel not at full height at once (${s.wrap.height} vs ${open.wrap.height})`)
    check(s.menuOpacity === 1, `reduced motion: menu opacity ${s.menuOpacity}`)
    await page.click('.fr-compose__plus')
    await page.waitForTimeout(30)
    s = await state()
    check(s.wrap.height === 0, `reduced motion: panel not closed at once (${s.wrap.height})`)
    await page.emulateMedia({ reducedMotion: 'no-preference' })

    check(errors.length === 0, `console: ${errors.join(' | ')}`)
    report.push({
      tag, colors: closed.colors, contrast: closed.contrast,
      pane: { top: Math.round(closed.pane.top), bottom: Math.round(closed.pane.bottom), left: Math.round(closed.pane.left), right: Math.round(closed.pane.right) },
      composeTopClosed: Math.round(closed.compose.top), composeTopOpen: Math.round(open.compose.top), panelHeight: Math.round(open.wrap.height),
      msgsHeightClosed: Math.round(closed.msgs.height), msgsHeightOpen: Math.round(open.msgs.height),
      midTransition: midPartial ? { wrapH: Math.round(mid.wrap.height), menuTop: Math.round(mid.menu.top), wrapTop: Math.round(mid.wrap.top) } : 'not sampled',
      errors: errors.length,
    })
    await context.close()
  }
}

await browser.close()
console.log(JSON.stringify(report, null, 2))
if (failures.length) { console.error('FAILURES:\n' + failures.join('\n')); process.exit(1) }
console.log(`OK — screenshots in ${OUT}`)
