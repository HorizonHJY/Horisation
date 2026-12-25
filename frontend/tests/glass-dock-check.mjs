// The phone's glass dock (components/GlassDock.jsx) and the Trade / Social
// split, in a real browser. Mocked API, no Flask.
//
//   PLAYWRIGHT_MODULE=/abs/playwright-core/index.mjs CHROME_PATH=/abs/chrome \
//   node tests/glass-dock-check.mjs
//
// SHOT_DIR=<dir>    where the screenshots go (default: a temp dir).
// ONLY=ink,dragging  run just those parts (the function names below).
// VERBOSE=1 prints every check, not only the failed ones.
// Exit 1 when a check fails. Everything on a phone runs for both layouts
// (ring = A, row = B; lib/dockLayout.js) through the dev-only switch:
// - 390: every group shows its bar with every page, the current one marked,
//   named and larger, inside the viewport, no label outside its pill, tap
//   targets of 44 px, the page's last block clear of the bar;
// - ring: the current page is in the middle; a drag turns the loop, opens
//   nothing and rests on a whole slot; row: places never move, six or more
//   pages scroll and the current one is brought to the middle;
// - ink on black, white, coloured and patterned backgrounds, from the pixels
//   the browser drew: names 4.5:1, icons 3:1, both themes;
// - 1440: no bar; the sidebar lists Trade and Social;
// - Home: no bar; roles and guests get the pages their menu has;
// - the bar leaves for the drawer, a focused text field, the Market batch
//   bar and an open chat, and comes back;
// - solid under prefers-contrast: more; no glide under reduced motion.
import fs from 'node:fs/promises'
import os from 'node:os'
import path from 'node:path'
import en from '../src/i18n/en.js'
import zh from '../src/i18n/zh.js'
import { ME, USER, collectErrors, ensureServer, json, launchBrowser, loadPlaywright, mockApi, printTable, quietInit, sleep } from './smoke-lib.mjs'

const OUT = process.env.SHOT_DIR || path.join(os.tmpdir(), 'hz-glass-dock-shots')
await fs.mkdir(OUT, { recursive: true })
const DICT = { en, zh }

const LAYOUTS = ['ring', 'row']

// group -> the page to stand on, and what the bar must offer there
const GROUPS = [
  { key: 'trade',   path: '/market',            bar: ['/market', '/tasks', '/sublets', '/fx'], active: 0 },
  { key: 'social',  path: '/feedback',          bar: ['/friends', '/groups', '/feedback', '/places'], active: 2 },
  { key: 'fun',     path: '/bazi',              bar: ['/tarot', '/bazi', '/mbti', '/pet', '/farm'], active: 1 },
  { key: 'game',    path: '/fun/truth-or-dare', bar: ['/fun/gomoku-online', '/fun/truth-or-dare', '/fun/undercover', '/fun/cheese-thief'], active: 1 },
  { key: 'toolkit', path: '/hormemo',           bar: ['/hormemo', '/travel', '/bill-split'], active: 0 },
]

// ── fixtures: enough on the page for the glass to have something behind it ──
const SCANS = ['m10', 's09', 'c06', 'm18', 'w03', 'm16', 'p10', 'm09', 'c10', 's08', 'm00', 'w06']
const N = [...Array(12).keys()]
const at = (minAgo) => new Date(Date.now() - minAgo * 60_000).toISOString()
const MIA = N.map(i => ({ id: 100 + i, sender: i % 3 ? 'mia' : ME, room_key: [ME, 'mia'].sort().join(':'), content: `line ${i}`, created_at: at(200 - i * 5) }))
async function seed(context) {
  const listings = N.map(i => ({
    id: `l${i}`, title: ['Desk lamp', 'IKEA desk 120×60', 'Rice cooker', 'Winter coat, size M'][i % 4], price: 12 + i * 7, category: 'furniture',
    status: 'active', seller_username: 'mia', seller_display: 'Mia', images: [{ id: i, url: `/tarot/${SCANS[i]}.jpg` }],
    created_at: '2026-12-01T00:00:00', updated_at: '2026-12-01T00:00:00', pickup_available: true, delivery_available: i % 2 === 0,
    condition: i % 3 ? 'used' : 'new', description: '', view_count: 3,
  }))
  await context.route('**/api/market/listings*', json({ ok: true, listings, total: listings.length, has_more: false }))
  await context.route('**/api/market/categories', json({ ok: true, categories: [{ slug: 'furniture', label: 'Furniture', label_zh: '家具', icon: 'fa-couch', order: 1, active: true }] }))
  const messages = N.slice(0, 5).map(i => ({
    id: i + 1, username: 'mia', display_name: 'Mia', avatar_url: null, content: ['Anyone driving to the airport Friday?', 'Hot pot this weekend, who is in?', 'Lost a blue umbrella near the library.', 'Selling two concert tickets.', 'Thanks for the ride yesterday!'][i],
    created_at: at(30 + i * 90), like_count: i, liked: false, reply_count: 0, top_replies: [], color_key: ['default', 'green', 'yellow', 'pink', 'blue'][i], is_anonymous: false, is_mine: false,
  }))
  await context.route('**/api/feedback/messages*', json({ ok: true, messages, total: messages.length, page: 1, pages: 1, colors: [], can_color: false, anon_left: 3 }))
  await context.route('**/api/friends/conversations', json({ ok: true, conversations: [{ username: 'mia', display_name: 'Mia', avatar_url: null, is_friend: true, unread: 2, last_sender: 'mia', last_content: 'line 11', last_at: at(145) }] }))
  await context.route('**/api/friends/notifications', json({ ok: true, unread: { total: 2, by_friend: { mia: 2 } }, friend_requests: [], contact_requests: [] }))
  await context.route('**/api/friends/list', json({ ok: true, friends: [{ username: 'mia', display_name: 'Mia', avatar_url: null, contact_access: false }] }))
  await context.route('**/api/friends/mia/history*', json({ ok: true, messages: MIA, has_more: false }))
}

const { chromium } = await loadPlaywright()
const server = await ensureServer()
const browser = await launchBrowser(chromium)
const rows = []
let failed = false
const check = (name, ok, detail = '') => { rows.push({ check: name, result: ok ? 'PASS' : 'FAIL', detail }); if (!ok) failed = true }

async function open(context, route, { lang = 'en', theme = 'light', layout = 'row', init } = {}) {
  const page = await context.newPage()
  page.__errors = collectErrors(page)
  await quietInit(page, lang, theme)
  await page.addInitScript(l => localStorage.setItem('archbay.dev.dock', l), layout)
  if (init) await page.addInitScript(init)
  await page.goto(server.base + route, { waitUntil: 'load' })
  await page.locator('.page-content').waitFor()
  await page.waitForLoadState('networkidle', { timeout: 8000 }).catch(() => {})
  await sleep(700)
  // a cold dev server can still be playing the bar's entrance
  await page.waitForFunction(() => { const el = document.querySelector('.glass-dock'); return !el || el.getAnimations({ subtree: true }).every(a => a.playState !== 'running') })
  await sleep(150)
  return page
}
const dockState = (page) => page.evaluate(() => {
  const el = document.querySelector('.glass-dock')
  if (!el) return null
  const cs = getComputedStyle(el), r = el.getBoundingClientRect()
  const pc = document.querySelector('.page-content')
  const last = [...pc.children].filter(c => c.getBoundingClientRect().height > 0).pop()
  const links = [...el.querySelectorAll('a:not(.is-twin)')]
  const active = links.findIndex(a => a.getAttribute('aria-current') === 'page')
  const label = links[active]?.querySelector('.glass-dock__label'), lr = label?.getBoundingClientRect(), ar = links[active]?.getBoundingClientRect()
  const icons = links.map(a => a.querySelector('svg').getBoundingClientRect().width)
  return {
    layout: el.dataset.layout,
    hrefs: links.map(a => a.getAttribute('href')),
    names: links.map(a => a.getAttribute('aria-label')),
    active, icons,
    named: links.map((a, i) => Number(getComputedStyle(a.querySelector('.glass-dock__label')).opacity) > 0.9 ? i : -1).filter(i => i >= 0),
    // the pill reaches 7 px past its slot; its corners take about 6 px off a line at the label's height
    label: label && { text: label.textContent, w: lr.width, room: ar.width + 14 - 12, lineH: lr.height, fontPx: parseFloat(getComputedStyle(label).fontSize) },
    slots: links.map(a => { const b = a.getBoundingClientRect(); return { x: b.left + b.width / 2, w: b.width, h: b.height } }),
    drawn: [...el.querySelectorAll('a')].filter(a => getComputedStyle(a).visibility === 'visible').map(a => { const b = a.getBoundingClientRect(); return Math.round(b.left + b.width / 2) }).filter(x => x > r.left && x < r.right).sort((a, b) => a - b),
    away: el.classList.contains('is-away'), visible: cs.visibility === 'visible' && cs.display !== 'none' && Number(cs.opacity) > 0.99,
    rect: { left: r.left, right: r.right, top: r.top, bottom: r.bottom, w: r.width, h: r.height },
    blur: cs.backdropFilter || cs.webkitBackdropFilter || '', transition: cs.transitionDuration,
    vw: innerWidth, vh: innerHeight,
    // where the last block's content ends: its own bottom padding is empty space (Tarot and BaZi carry the spacer there)
    lastBottom: last ? last.getBoundingClientRect().bottom - parseFloat(getComputedStyle(last).paddingBottom) : null,
    // px of document left below the last block: 0 when its surface runs to the very end (Tarot, BaZi)
    pageEndGap: last ? Math.round(document.documentElement.scrollHeight - (last.getBoundingClientRect().bottom + scrollY)) : null,
    bodyClass: document.body.className,
  }
})
const middle = (d) => Math.abs(d.slots[d.active].x - d.vw / 2)
const settle = () => sleep(650)

// ── 1. every group on a phone, both layouts and themes ─────────────────────
async function groups(theme, layout) {
  const context = await browser.newContext({ viewport: { width: 390, height: 844 }, deviceScaleFactor: 2 })
  await mockApi(context); await seed(context)
  for (const g of GROUPS) for (const lang of theme === 'light' ? ['zh', 'en'] : ['zh']) {
    const tag = `${layout} ${g.key} ${theme} ${lang}`
    const page = await open(context, g.path, { theme, lang, layout })
    const d = await dockState(page)
    check(`${tag}: every page of the group`, !!d && d.layout === layout && d.hrefs.join() === g.bar.join(), d ? d.hrefs.join(' ') : 'no bar')
    if (d) {
      check(`${tag}: current page marked, and the only one with a name`, d.active === g.active && d.named.join() === String(g.active), `active=${d.active} named=${d.named}`)
      check(`${tag}: current icon larger`, d.icons.every((w, i) => i === d.active ? w > 25 : w < 21), d.icons.map(w => w.toFixed(1)).join(' '))
      check(`${tag}: every icon has a name`, d.names.every(Boolean), d.names.join(' / '))
      check(`${tag}: inside the screen`, d.visible && d.rect.left >= 8 && d.rect.right <= d.vw - 8 && d.rect.bottom <= d.vh - 8 && Math.abs((d.rect.left + d.rect.right) / 2 - d.vw / 2) < 1, JSON.stringify(d.rect))
      check(`${tag}: name fits its pill, descenders too`, d.label.w <= d.label.room && d.label.lineH >= d.label.fontPx * 1.3, `${d.label.text} ${d.label.w.toFixed(1)} of ${d.label.room.toFixed(1)}`)
      check(`${tag}: tap targets`, d.slots.every(x => x.w >= 44 && x.h >= 44), `${Math.round(d.slots[0].w)}x${Math.round(d.slots[0].h)}`)
      check(`${tag}: glass`, /blur\(/.test(d.blur), d.blur)
      if (layout === 'ring') {
        check(`${tag}: current page in the middle`, middle(d) < 1, `off by ${middle(d).toFixed(1)}`)
        check(`${tag}: no empty slot`, d.drawn.length === (g.bar.length <= 3 ? 3 : 5), d.drawn.join(' '))
      }
      await page.screenshot({ path: path.join(OUT, `${layout}-${g.key}-390-${theme}-${lang}.png`) })
      await page.evaluate(() => window.scrollTo(0, document.documentElement.scrollHeight)); await sleep(250)
      const b = await dockState(page)
      check(`${tag}: last block clear of the bar`, b.lastBottom === null || b.lastBottom <= b.rect.top + 0.5, `last=${Math.round(b.lastBottom)} barTop=${Math.round(b.rect.top)}`)
      if (g.key === 'fun') check(`${tag}: BaZi's paper runs under the bar`, b.pageEndGap <= 0, `gap=${b.pageEndGap}`)
    }
    const e = page.__errors
    check(`${tag}: no errors`, e.pageerrors.length + e.consoleErrors.length === 0, [...e.pageerrors, ...e.consoleErrors].join(' | ').slice(0, 200))
    await page.close()
  }
  await context.close()
}

// ── 2. desktop: no bar, the menu has the groups ────────────────────────────
async function desktop(theme) {
  const context = await browser.newContext({ viewport: { width: 1440, height: 900 } })
  await mockApi(context); await seed(context)
  for (const g of GROUPS) {
    const tag = `${g.key} 1440 ${theme}`
    const page = await open(context, g.path, { theme, lang: 'zh',
      init: () => { localStorage.setItem('archbay.nav', 'open'); localStorage.setItem('archbay.nav.collapsed', '[]') } })
    check(`${tag}: no bar on a desktop`, await dockState(page) === null)
    const titles = await page.locator('.sidebar .nav-title__text').allTextContents()
    check(`${tag}: menu has Trade and Social`, titles.includes(zh.nav.trade) && titles.includes(zh.nav.social), titles.join(' / '))
    const e = page.__errors
    check(`${tag}: no errors`, e.pageerrors.length + e.consoleErrors.length === 0, [...e.pageerrors, ...e.consoleErrors].join(' | ').slice(0, 200))
    if (g.key === 'trade') await page.screenshot({ path: path.join(OUT, `desktop-1440-${theme}.png`) })
    await page.close()
  }
  await context.close()
}

// ── 3. switching, on real pages ────────────────────────────────────────────
async function switching(layout) {
  const context = await browser.newContext({ viewport: { width: 390, height: 844 }, deviceScaleFactor: 2 })
  await mockApi(context); await seed(context)
  const page = await open(context, '/market', { layout })
  const a = await dockState(page)
  await page.evaluate(() => { document.querySelector('.glass-dock').__sameBar = true })
  for (const [i, href] of [[1, '/tasks'], [3, '/fx'], [0, '/market']]) {
    await page.locator(`.glass-dock a[href="${href}"]:not(.is-twin)`).click(); await settle()
    const b = await dockState(page)
    check(`${layout} tap ${href}: page switched and marked`, new URL(page.url()).pathname === href && b.active === i, page.url())
    if (layout === 'ring') check(`${layout} tap ${href}: brought to the middle`, middle(b) < 1, `off by ${middle(b).toFixed(1)}`)
    else check(`${layout} tap ${href}: no place moved`, b.slots.every((x, k) => Math.abs(x.x - a.slots[k].x) < 0.5), '')
  }
  check(`${layout}: same bar element kept (no remount)`, await page.evaluate(() => document.querySelector('.glass-dock')?.__sameBar === true))
  if (layout === 'ring') {
    await page.locator('.glass-dock a.is-twin[href="/sublets"]').click(); await settle()
    check('ring: the second picture of a page opens it too', new URL(page.url()).pathname === '/sublets')
    await page.locator('.glass-dock a[href="/fx"]:not(.is-twin)').focus(); await page.keyboard.press('Enter'); await settle()
    check('ring: keyboard opens a page', new URL(page.url()).pathname === '/fx')
  }
  await page.close()

  let p = await open(context, '/places', { layout }); let d = await dockState(p)
  check(`${layout} Places: on the bar and marked`, d?.active === 3); await p.close()
  p = await open(context, '/home', { layout }); d = await dockState(p)
  check(`${layout} Home: no bar`, d === null && !(await p.evaluate(() => document.body.classList.contains('has-dock')))); await p.close()
  p = await open(context, '/feedback', { layout })
  check(`${layout}: Friends carries the unread number`, await p.locator('.glass-dock a[href="/friends"]:not(.is-twin) .glass-dock__count').count() === 1); await p.close()
  await context.close()
}

// ── 4. dragging, on the dev preview (made-up pages) ────────────────────────
async function dragging() {
  const context = await browser.newContext({ viewport: { width: 390, height: 844 }, deviceScaleFactor: 2, hasTouch: true })
  await mockApi(context); await seed(context)
  const page = await open(context, '/dev/dock-preview', { layout: 'ring' })
  const cdp = await context.newCDPSession(page)
  const count = (n) => page.getByRole('button', { name: String(n), exact: true }).click()
  const swipe = async (dx, { dy = 0, steps = 12, hold = 120 } = {}) => {
    const at = (k) => [{ x: 195 + dx * k / steps, y: 800 + dy * k / steps }]
    await cdp.send('Input.dispatchTouchEvent', { type: 'touchStart', touchPoints: at(0) })
    for (let k = 1; k <= steps; k++) { await cdp.send('Input.dispatchTouchEvent', { type: 'touchMove', touchPoints: at(k) }); await sleep(16) }
    await sleep(hold)
    await cdp.send('Input.dispatchTouchEvent', { type: 'touchEnd', touchPoints: [] })
    await sleep(700)
  }
  for (const n of [5, 7]) {
    await count(n); await settle()
    await page.locator('.glass-dock a:not(.is-twin)').nth(0).click(); await settle()
    const slot = (await dockState(page)).slots[0].w
    await swipe(-1.8 * slot)
    let d = await dockState(page)
    check(`ring ${n}: a drag opens nothing`, d.active === 0 && new URL(page.url()).pathname === '/dev/dock-preview', `active=${d.active}`)
    check(`ring ${n}: it rests on a whole slot, two along`, Math.abs(d.slots[2].x - 195) < 1, `page 3 at ${d.slots[2].x.toFixed(1)}`)
    check(`ring ${n}: every slot is filled`, d.drawn.length >= 5, d.drawn.join(' '))
    await page.touchscreen.tap(195, 800); await settle()
    d = await dockState(page)
    check(`ring ${n}: then a tap opens the page in the middle`, d.active === 2 && middle(d) < 1, `active=${d.active}`)
    await swipe(slot); await page.locator('.glass-dock a.is-active:not(.is-twin)').click(); await settle()
    check(`ring ${n}: tapping the current page brings it back`, middle(await dockState(page)) < 1)
  }
  // seven pages, five slots: Tab reaches the hidden ones and turns them in
  const reached = []
  await page.locator('.glass-dock a:not(.is-twin)').nth(0).focus()
  for (let i = 0; i < 7; i++) {
    await sleep(500)
    reached.push(await page.evaluate(() => { const r = document.activeElement.getBoundingClientRect(), b = document.querySelector('.glass-dock').getBoundingClientRect(); return !!document.activeElement.closest('.glass-dock') && r.left >= b.left && r.right <= b.right }))
    if (i < 6) await page.keyboard.press('Tab')
  }
  check('ring 7: every page is in view when Tab reaches it', reached.every(Boolean), reached.join(' '))
  await page.mouse.move(195, 800); await page.mouse.down(); await page.mouse.move(100, 800, { steps: 8 }); await page.mouse.up(); await sleep(700)
  check('ring: a mouse drag opens nothing either', (await dockState(page)).active === 2)

  await page.getByRole('button', { name: 'B · row' }).click()
  for (const n of [6, 7]) {
    await count(n); await settle()
    await page.locator('.glass-dock a').nth(3).click(); await settle()
    let d = await dockState(page)
    check(`row ${n}: current page scrolled to the middle`, middle(d) < 2 || n === 6, `off by ${middle(d).toFixed(1)}`)
    const before = d.slots[0].x
    await swipe(120); d = await dockState(page)
    check(`row ${n}: a swipe scrolls and opens nothing`, d.active === 3 && d.slots[0].x > before + 20, `${before.toFixed(0)} -> ${d.slots[0].x.toFixed(0)}`)
    await swipe(-300); d = await dockState(page)
    check(`row ${n}: the last page can be reached`, d.slots[n - 1].x + d.slots[n - 1].w / 2 <= d.rect.right + 1, '')
  }
  // the narrowest phone
  await page.setViewportSize({ width: 320, height: 640 })
  for (const l of ['A · ring', 'B · row']) for (const n of [2, 5, 7]) {
    await page.getByRole('button', { name: l }).click(); await count(n); await settle()
    const d = await dockState(page)
    check(`320 px, ${l}, ${n}: tap targets`, d.slots.every(x => x.w >= 44 && x.h >= 44) && d.rect.left >= 8, `${d.slots[0].w.toFixed(1)}`)
  }
  const e = page.__errors
  check('preview: no errors', e.pageerrors.length + e.consoleErrors.length === 0, [...e.pageerrors, ...e.consoleErrors].join(' | ').slice(0, 300))
  await context.close()
}

// ── 5. ink against what the browser really drew behind it ──────────────────
const BEHIND = {
  black: 'black', white: 'white', paper: '#f5efe2', yellow: '#ffe000', red: '#d00000', blue: '#0020d0', green: '#0a7a20',
  photo: 'url(/tarot/m16.jpg) 50% 88% / 390px', 'light photo': 'url(/tarot/m19.jpg) 50% 60% / 390px',
  stripes: 'repeating-linear-gradient(90deg, black 0 24px, white 24px 48px)',
}
async function ink(theme, layout) {
  const context = await browser.newContext({ viewport: { width: 390, height: 844 }, deviceScaleFactor: 1 })
  await mockApi(context); await seed(context)
  const page = await open(context, '/tarot', { theme, layout, lang: 'zh' })
  await page.evaluate(() => {
    const el = document.createElement('div'); el.id = 'behind'
    el.style.cssText = 'position:fixed;inset:0;z-index:89'
    document.body.append(el)
    // the glyphs go, everything they stand on stays
    const st = document.createElement('style'); st.textContent = '.glass-dock__icon, .glass-dock__label { visibility: hidden !important }'
    document.head.append(st)
  })
  for (const [name, bg] of Object.entries(BEHIND)) {
    await page.evaluate(bg => { document.getElementById('behind').style.background = bg }, bg)
    await sleep(120)
    const png = (await page.screenshot()).toString('base64')
    const r = await page.evaluate(async (png) => {
      const img = new Image(); img.src = 'data:image/png;base64,' + png; await img.decode()
      const c = document.createElement('canvas'); c.width = img.width; c.height = img.height
      const g = c.getContext('2d', { willReadFrequently: true }); g.drawImage(img, 0, 0)
      const lin = v => { v /= 255; return v <= 0.04045 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4 }
      const lum = (r, g, b) => 0.2126 * lin(r) + 0.7152 * lin(g) + 0.0722 * lin(b)
      const worst = (el, color) => {
        const b = el.getBoundingClientRect(), ink = lum(...color.match(/[\d.]+/g).map(Number))
        const px = g.getImageData(Math.floor(b.left), Math.floor(b.top), Math.ceil(b.width), Math.ceil(b.height)).data
        let min = 99
        for (let i = 0; i < px.length; i += 4) { const l = lum(px[i], px[i + 1], px[i + 2]); min = Math.min(min, (Math.max(l, ink) + 0.05) / (Math.min(l, ink) + 0.05)) }
        return min
      }
      const links = [...document.querySelectorAll('.glass-dock a:not(.is-twin)')], act = links.find(a => a.getAttribute('aria-current'))
      return {
        name: worst(act.querySelector('.glass-dock__label'), getComputedStyle(act).color),
        icon: Math.min(...links.map(a => worst(a.querySelector('svg'), getComputedStyle(a).color))),
      }
    }, png)
    check(`ink on ${name}, ${theme}, ${layout}`, r.name >= 4.5 && r.icon >= 3, `name ${r.name.toFixed(2)} icon ${r.icon.toFixed(2)}`)
  }
  await context.close()
}

// ── 6. menu, stepping aside, roles ─────────────────────────────────────────
async function menus() {
  const context = await browser.newContext({ viewport: { width: 390, height: 844 }, deviceScaleFactor: 2 })
  await mockApi(context); await seed(context)
  // the menu on a phone, both languages
  for (const lang of ['zh', 'en']) {
    const page = await open(context, '/market', { lang, init: () => localStorage.setItem('archbay.nav.collapsed', '[]') })
    await page.getByRole('button', { name: DICT[lang].shell.openMenu }).click()
    await page.locator('.sidebar.sidebar-open').waitFor(); await sleep(450)
    const items = await page.locator('.sidebar .nav-item').evaluateAll(els => els.map(el => ({
      text: el.textContent.trim(), section: el.closest('.nav-section')?.querySelector('.nav-title__text')?.textContent.trim() || '' })))
    const under = (title) => items.filter(i => i.section === title).map(i => i.text)
    const n = DICT[lang].nav
    check(`menu ${lang}: Trade group`, under(n.trade).join() === [n.market, n.tasks, n.sublets, n.fx].join(), under(n.trade).join(' / '))
    check(`menu ${lang}: Social group`, under(n.social).map(s => s.replace(/\d+$/, '')).join() === [n.friends, n.groups, n.messageBoard, n.places].join(), under(n.social).join(' / '))
    const behind = await dockState(page)
    check(`menu ${lang}: bar steps aside for the drawer, page keeps its spacer`, !!behind && behind.away && !behind.visible && behind.bodyClass.includes('has-dock') && !behind.bodyClass.includes('dock-up'), behind ? behind.bodyClass : 'unmounted')
    await page.screenshot({ path: path.join(OUT, `menu-390-${lang}.png`) })
    await page.close()
  }
  await context.close()
}
async function asides(layout) {
  const context = await browser.newContext({ viewport: { width: 390, height: 844 }, deviceScaleFactor: 2 })
  await mockApi(context); await seed(context)
  // stepping aside, and coming back
  {
    const page = await open(context, '/market', { layout })
    const input = page.locator('.page-content input[type="search"], .page-content input[type="text"]').first()
    if (await input.count()) {
      await input.focus(); await settle()
      let d = await dockState(page)
      check(`${layout} typing: bar steps aside`, d.away && !d.visible && !d.bodyClass.includes('dock-up') && d.bodyClass.includes('has-dock'), d.bodyClass)
      check(`${layout} typing: bar is inert`, await page.evaluate(() => document.querySelector('.glass-dock').hasAttribute('inert')))
      await input.blur(); await settle()
      d = await dockState(page)
      check(`${layout} typing done: bar is back`, !d.away && d.visible && d.bodyClass.includes('dock-up'))
    } else check(`${layout} typing: a text field to focus on /market`, false, 'none found')
    await page.evaluate(() => { const b = document.createElement('div'); b.className = 'market-bulk-bar'; b.id = 'probe'; document.querySelector('.page-content').append(b) }); await settle()
    check(`${layout} batch bar: bar steps aside`, (await dockState(page)).away)
    await page.evaluate(() => document.getElementById('probe').remove()); await settle()
    check(`${layout} batch bar gone: bar is back`, (await dockState(page)).visible)
    await page.evaluate(() => { const b = document.createElement('div'); b.className = 'gr-chat__input'; b.id = 'probe'; document.querySelector('.page-content').append(b) }); await settle()
    check(`${layout} group chat input: bar steps aside`, (await dockState(page)).away)
    await page.evaluate(() => document.getElementById('probe').remove()); await settle()
    // things pinned to the bottom ride above the bar
    const lifted = await page.evaluate(() => {
      const top = document.querySelector('.glass-dock').getBoundingClientRect().top
      const host = document.querySelector('.page-content')
      const wrap = document.createElement('div'); wrap.className = 'fb-page'; host.append(wrap)
      const out = {}
      for (const [name, cls, parent] of [['app toast', 'app-toast', host], ['game toast', 'tod-toast', host], ['pet toast', 'pet-toast', host], ['board undo bar', 'position-fixed bottom-0 mb-4', wrap]]) {
        const el = document.createElement('div'); el.className = cls; el.textContent = 'x'; parent.append(el)
        const r = el.getBoundingClientRect(); out[name] = Math.round(top - r.bottom); el.remove()
      }
      wrap.remove(); return out
    })
    for (const [name, gap] of Object.entries(lifted)) check(`${layout} ${name}: above the bar`, gap >= 0, `gap=${gap}`)
    await page.close()
  }
  {
    const page = await open(context, '/friends', { layout })
    check(`${layout} Friends list: bar shown`, (await dockState(page))?.visible === true)
    await page.getByText('Mia').first().click()
    await page.locator('.fr-page.is-chat').waitFor({ state: 'attached' }); await settle()
    const d = await dockState(page)
    check(`${layout} open chat: bar steps aside`, !!d && d.away && !d.visible)
    const compose = await page.locator('.fr-compose').boundingBox()
    check(`${layout} open chat: composer at the bottom, nothing over it`, !!compose && compose.y + compose.height >= 844 - 1, compose ? `bottom=${Math.round(compose.y + compose.height)}` : '')
    await page.screenshot({ path: path.join(OUT, 'chat-390-light.png') })
    await page.close()
  }
  await context.close()
}
async function roles() {
  for (const [name, role, loggedIn, route, want] of [
    ['role user: three games', 'user', true, '/fun/undercover', '/fun/truth-or-dare,/fun/undercover,/fun/cheese-thief'],
    ['role user: two tools', 'user', true, '/travel', '/hormemo,/travel'],
    ['role user: no Pet, no Farm', 'user', true, '/tarot', '/tarot,/bazi,/mbti'],
    ['guest on the board: no bar', null, false, '/feedback', null],
    ['guest on Market: four pages', null, false, '/market', '/market,/tasks,/sublets,/fx'],
  ]) for (const layout of LAYOUTS) {
    const ctx = await browser.newContext({ viewport: { width: 390, height: 844 } })
    await mockApi(ctx, { loggedIn, user: { ...USER, role: role || 'user', role_info: { name: role, permissions: [] } } }); await seed(ctx)
    const page = await open(ctx, route, { layout, init: loggedIn ? undefined : () => localStorage.setItem('archbay.guest', '1') })
    const d = await dockState(page)
    check(`${layout} ${name}`, want === null ? d === null : !!d && d.hrefs.join() === want && new URL(page.url()).pathname === route, d ? d.hrefs.join(' ') : `no bar (${new URL(page.url()).pathname})`)
    if (route === '/travel') await page.screenshot({ path: path.join(OUT, `${layout}-two-390.png`) })
    await ctx.close()
  }
}

// ── 7. fallbacks ───────────────────────────────────────────────────────────
async function fallback(theme, layout) {
  const ctx = await browser.newContext({ viewport: { width: 390, height: 844 }, deviceScaleFactor: 2, reducedMotion: 'reduce', contrast: 'more' })
  await mockApi(ctx); await seed(ctx)
  const page = await open(ctx, '/market', { theme, layout })
  const tag = `fallback ${theme} ${layout}`
  const d = await dockState(page)
  const solid = await page.evaluate(() => { const cs = getComputedStyle(document.querySelector('.glass-dock')); return { bg: cs.backgroundColor, image: cs.backgroundImage } })
  check(`${tag}: solid surface, no blur`, d.blur === 'none' && solid.image === 'none' && !/, 0(\.\d+)?\)$/.test(solid.bg), `${solid.bg} blur=${d.blur}`)
  check(`${tag}: motion cut to the site's 0.08 s`, d.transition.split(', ').every(t => parseFloat(t) <= 0.08), d.transition)
  await page.screenshot({ path: path.join(OUT, `${layout}-fallback-390-${theme}.png`) })
  await page.locator('.glass-dock a[href="/tasks"]:not(.is-twin)').click()
  await page.locator('.glass-dock a[href="/tasks"][aria-current="page"]').waitFor(); await sleep(150)
  const b = await dockState(page)
  check(`${tag}: still works, no glide`, b.active === 1 && b.visible && (layout === 'row' || middle(b) < 1))
  await ctx.close()
}

// A few browsers' worth of pages at a time: all at once starves the dev server.
const jobs = [
  ...LAYOUTS.flatMap(l => ['light', 'dark'].flatMap(t => [() => groups(t, l), () => ink(t, l), () => fallback(t, l)])),
  ...LAYOUTS.flatMap(l => [() => switching(l), () => asides(l)]),
  () => desktop('light'), () => desktop('dark'), dragging, menus, roles,
]
const only = process.env.ONLY
await Promise.all(Array.from({ length: 5 }, async () => { while (jobs.length) { const job = jobs.shift(); if (!only || only.split(',').some(k => String(job).includes(k))) await job() } }))

await browser.close()
await server.stop()
printTable(process.env.VERBOSE === '1' ? rows : rows.filter(r => r.result === 'FAIL'), ['check', 'result', 'detail'])
console.log(`\n${rows.filter(r => r.result === 'PASS').length} passed, ${rows.filter(r => r.result === 'FAIL').length} failed. Screenshots: ${OUT}`)
process.exit(failed ? 1 : 0)
