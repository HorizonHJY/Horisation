// The phone's glass dock (components/GlassDock.jsx) and the sidebar's five
// sections, in a real browser. Mocked API, no Flask.
//
//   PLAYWRIGHT_MODULE=/abs/playwright-core/index.mjs CHROME_PATH=/abs/chrome \
//   node tests/glass-dock-check.mjs
//
// SHOT_DIR=<dir>    where the screenshots go (default: a temp dir).
// ONLY=ink,menu     run just those parts (the function names below).
// VERBOSE=1 prints every check, not only the failed ones.
// Exit 1 when a check fails. What it checks:
// - 390: Home shows the sections, all named; every section shows its pages,
//   the current one marked, named and larger, on its pill; the section's name
//   under the logo; inside the viewport, no label outside its place, tap
//   targets of 44 px (320 too), the page's last block clear of the bar;
// - a tap switches the page and moves no icon;
// - the logo raises the menu: rows, counts, the one you are in; a row, the
//   veil, a scroll, Escape, the current place and a second tap put it away;
// - ink on black, white, coloured and patterned backgrounds, from the pixels
//   the browser drew: names 4.5:1, icons 3:1, both themes, bar and menu;
// - 1440: no bar; the sidebar is open on a first visit, lists the sections
//   all unfolded, and lights the group of the current page; a fold is kept;
// - a guest's top bar fits the smallest phones;
// - roles and guests get the pages the sidebar gives them;
// - the bar leaves for a focused text field, the Market batch bar and an
//   open chat, and comes back;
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

// section -> the page to stand on, and what the bar must offer there
const SECTIONS = ['/market', '/friends', '/fun/tests', '/hormemo']
const FUN = ['/fun/tests', '/fun/games', '/fun/party']
const BARS = [
  { key: 'home',      path: '/home',       bar: SECTIONS, active: -1 },
  { key: 'settings',  path: '/profile',    bar: SECTIONS, active: -1 },
  { key: 'community', path: '/market',     bar: ['/market', '/tasks', '/sublets', '/fx'], active: 0 },
  { key: 'social',    path: '/feedback',   bar: ['/friends', '/groups', '/feedback', '/places'], active: 2 },
  { key: 'fun',       path: '/fun/games',  bar: FUN, active: 1 },
  { key: 'fun',       path: '/bazi',       bar: FUN, active: 0 },
  { key: 'fun',       path: '/fun/undercover', bar: FUN, active: 2 },
  { key: 'toolkit',   path: '/hormemo',    bar: ['/hormemo', '/travel', '/bill-split'], active: 0 },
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

async function open(context, route, { lang = 'en', theme = 'light', init } = {}) {
  const page = await context.newPage()
  page.__errors = collectErrors(page)
  await quietInit(page, lang, theme)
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
  const links = [...el.querySelectorAll('a')]
  const thumb = el.querySelector('.glass-dock__thumb'), slot = thumb?.getBoundingClientRect()
  const active = links.findIndex(a => a.getAttribute('aria-current') === 'page')
  const icons = links.map(a => a.querySelector('svg').getBoundingClientRect().width)
  return {
    hrefs: links.map(a => a.getAttribute('href')),
    names: links.map(a => a.getAttribute('aria-label')),
    active, icons,
    named: links.map((a, i) => Number(getComputedStyle(a.querySelector('.glass-dock__label')).opacity) > 0.9 ? i : -1).filter(i => i >= 0),
    where: el.querySelector('.glass-dock__where').textContent,
    pill: thumb && { x: slot.left + slot.width / 2, w: parseFloat(getComputedStyle(thumb, '::before').width) },
    // every name you can see, the logo's first
    labels: [...el.querySelectorAll('.glass-dock__where, .glass-dock__label')].filter(l => Number(getComputedStyle(l).opacity) > 0.9)
      .map(l => { const b = l.getBoundingClientRect(), range = document.createRange(); range.selectNodeContents(l); const w = range.getBoundingClientRect().width
        return { text: l.textContent, left: b.left + (b.width - w) / 2, right: b.left + (b.width + w) / 2, lineH: b.height, fontPx: parseFloat(getComputedStyle(l).fontSize) } }),
    slots: links.map(a => { const b = a.getBoundingClientRect(); return { x: b.left + b.width / 2, w: b.width, h: b.height } }),
    away: el.classList.contains('is-away'), visible: cs.visibility === 'visible' && cs.display !== 'none' && Number(cs.opacity) > 0.99,
    rect: { left: r.left, right: r.right, top: r.top, bottom: r.bottom, w: r.width, h: r.height },
    blur: cs.backdropFilter || cs.webkitBackdropFilter || '', transition: cs.transitionDuration,
    docW: document.documentElement.scrollWidth, vw: innerWidth, vh: innerHeight,
    // where the last block's content ends: its own bottom padding is empty space (Tarot and BaZi carry the spacer there)
    lastBottom: last ? last.getBoundingClientRect().bottom - parseFloat(getComputedStyle(last).paddingBottom) : null,
    // px of document left below the last block: 0 when its surface runs to the very end (Tarot, BaZi)
    pageEndGap: last ? Math.round(document.documentElement.scrollHeight - (last.getBoundingClientRect().bottom + scrollY)) : null,
    bodyClass: document.body.className,
  }
})
// names keep off each other and off the bar's round ends, descenders included
const namesFit = (d) => d.labels.every((l, i) => l.lineH >= l.fontPx * 1.3 && l.left >= d.rect.left + 2 && l.right <= d.rect.right - 6 && (!i || l.left >= d.labels[i - 1].right))
const showNames = (d) => d.labels.map(l => `${l.text} ${l.left.toFixed(0)}-${l.right.toFixed(0)}`).join(', ')
const settle = () => sleep(650)
const noErrors = (tag, page) => { const e = [...page.__errors.pageerrors, ...page.__errors.consoleErrors]; check(`${tag}: no errors`, e.length === 0, e.join(' | ').slice(0, 200)) }

// ── 1. every section on a phone, both themes ───────────────────────────────
async function bars(theme) {
  const context = await browser.newContext({ viewport: { width: 390, height: 844 }, deviceScaleFactor: 2 })
  await mockApi(context); await seed(context)
  for (const g of BARS) for (const lang of theme === 'light' ? ['zh', 'en'] : ['zh']) {
    const tag = `${g.path} ${theme} ${lang}`, inside = g.active >= 0, nav = DICT[lang].nav
    const page = await open(context, g.path, { theme, lang })
    const d = await dockState(page)
    check(`${tag}: its pages`, !!d && d.hrefs.join() === g.bar.join(), d ? d.hrefs.join(' ') : 'no bar')
    if (d) {
      check(`${tag}: where you are, under the logo`, d.where === nav[g.key], d.where)
      check(`${tag}: ${inside ? 'current page marked, and the only one with a name' : 'none marked, all named'}`, d.active === g.active && d.named.join() === (inside ? String(g.active) : '0,1,2,3'), `active=${d.active} named=${d.named}`)
      check(`${tag}: ${inside ? 'the pill stands on it' : 'no pill'}`, inside ? Math.abs(d.pill.x - d.slots[d.active].x) < 1 && d.pill.w <= 110 : !d.pill, JSON.stringify(d.pill))
      check(`${tag}: current icon larger`, d.icons.every((w, i) => i === d.active ? w > 25 : w < 21), d.icons.map(w => w.toFixed(1)).join(' '))
      check(`${tag}: every icon has a name`, d.names.every(Boolean), d.names.join(' / '))
      check(`${tag}: inside the screen`, d.visible && d.rect.left >= 8 && d.rect.right <= d.vw - 8 && d.rect.bottom <= d.vh - 8 && Math.abs((d.rect.left + d.rect.right) / 2 - d.vw / 2) < 1, JSON.stringify(d.rect))
      check(`${tag}: names fit, descenders too`, namesFit(d), showNames(d))
      check(`${tag}: tap targets`, d.slots.every(x => x.w >= 44 && x.h >= 44), `${Math.round(d.slots[0].w)}x${Math.round(d.slots[0].h)}`)
      check(`${tag}: glass`, /blur\(/.test(d.blur), d.blur)
      await page.screenshot({ path: path.join(OUT, `${g.path.slice(1).replace('/', '-')}-390-${theme}-${lang}.png`) })
      await page.evaluate(() => window.scrollTo(0, document.documentElement.scrollHeight)); await sleep(250)
      const b = await dockState(page)
      check(`${tag}: last block clear of the bar`, b.lastBottom === null || b.lastBottom <= b.rect.top + 0.5, `last=${Math.round(b.lastBottom)} barTop=${Math.round(b.rect.top)}`)
      if (g.path === '/bazi') check(`${tag}: BaZi's paper runs under the bar`, b.pageEndGap <= 0, `gap=${b.pageEndGap}`)
    }
    noErrors(tag, page)
    await page.close()
  }
  await context.close()
}
// The smallest phones, in the language with the long names.
async function small() {
  for (const width of [320, 345, 360]) {
    const context = await browser.newContext({ viewport: { width, height: 640 }, deviceScaleFactor: 2 })
    await mockApi(context); await seed(context)
    for (const g of BARS) {
      const tag = `${g.path} at ${width}`
      const page = await open(context, g.path)
      const d = await dockState(page)
      check(`${tag}: tap targets`, d.slots.every(x => x.w >= 44 && x.h >= 44) && d.rect.left >= 6 && d.rect.right <= d.vw - 6, d.slots[0].w.toFixed(1))
      check(`${tag}: names fit`, namesFit(d), showNames(d))
      check(`${tag}: the page is no wider than the screen`, d.docW <= width || g.path === '/bazi', d.docW)   // BaZi's painted hills are wider than that by themselves
      check(`${tag}: the top bar keeps one line`, await page.locator('.topbar-name').evaluate(el => el.getBoundingClientRect().height <= 60 && el.scrollWidth <= el.clientWidth + 1))
      await page.close()
    }
    await context.close()
    for (const lang of ['zh', 'en']) {
      const ctx = await browser.newContext({ viewport: { width, height: 640 } })
      await mockApi(ctx, { loggedIn: false, user: null }); await seed(ctx)
      const page = await open(ctx, '/market', { lang, init: () => localStorage.setItem('archbay.guest', '1') })
      const bar = await page.locator('.topbar').evaluate(el => [Math.round(Math.max(...[...el.querySelectorAll('button')].map(x => x.getBoundingClientRect().right))), el.clientWidth - 12, Math.max(...[...el.querySelectorAll('a, button, span')].map(x => x.getBoundingClientRect().height)), el.offsetHeight])
      check(`guest's top bar at ${width}, ${lang}`, bar[0] <= bar[1] && bar[2] <= bar[3], bar.join(' '))
      await page.screenshot({ path: path.join(OUT, `guest-${width}-${lang}.png`) })
      await ctx.close()
    }
  }
}

// ── 2. desktop: no bar, the sidebar has the sections ───────────────────────
async function desktop(theme) {
  const context = await browser.newContext({ viewport: { width: 1440, height: 900 } })
  await mockApi(context); await seed(context)
  for (const g of BARS) {
    const tag = `${g.path} 1440 ${theme}`
    const page = await open(context, g.path, { theme, lang: 'zh', init: () => localStorage.removeItem('archbay.nav') })
    check(`${tag}: no bar on a desktop`, await dockState(page) === null)
    check(`${tag}: sidebar open on a first visit`, await page.locator('.sidebar').evaluate(el => el.getBoundingClientRect().left === 0 && !el.inert))
    const titles = page.locator('.sidebar .nav-title--toggle')
    check(`${tag}: four titled sections, all unfolded`, (await titles.allTextContents()).join() === ['community', 'social', 'fun', 'toolkit'].map(k => zh.nav[k]).join()
      && (await titles.evaluateAll(els => els.every(el => el.getAttribute('aria-expanded') === 'true'))), (await titles.allTextContents()).join(' / '))
    const lit = await page.locator('.sidebar .nav-item.active').evaluateAll(els => els.map(el => el.getAttribute('href')))
    check(`${tag}: one row lit, the page's own or its group's`, lit.join() === (g.key === 'fun' ? FUN[g.active] : g.path), lit.join(' '))
    if (g.key === 'community') {
      const fold = async () => { await page.reload({ waitUntil: 'load' }); await titles.first().waitFor(); return titles.evaluateAll(els => els.map(el => el.getAttribute('aria-expanded')).join()) }
      await titles.nth(2).click()
      check(`${tag}: a folded section stays folded`, await fold() === 'true,true,false,true')
      await titles.nth(2).click()
      check(`${tag}: and unfolded again`, await fold() === 'true,true,true,true')
      await page.mouse.move(700, 500); await sleep(500)
    }
    noErrors(tag, page)
    if (g.key === 'community') await page.screenshot({ path: path.join(OUT, `desktop-1440-${theme}.png`) })
    await page.close()
  }
  await context.close()
}

// ── 3. switching, on real pages ────────────────────────────────────────────
async function switching() {
  const context = await browser.newContext({ viewport: { width: 390, height: 844 }, deviceScaleFactor: 2 })
  await mockApi(context); await seed(context)
  const page = await open(context, '/market')
  const a = await dockState(page)
  await page.evaluate(() => { document.querySelector('.glass-dock').__sameBar = true })
  for (const [i, href] of [[1, '/tasks'], [3, '/fx'], [0, '/market']]) {
    await page.locator(`.glass-dock a[href="${href}"]`).click(); await settle()
    const b = await dockState(page)
    check(`tap ${href}: page switched and marked`, new URL(page.url()).pathname === href && b.active === i, page.url())
    check(`tap ${href}: no place moved`, b.slots.every((x, k) => Math.abs(x.x - a.slots[k].x) < 0.5), '')
  }
  check(`same bar element kept (no remount)`, await page.evaluate(() => document.querySelector('.glass-dock')?.__sameBar === true))
  await page.locator('.glass-dock a[href="/fx"]').focus(); await page.keyboard.press('Enter'); await settle()
  check('keyboard opens a page', new URL(page.url()).pathname === '/fx')
  await page.close()

  const p = await open(context, '/places')
  check(`Places: on the bar and marked`, (await dockState(p))?.active === 3); await p.close()
  await context.close()
}

// ── 4. the menu the logo raises ────────────────────────────────────────────
async function menu() {
  const context = await browser.newContext({ viewport: { width: 390, height: 844 }, deviceScaleFactor: 2, hasTouch: true })
  await mockApi(context); await seed(context)
  const state = (page) => page.evaluate(() => {
    const m = document.querySelector('.dock-menu'), r = m.getBoundingClientRect(), bar = document.querySelector('.glass-dock').getBoundingClientRect()
    const rows = [...m.querySelectorAll('a')]
    return {
      open: getComputedStyle(m).visibility === 'visible' && !m.inert, expanded: document.querySelector('.glass-dock__logo').getAttribute('aria-expanded'),
      hrefs: rows.map(a => a.getAttribute('href')), names: rows.map(a => a.querySelector('span').textContent), icons: rows.every(a => a.querySelector('svg')),
      counts: Object.fromEntries(rows.filter(a => a.querySelector('.dock-menu__count')).map(a => [a.getAttribute('href'), a.querySelector('.dock-menu__count').textContent])),
      current: rows.filter(a => a.hasAttribute('aria-current')).map(a => a.getAttribute('href')), focus: document.activeElement?.getAttribute('href') || document.activeElement?.className,
      small: rows.some(a => a.getBoundingClientRect().height < 44), gap: Math.round(bar.top - r.bottom), left: Math.round(r.left - bar.left), top: r.top, dot: !!document.querySelector('.glass-dock__dot'),
    }
  })
  for (const lang of ['zh', 'en']) {
    const page = await open(context, '/market', { lang }), n = DICT[lang].nav, tag = `menu ${lang}`
    const logo = page.locator('.glass-dock__logo')
    let m = await state(page)
    check(`${tag}: shut at first, a dot on the logo for the unread chat`, !m.open && m.expanded === 'false' && m.dot)
    await logo.click(); await settle(); m = await state(page)
    check(`${tag}: Home, the sections, Settings`, m.open && m.expanded === 'true' && m.names.join() === [n.home, n.community, n.social, n.fun, n.toolkit, n.settings].join() && m.icons, m.names.join(' / '))
    check(`${tag}: each opens its first page`, m.hrefs.join() === ['/home', ...SECTIONS, '/profile'].join(), m.hrefs.join(' '))
    check(`${tag}: the section you are in is marked and has the focus`, m.current.join() === '/market' && m.focus === '/market', `${m.current} ${m.focus}`)
    check(`${tag}: the unread number is on Social`, JSON.stringify(m.counts) === '{"/friends":"2"}', JSON.stringify(m.counts))
    check(`${tag}: over the bar, in line with it, rows of 44 px`, m.gap === 8 && Math.abs(m.left) <= 1 && !m.small && m.top > 0, `gap=${m.gap} left=${m.left}`)
    await page.screenshot({ path: path.join(OUT, `menu-390-${lang}.png`) })
    if (lang === 'en') { await page.close(); continue }
    await page.keyboard.press('Escape'); await settle(); m = await state(page)
    check(`${tag}: Escape shuts it, focus back on the logo`, !m.open && /glass-dock__logo/.test(m.focus), m.focus)
    await logo.click(); await settle(); await logo.click(); await settle()
    check(`${tag}: a second tap shuts it`, !(await state(page)).open)
    await logo.click(); await settle(); await page.mouse.click(350, 300); await settle()
    check(`${tag}: a tap beside it shuts it and opens nothing`, !(await state(page)).open && new URL(page.url()).pathname === '/market')
    await logo.click(); await settle(); await page.locator('.dock__veil').dispatchEvent('touchmove'); await settle()
    check(`${tag}: a scroll shuts it`, !(await state(page)).open)
    await logo.click(); await settle(); await page.locator('.dock-menu a[href="/market"]').click(); await settle()
    check(`${tag}: shut by a tap, the focus is back on the logo`, /glass-dock__logo/.test((await state(page)).focus))
    check(`${tag}: the page you are on just shuts it`, !(await state(page)).open && new URL(page.url()).pathname === '/market')
    await logo.click(); await settle(); await page.locator('.glass-dock__item[aria-current]').click(); await settle()
    check(`${tag}: so does the current place on the bar`, !(await state(page)).open)
    await logo.click(); await settle(); await page.locator('.dock-menu a[href="/friends"]').click(); await settle(); m = await state(page)
    const d = await dockState(page)
    check(`${tag}: another row opens its section`, !m.open && !m.dot && new URL(page.url()).pathname === '/friends' && d.where === n.social && d.active === 0, page.url())
    noErrors(tag, page)
    await page.close()
  }
  const page = await open(context, '/market')
  await page.setViewportSize({ width: 667, height: 375 }); await page.locator('.glass-dock__logo').click(); await settle()
  check('menu on its side: stays under the top edge and scrolls', await page.locator('.dock-menu').evaluate(el => el.getBoundingClientRect().top >= 0 && el.firstElementChild.scrollHeight > el.firstElementChild.clientHeight))
  await context.close()
}

// ── 5. ink against what the browser really drew behind it ──────────────────
const BEHIND = {
  black: 'black', white: 'white', paper: '#f5efe2', yellow: '#ffe000', red: '#d00000', blue: '#0020d0', green: '#0a7a20',
  photo: 'url(/tarot/m16.jpg) 50% 88% / 390px', 'light photo': 'url(/tarot/m19.jpg) 50% 60% / 390px',
  stripes: 'repeating-linear-gradient(90deg, black 0 24px, white 24px 48px)',
}
async function ink(theme) {
  const context = await browser.newContext({ viewport: { width: 390, height: 844 }, deviceScaleFactor: 1 })
  await mockApi(context); await seed(context)
  // inside a section the page's name stands on the pill; on Home all four stand on the bar
  for (const route of ['/tarot', '/home']) {
    const page = await open(context, route, { theme, lang: 'zh' })
    await page.evaluate(() => {
      const el = document.createElement('div'); el.id = 'behind'
      el.style.cssText = 'position:fixed;inset:0;z-index:89'
      document.body.append(el)
      // the glyphs go, everything they stand on stays
      const st = document.createElement('style'); st.textContent = '.glass-dock__icon, .glass-dock__label, .glass-dock__logo > *, .dock-menu__row > * { visibility: hidden !important }'
      document.head.append(st)
    })
    for (const [name, bg] of Object.entries(BEHIND)) {
      await page.evaluate(bg => { document.getElementById('behind').style.background = bg }, bg)
      await sleep(120)
      await measure(page, `ink on ${name}, ${theme}, ${route}`, '.glass-dock')
      if (route === '/home') continue
      await page.locator('.glass-dock__logo').click(); await settle()
      await measure(page, `ink on ${name}, ${theme}, menu`, '.dock-menu')
      await page.keyboard.press('Escape'); await settle()
    }
    await page.close()
  }
  await context.close()
}
async function measure(page, tag, root) {
  const png = (await page.screenshot()).toString('base64')
  const r = await page.evaluate(async ([png, root]) => {
    const img = new Image(); img.src = 'data:image/png;base64,' + png; await img.decode()
    const c = document.createElement('canvas'); c.width = img.width; c.height = img.height
    const g = c.getContext('2d', { willReadFrequently: true }); g.drawImage(img, 0, 0)
    const lin = v => { v /= 255; return v <= 0.04045 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4 }
    const lum = (r, g, b) => 0.2126 * lin(r) + 0.7152 * lin(g) + 0.0722 * lin(b)
    const worst = (el) => {
      const text = document.createRange(); text.selectNodeContents(el)
      const b = (el.matches('svg') ? el : text).getBoundingClientRect(), ink = lum(...getComputedStyle(el).color.match(/[\d.]+/g).map(Number))
      const px = g.getImageData(Math.floor(b.left), Math.floor(b.top), Math.ceil(b.width), Math.ceil(b.height)).data
      let min = 99
      for (let i = 0; i < px.length; i += 4) { const l = lum(px[i], px[i + 1], px[i + 2]); min = Math.min(min, (Math.max(l, ink) + 0.05) / (Math.min(l, ink) + 0.05)) }
      return min
    }
    const all = (sel) => Math.min(...[...document.querySelector(root).querySelectorAll(sel)].filter(el => Number(getComputedStyle(el).opacity) > 0.9).map(worst))
    return { name: all('.glass-dock__where, .glass-dock__label, .dock-menu__row > span:not(.dock-menu__count)'), icon: all('svg') }
  }, [png, root])
  check(tag, r.name >= 4.5 && r.icon >= 3, `name ${r.name.toFixed(2)} icon ${r.icon.toFixed(2)}`)
}

// ── 6. stepping aside, roles ───────────────────────────────────────────────
async function asides() {
  const context = await browser.newContext({ viewport: { width: 390, height: 844 }, deviceScaleFactor: 2 })
  await mockApi(context); await seed(context)
  // stepping aside, and coming back
  {
    const page = await open(context, '/market')
    const input = page.locator('.page-content input[type="search"], .page-content input[type="text"]').first()
    if (await input.count()) {
      await input.focus(); await settle()
      let d = await dockState(page)
      check(`typing: bar steps aside`, d.away && !d.visible && !d.bodyClass.includes('dock-up') && d.bodyClass.includes('has-dock'), d.bodyClass)
      check(`typing: bar is inert`, await page.evaluate(() => document.querySelector('.glass-dock').hasAttribute('inert')))
      await input.blur(); await settle()
      d = await dockState(page)
      check(`typing done: bar is back`, !d.away && d.visible && d.bodyClass.includes('dock-up'))
    } else check(`typing: a text field to focus on /market`, false, 'none found')
    await page.evaluate(() => { const b = document.createElement('div'); b.className = 'market-bulk-bar'; b.id = 'probe'; document.querySelector('.page-content').append(b) }); await settle()
    check(`batch bar: bar steps aside`, (await dockState(page)).away)
    await page.evaluate(() => document.getElementById('probe').remove()); await settle()
    check(`batch bar gone: bar is back`, (await dockState(page)).visible)
    await page.evaluate(() => { const b = document.createElement('div'); b.className = 'gr-chat__input'; b.id = 'probe'; document.querySelector('.page-content').append(b) }); await settle()
    check(`group chat input: bar steps aside`, (await dockState(page)).away)
    await page.evaluate(() => document.getElementById('probe').remove()); await settle()
    // things pinned to the bottom ride above the bar
    const lifted = await page.evaluate(() => {
      const top = document.querySelector('.glass-dock').getBoundingClientRect().top
      const host = document.querySelector('.page-content')
      const wrap = document.createElement('div'); wrap.className = 'fb-page'; host.append(wrap)
      const out = {}
      for (const [name, cls, parent] of [['app toast', 'app-toast', host], ['game toast', 'tod-toast', host], ['pet toast', 'pet-toast', host], ['board undo bar', 'position-fixed bottom-0 mb-4', wrap]]) {
        const el = document.createElement('div'); el.className = cls; el.textContent = 'x'; el.style.position = 'fixed'; parent.append(el)   // a game's own CSS isn't loaded on /market
        const r = el.getBoundingClientRect(); out[name] = Math.round(top - r.bottom); el.remove()
      }
      wrap.remove(); return out
    })
    for (const [name, gap] of Object.entries(lifted)) check(`${name}: above the bar`, gap >= 0, `gap=${gap}`)
    await page.close()
  }
  {
    const page = await open(context, '/friends')
    check(`Friends list: bar shown`, (await dockState(page))?.visible === true)
    await page.getByText('Mia').first().click()
    await page.locator('.fr-page.is-chat').waitFor({ state: 'attached' }); await settle()
    const d = await dockState(page)
    check(`open chat: bar steps aside`, !!d && d.away && !d.visible)
    const compose = await page.locator('.fr-compose').boundingBox()
    check(`open chat: composer at the bottom, nothing over it`, !!compose && compose.y + compose.height >= 844 - 1, compose ? `bottom=${Math.round(compose.y + compose.height)}` : '')
    await page.screenshot({ path: path.join(OUT, 'chat-390-light.png') })
    await page.close()
  }
  await context.close()
}
async function roles() {
  for (const [name, role, loggedIn, route, want] of [
    ['role user: two tools', 'user', true, '/travel', '/hormemo,/travel'],
    ['role user: Farm, under Games', 'user', true, '/farm', FUN.join()],
    ['guest on Tests: the only group', null, false, '/fun/tests', '/fun/tests'],
    ['guest on the board: the only page', null, false, '/feedback', '/feedback'],
    ['guest on Market: four pages', null, false, '/market', '/market,/tasks,/sublets,/fx'],
    ['guest on Home: the sections, each on a page open to a guest', null, false, '/home', '/market,/feedback,/fun/tests,/travel'],
  ]) {
    const ctx = await browser.newContext({ viewport: { width: 390, height: 844 } })
    await mockApi(ctx, { loggedIn, user: { ...USER, role: role || 'user', role_info: { name: role, permissions: [] } } }); await seed(ctx)
    const page = await open(ctx, route, { init: loggedIn ? undefined : () => localStorage.setItem('archbay.guest', '1') })
    const d = await dockState(page)
    check(`${name}`, !!d && d.hrefs.join() === want && new URL(page.url()).pathname === route, d ? d.hrefs.join(' ') : `no bar (${new URL(page.url()).pathname})`)
    if (d.active >= 0) check(`${name}: the pill keeps its size`, d.pill.w <= 110, d.pill.w.toFixed(0))
    if (route === '/travel' || route === '/feedback') await page.screenshot({ path: path.join(OUT, `slots-${d.hrefs.length}-390.png`) })
    await ctx.close()
  }
}

// ── 7. fallbacks ───────────────────────────────────────────────────────────
async function fallback(theme) {
  const ctx = await browser.newContext({ viewport: { width: 390, height: 844 }, deviceScaleFactor: 2, reducedMotion: 'reduce', contrast: 'more' })
  await mockApi(ctx); await seed(ctx)
  const page = await open(ctx, '/market', { theme })
  const tag = `fallback ${theme}`
  const d = await dockState(page)
  const solid = await page.evaluate(() => { const cs = getComputedStyle(document.querySelector('.glass-dock')); return { bg: cs.backgroundColor, image: cs.backgroundImage } })
  check(`${tag}: solid surface, no blur`, d.blur === 'none' && solid.image === 'none' && !/, 0(\.\d+)?\)$/.test(solid.bg), `${solid.bg} blur=${d.blur}`)
  check(`${tag}: motion cut to the site's 0.08 s`, d.transition.split(', ').every(t => parseFloat(t) <= 0.08), d.transition)
  await page.screenshot({ path: path.join(OUT, `fallback-390-${theme}.png`) })
  await page.locator('.glass-dock a[href="/tasks"]').click()
  await page.locator('.glass-dock a[href="/tasks"][aria-current="page"]').waitFor(); await sleep(150)
  const b = await dockState(page)
  check(`${tag}: still works, no glide`, b.active === 1 && b.visible)
  await ctx.close()
}

// A few browsers' worth of pages at a time: all at once starves the dev server.
const jobs = [
  ...['light', 'dark'].flatMap(t => [() => bars(t), () => ink(t), () => fallback(t)]),
  switching, menu, small, asides,
  () => desktop('light'), () => desktop('dark'), roles,
]
const only = process.env.ONLY
await Promise.all(Array.from({ length: 5 }, async () => { while (jobs.length) { const job = jobs.shift(); if (!only || only.split(',').some(k => String(job).includes(k))) await job() } }))

await browser.close()
await server.stop()
printTable(process.env.VERBOSE === '1' ? rows : rows.filter(r => r.result === 'FAIL'), ['check', 'result', 'detail'])
console.log(`\n${rows.filter(r => r.result === 'PASS').length} passed, ${rows.filter(r => r.result === 'FAIL').length} failed. Screenshots: ${OUT}`)
process.exit(failed ? 1 : 0)
