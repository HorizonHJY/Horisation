// The phone's glass dock (components/GlassDock.jsx) and the Trade / Social
// split, in a real browser. Mocked API, no Flask.
//
//   PLAYWRIGHT_MODULE=/abs/playwright-core/index.mjs CHROME_PATH=/abs/chrome \
//   node tests/glass-dock-check.mjs
//
// SHOT_DIR=<dir>    where the screenshots go (default: a temp dir). One per
//                   group x {390, 1440} x {light, dark}, plus the open menu.
// FRAMES_DIR=<dir>  also write the frames of a switching sequence (390,
//                   light), stepped through the real CSS transitions.
//
// VERBOSE=1 prints every check, not only the failed ones.
// Exit 1 when a check fails. What it checks:
// - 390: every group shows its bar with the agreed pages, the current one
//   marked, inside the viewport, above the home-indicator gap, no label cut,
//   no horizontal overflow, the page's last block clear of the bar;
// - 1440: no bar; the sidebar lists Trade and Social;
// - a tap switches the page and the thumb slides to the tapped slot;
// - FX: bar without a selection; Home: no bar; a role without Gomoku: two
//   pages; a guest on the board: no bar;
// - the bar leaves for the drawer, a focused text field, the Market batch
//   bar and an open chat, and comes back;
// - glass by default; solid under prefers-contrast: more; under
//   prefers-reduced-motion the slide is the site's 0.08 s, no spring.
import fs from 'node:fs/promises'
import os from 'node:os'
import path from 'node:path'
import en from '../src/i18n/en.js'
import zh from '../src/i18n/zh.js'
import { ME, USER, collectErrors, ensureServer, json, launchBrowser, loadPlaywright, mockApi, printTable, quietInit, sleep } from './smoke-lib.mjs'

const OUT = process.env.SHOT_DIR || path.join(os.tmpdir(), 'hz-glass-dock-shots')
const FRAMES = process.env.FRAMES_DIR || ''
await fs.mkdir(OUT, { recursive: true })
if (FRAMES) await fs.mkdir(FRAMES, { recursive: true })
const DICT = { en, zh }

// group -> the page to stand on, and what the bar must offer there
const GROUPS = [
  { key: 'trade',   path: '/market',            bar: ['/market', '/tasks', '/sublets'], active: 0 },
  { key: 'social',  path: '/feedback',          bar: ['/friends', '/groups', '/feedback'], active: 2 },
  { key: 'fun',     path: '/bazi',              bar: ['/tarot', '/bazi', '/mbti'], active: 1 },
  { key: 'game',    path: '/fun/truth-or-dare', bar: ['/fun/gomoku-online', '/fun/truth-or-dare', '/fun/undercover'], active: 1 },
  { key: 'toolkit', path: '/hormemo',           bar: ['/hormemo', '/travel', '/bill-split'], active: 0 },
]

// ── fixtures: enough on the page for the glass to have something behind it ──
const cover = (hue) => 'data:image/svg+xml,' + encodeURIComponent(
  `<svg xmlns="http://www.w3.org/2000/svg" width="640" height="800"><rect width="640" height="800" fill="hsl(${hue} 38% 60%)"/><circle cx="450" cy="230" r="130" fill="hsl(${(hue + 40) % 360} 55% 76%)"/><rect y="560" width="640" height="240" fill="hsl(${hue} 32% 36%)"/></svg>`)
const N = [...Array(12).keys()]
const at = (minAgo) => new Date(Date.now() - minAgo * 60_000).toISOString()
const MIA = N.map(i => ({ id: 100 + i, sender: i % 3 ? 'mia' : ME, room_key: [ME, 'mia'].sort().join(':'), content: `line ${i}`, created_at: at(200 - i * 5) }))
async function seed(context) {
  const listings = N.map(i => ({
    id: `l${i}`, title: ['Desk lamp', 'IKEA desk 120×60', 'Rice cooker', 'Winter coat, size M'][i % 4], price: 12 + i * 7, category: 'furniture',
    status: 'active', seller_username: 'mia', seller_display: 'Mia', images: [{ id: i, url: cover(i * 31) }],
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
  const thumb = el.querySelector('.glass-dock__thumb'), tr = thumb.getBoundingClientRect()
  const pc = document.querySelector('.page-content')
  const last = [...pc.children].filter(c => c.getBoundingClientRect().height > 0).pop()
  return {
    hrefs: [...el.querySelectorAll('a')].map(a => a.getAttribute('href')),
    labels: [...el.querySelectorAll('.glass-dock__label')].map(l => ({ text: l.textContent, cut: l.scrollWidth > l.clientWidth + 1, lineH: l.getBoundingClientRect().height, fontPx: parseFloat(getComputedStyle(l).fontSize) })),
    active: [...el.querySelectorAll('a')].findIndex(a => a.getAttribute('aria-current') === 'page'),
    away: el.classList.contains('is-away'), visible: cs.visibility === 'visible' && cs.display !== 'none' && Number(cs.opacity) > 0.99,
    rect: { left: r.left, right: r.right, top: r.top, bottom: r.bottom, w: r.width, h: r.height },
    thumbX: tr.left - r.left, thumbOpacity: Number(getComputedStyle(thumb).opacity),
    blur: cs.backdropFilter || cs.webkitBackdropFilter || '', transition: cs.transitionDuration,
    vw: innerWidth, vh: innerHeight,
    // sideways scroll the bar itself could cause. Measured from its own box:
    // a page's own overflow (BaZi has one) is not this check's business, and
    // hiding the bar to subtract it would replay its entrance.
    overflowX: Math.max(0, Math.ceil(r.right - document.documentElement.clientWidth), Math.ceil(-r.left)),
    // where the last block's content ends: its own bottom padding is empty space (Tarot and BaZi carry the spacer there)
    lastBottom: last ? last.getBoundingClientRect().bottom - parseFloat(getComputedStyle(last).paddingBottom) : null,
    // px of document left below the last block: 0 when its surface runs to the very end (Tarot, BaZi)
    pageEndGap: last ? Math.round(document.documentElement.scrollHeight - (last.getBoundingClientRect().bottom + scrollY)) : null,
    bodyClass: document.body.className,
  }
})
const settle = () => sleep(650)

// ── 1. every group, both widths, both themes: checks + screenshots ─────────
for (const theme of ['light', 'dark']) for (const width of [390, 1440]) {
  const phone = width < 768
  const context = await browser.newContext({ viewport: { width, height: phone ? 844 : 900 }, deviceScaleFactor: phone ? 2 : 1 })
  await mockApi(context); await seed(context)
  for (const g of GROUPS) {
    const tag = `${g.key} ${width} ${theme}`
    const page = await open(context, g.path, {
      theme, lang: 'zh',
      // desktop: menu docked open with every section unfolded, so the split is in the picture
      init: phone ? undefined : () => { localStorage.setItem('archbay.nav', 'open'); localStorage.setItem('archbay.nav.collapsed', '[]') },
    })
    const d = await dockState(page)
    if (phone) {
      check(`${tag}: bar pages`, !!d && d.hrefs.join() === g.bar.join(), d ? d.hrefs.join(' ') : 'no bar')
      if (d) {
        check(`${tag}: current page marked`, d.active === g.active && d.thumbOpacity > 0.99, `active=${d.active}`)
        check(`${tag}: inside the screen`, d.visible && d.rect.left >= 8 && d.rect.right <= d.vw - 8 && d.rect.bottom <= d.vh - 8 && d.rect.h >= 56, JSON.stringify(d.rect))
        check(`${tag}: centred`, Math.abs((d.rect.left + d.rect.right) / 2 - d.vw / 2) < 1, '')
        check(`${tag}: labels whole`, d.labels.every(l => !l.cut), d.labels.map(l => l.text).join(' / '))
        check(`${tag}: bar adds no sideways scroll`, d.overflowX <= 0, `added=${d.overflowX}`)
        check(`${tag}: glass`, /blur\(/.test(d.blur), d.blur)
        await page.evaluate(() => window.scrollTo(0, document.documentElement.scrollHeight)); await sleep(250)
        const b = await dockState(page)
        check(`${tag}: last block clear of the bar`, b.lastBottom === null || b.lastBottom <= b.rect.top + 0.5, `last=${Math.round(b.lastBottom)} barTop=${Math.round(b.rect.top)}`)
        if (g.key === 'fun') check(`${tag}: BaZi's paper runs under the bar`, b.pageEndGap <= 0, `gap=${b.pageEndGap}`)
        await page.evaluate(() => window.scrollTo(0, 0)); await sleep(150)
      }
    } else {
      check(`${tag}: no bar on a desktop`, d === null, d ? 'bar rendered' : '')
      const titles = await page.locator('.sidebar .nav-title__text').allTextContents()
      check(`${tag}: menu has Trade and Social`, titles.includes(zh.nav.trade) && titles.includes(zh.nav.social) && !titles.includes('社区'), titles.join(' / '))
    }
    const e = page.__errors
    check(`${tag}: no errors`, e.pageerrors.length + e.consoleErrors.length === 0, [...e.pageerrors, ...e.consoleErrors].join(' | ').slice(0, 200))
    await page.screenshot({ path: path.join(OUT, `${g.key}-${width}-${theme}.png`) })
    await page.close()
  }
  await context.close()
}

// ── 2. behaviour at 390 ────────────────────────────────────────────────────
{
  const context = await browser.newContext({ viewport: { width: 390, height: 844 }, deviceScaleFactor: 2 })
  await mockApi(context); await seed(context)

  // English labels fit too
  for (const g of GROUPS) {
    const page = await open(context, g.path)
    const d = await dockState(page)
    check(`${g.key} en: labels whole`, !!d && d.labels.every(l => !l.cut), d ? d.labels.map(l => l.text).join(' / ') : 'no bar')
    // descenders (the g of Housing) need a line box taller than the glyphs
    check(`${g.key} en: label line box clears descenders`, !!d && d.labels.every(l => l.lineH >= l.fontPx * 1.3), d ? d.labels.map(l => `${l.lineH}/${l.fontPx}`).join(' ') : 'no bar')
    if (g.key === 'trade' || g.key === 'social') await page.screenshot({ path: path.join(OUT, `${g.key}-390-en.png`) })
    await page.close()
  }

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

  // tap to switch; the thumb slides to the tapped slot
  {
    const page = await open(context, '/market')
    const a = await dockState(page)
    await page.evaluate(() => { document.querySelector('.glass-dock').__sameBar = true })
    await page.locator('.glass-dock a[href="/tasks"]').click(); await settle()
    const b = await dockState(page)
    check('tap: page switched', new URL(page.url()).pathname === '/tasks' && b.active === 1, page.url())
    check('tap: thumb slid one slot', Math.abs((b.thumbX - a.thumbX) - (a.rect.w - 12) / 3) < 1.5, `${a.thumbX.toFixed(1)} -> ${b.thumbX.toFixed(1)}`)
    check('tap: same bar element kept (no remount)', await page.evaluate(() => document.querySelector('.glass-dock')?.__sameBar === true))
    await page.locator('.glass-dock a[href="/sublets"]').click(); await settle()
    check('tap: third slot', (await dockState(page)).active === 2)
    const slot = await page.locator('.glass-dock a[href="/market"]').boundingBox()
    check('tap target at least 44 px', slot.width >= 44 && slot.height >= 44, `${Math.round(slot.width)}x${Math.round(slot.height)}`)
    await page.close()
  }

  // FX: trade bar, nothing selected. Places: social bar. Home: none.
  {
    let page = await open(context, '/fx'); let d = await dockState(page)
    check('FX: trade bar, nothing selected', !!d && d.hrefs.join() === '/market,/tasks,/sublets' && d.active === -1 && d.thumbOpacity < 0.01, d ? `active=${d.active}` : 'no bar')
    await page.screenshot({ path: path.join(OUT, 'fx-390-light.png') }); await page.close()
    page = await open(context, '/places'); d = await dockState(page)
    check('Places: social bar, nothing selected', !!d && d.hrefs.join() === '/friends,/groups,/feedback' && d.active === -1)
    await page.close()
    page = await open(context, '/home'); d = await dockState(page)
    check('Home: no bar', d === null && !(await page.evaluate(() => document.body.classList.contains('has-dock'))))
    await page.close()
    page = await open(context, '/feedback'); d = await dockState(page)
    check('count: Friends carries the unread number', await page.locator('.glass-dock a[href="/friends"] .glass-dock__count').count() === 1)
    await page.close()
  }

  // stepping aside, and coming back
  {
    const page = await open(context, '/market')
    const input = page.locator('.page-content input[type="search"], .page-content input[type="text"]').first()
    if (await input.count()) {
      await input.focus(); await settle()
      let d = await dockState(page)
      check('typing: bar steps aside', d.away && !d.visible && !d.bodyClass.includes('dock-up') && d.bodyClass.includes('has-dock'), d.bodyClass)
      check('typing: bar is inert', await page.evaluate(() => document.querySelector('.glass-dock').hasAttribute('inert')))
      await input.blur(); await settle()
      d = await dockState(page)
      check('typing done: bar is back', !d.away && d.visible && d.bodyClass.includes('dock-up'))
    } else check('typing: a text field to focus on /market', false, 'none found')
    await page.evaluate(() => { const b = document.createElement('div'); b.className = 'market-bulk-bar'; b.id = 'probe'; document.querySelector('.page-content').append(b) }); await settle()
    check('batch bar: bar steps aside', (await dockState(page)).away)
    await page.evaluate(() => document.getElementById('probe').remove()); await settle()
    check('batch bar gone: bar is back', (await dockState(page)).visible)
    await page.evaluate(() => { const b = document.createElement('div'); b.className = 'gr-chat__input'; b.id = 'probe'; document.querySelector('.page-content').append(b) }); await settle()
    check('group chat input: bar steps aside', (await dockState(page)).away)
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
    for (const [name, gap] of Object.entries(lifted)) check(`${name}: above the bar`, gap >= 0, `gap=${gap}`)
    await page.close()
  }
  {
    const page = await open(context, '/friends')
    check('Friends list: bar shown', (await dockState(page))?.visible === true)
    await page.getByText('Mia').first().click()
    await page.locator('.fr-page.is-chat').waitFor({ state: 'attached' }); await settle()
    const d = await dockState(page)
    check('open chat: bar steps aside', !!d && d.away && !d.visible)
    const compose = await page.locator('.fr-compose').boundingBox()
    check('open chat: composer at the bottom, nothing over it', !!compose && compose.y + compose.height >= 844 - 1, compose ? `bottom=${Math.round(compose.y + compose.height)}` : '')
    await page.screenshot({ path: path.join(OUT, 'chat-390-light.png') })
    await page.close()
  }

  await context.close()

  // roles
  for (const [name, role, loggedIn, route, want] of [
    ['role user: three games', 'user', true, '/fun/undercover', '/fun/gomoku-online,/fun/truth-or-dare,/fun/undercover'],
    ['role user: two tools', 'user', true, '/travel', '/hormemo,/travel'],
    ['guest on the board: no bar', null, false, '/feedback', null],
    ['guest on Market: three pages', null, false, '/market', '/market,/tasks,/sublets'],
  ]) {
    const ctx = await browser.newContext({ viewport: { width: 390, height: 844 } })
    await mockApi(ctx, { loggedIn, user: { ...USER, role: role || 'user', role_info: { name: role, permissions: [] } } }); await seed(ctx)
    const page = await open(ctx, route, { init: loggedIn ? undefined : () => localStorage.setItem('archbay.guest', '1') })
    const d = await dockState(page)
    check(name, want === null ? d === null : !!d && d.hrefs.join() === want && new URL(page.url()).pathname === route, d ? d.hrefs.join(' ') : `no bar (${new URL(page.url()).pathname})`)
    if (role === 'user' && route === '/fun/undercover') await page.screenshot({ path: path.join(OUT, 'game-user-390-light.png') })
    await ctx.close()
  }
}

// ── 3. fallbacks ───────────────────────────────────────────────────────────
for (const theme of ['light', 'dark']) {
  const ctx = await browser.newContext({ viewport: { width: 390, height: 844 }, deviceScaleFactor: 2, reducedMotion: 'reduce', contrast: 'more' })
  await mockApi(ctx); await seed(ctx)
  const page = await open(ctx, '/market', { theme })
  const d = await dockState(page)
  const solid = await page.evaluate(() => { const cs = getComputedStyle(document.querySelector('.glass-dock')); return { bg: cs.backgroundColor, image: cs.backgroundImage, surface: getComputedStyle(document.documentElement).getPropertyValue('--bg-surface').trim() } })
  check(`fallback ${theme}: solid surface, no blur`, d.blur === 'none' && solid.image === 'none' && !/, 0(\.\d+)?\)$/.test(solid.bg), `${solid.bg} blur=${d.blur}`)
  check(`fallback ${theme}: motion cut to the site's 0.08 s`, d.transition.split(', ').every(t => parseFloat(t) <= 0.08), d.transition)
  check(`fallback ${theme}: still works`, d.hrefs.length === 3 && d.active === 0 && d.visible)
  await page.screenshot({ path: path.join(OUT, `fallback-390-${theme}.png`) })
  await ctx.close()
}

// ── 4. frames of a switching sequence (for the GIF) ────────────────────────
if (FRAMES) {
  const ctx = await browser.newContext({ viewport: { width: 390, height: 844 }, deviceScaleFactor: 1 })
  await mockApi(ctx); await seed(ctx)
  const page = await open(ctx, '/market', { lang: 'zh' })
  let n = 0
  const shot = async (times = 1) => { const buf = await page.screenshot(); for (let i = 0; i < times; i++) await fs.writeFile(path.join(FRAMES, `f${String(n++).padStart(4, '0')}.png`), buf) }
  const STEP = 40
  // Step the bar's real CSS transitions: pause them, then walk their clock.
  // Only the bar's: the page may carry endless animations of its own.
  await page.evaluate(() => { window.__dockAnims = () => document.getAnimations().filter(a => a.effect?.target?.closest?.('.glass-dock')) })
  const glide = async (href) => {
    await page.locator(`.glass-dock a[href="${href}"]`).click()
    await page.evaluate(() => window.__dockAnims().forEach(a => a.pause()))
    for (let t = 0; t <= 480; t += STEP) {
      await page.evaluate((t) => window.__dockAnims().forEach(a => { a.currentTime = t }), t)
      await shot()
    }
    await page.evaluate(() => window.__dockAnims().forEach(a => a.finish()))
    await sleep(500); await shot(14)
  }
  await shot(14)
  for (const href of ['/tasks', '/sublets', '/market']) await glide(href)
  await ctx.close()
  console.log(`frames: ${n} in ${FRAMES} (${STEP} ms each)`)
}

await browser.close()
await server.stop()
printTable(process.env.VERBOSE === '1' ? rows : rows.filter(r => r.result === 'FAIL'), ['check', 'result', 'detail'])
console.log(`\n${rows.filter(r => r.result === 'PASS').length} passed, ${rows.filter(r => r.result === 'FAIL').length} failed. Screenshots: ${OUT}`)
process.exit(failed ? 1 : 0)
