// Market, My Listings: the review form right after a sale, and the to-review
// list behind its own chip; on a phone and a desktop, light and dark.
// Mocked API (chat-fixtures.mjs) and socket (fake-socket-io.js).
// Env: PLAYWRIGHT_MODULE, TEST_URL, SHOT_DIR as in smoke-lib.mjs; BROWSER=chromium|webkit
import fs from 'node:fs/promises'
import path from 'node:path'
import os from 'node:os'
import { ensureServer, json, launchBrowser, loadPlaywright, quietInit, sleep } from './smoke-lib.mjs'
import { ME, mockChat } from './chat-fixtures.mjs'

const BROWSER = process.env.BROWSER || 'chromium'
const OUT = path.resolve(process.env.SHOT_DIR || path.join(os.tmpdir(), 'market-review'), `market-review-${BROWSER}`)
await fs.mkdir(OUT, { recursive: true })
const pw = await loadPlaywright()
const { base, stop } = await ensureServer()
const browser = await launchBrowser(pw[BROWSER] || pw.default[BROWSER])
let passed = 0
const failures = []
const PHOTOS = { desk: 'owl', chair: 'bear', bike: 'fox' }       // the lamp has none
const photo = (id) => PHOTOS[id] ? `/avatars/${PHOTOS[id]}.png` : null

for (const { name, width, height, touch, theme, lang } of [
  { name: 'iphone-light', width: 390, height: 844, touch: true, theme: 'light', lang: 'zh' },
  { name: 'iphone-dark', width: 390, height: 844, touch: true, theme: 'dark', lang: 'zh' },
  { name: 'iphone-small', width: 320, height: 568, touch: true, theme: 'light', lang: 'en' },
  { name: 'desktop-light', width: 1440, height: 900, touch: false, theme: 'light', lang: 'zh' },
  { name: 'desktop-dark', width: 1440, height: 900, touch: false, theme: 'dark', lang: 'zh' },
]) {
  const check = (ok, what) => { if (ok) passed++; else failures.push(`${BROWSER} ${name}: ${what}`) }
  const context = await browser.newContext({ viewport: { width, height }, hasTouch: touch, isMobile: touch, deviceScaleFactor: touch ? 2 : 1, serviceWorkers: 'block' })
  const mock = await mockChat(context)
  const now = new Date().toISOString()
  const get = (route, answer) => context.route(route, r => r.request().method() === 'GET' ? json(answer())(r) : r.fallback())
  await get('**/api/market/my', () => ({ ok: true, listings: Object.values(mock.listings).filter(l => l.seller_username === ME).map(l => ({
    ...l, description: '', category: 'furniture', condition: 'used_6m', delivery_type: 'pickup', pickup_available: true, created_at: now, updated_at: now,
    images: photo(l.id) ? [{ id: l.id, url: photo(l.id) }] : [] })) }))
  await get('**/api/market/my/funnel', () => ({ ok: true, funnels: {} }))
  await get('**/api/market/listings/*/buyers', () => ({ ok: true, buyers: [{ username: 'leo', display_name: 'Leo', avatar_url: null, reason: 'chat' }] }))
  await get('**/api/market/deals/pending', () => ({ ok: true, deals: mock.answer('GET', '/api/market/deals/pending').deals.map(d => ({
    ...d, other_display: d.other === 'leo' ? 'Leo' : 'Mia', counterpart: { username: d.other, display_name: d.other === 'leo' ? 'Leo' : 'Mia' }, thumb: photo(d.listing_id) })) }))
  mock.sell('bike', ME)                                            // Mia sold me her bike: one review to write

  const page = await context.newPage()
  page.setDefaultTimeout(8000)
  const errors = []
  page.on('console', m => { if (m.type() === 'error' && !/Failed to load resource|interactive-widget/.test(m.text())) errors.push(m.text()) })
  page.on('pageerror', e => errors.push(String(e)))
  await quietInit(page, lang, theme)
  const shot = async (what) => { await sleep(200); await page.screenshot({ path: path.join(OUT, `${name}-${what}.png`) }) }
  const press = (sel) => touch ? sel.tap() : sel.click()
  const chips = page.locator('.cat-chips .cat-chip')
  const rows = page.locator('.card > .fr-deal')
  const form = page.locator('.modal .mk-review')
  const reviews = () => mock.calls.filter(c => c[1].endsWith('/review'))
  const closed = () => page.waitForSelector('.modal', { state: 'detached' })
  const sell = async (title) => {
    await press(page.locator('.market-card', { hasText: title }).locator('.market-card__btn:has(.fa-check-circle)'))
    await press(page.locator('.modal-body button', { hasText: 'Leo' }))
    await press(page.locator('.modal-footer .btn-primary'))
    await form.waitFor()
  }
  const fits = async (what) => check(await page.evaluate(() => document.documentElement.scrollWidth <= document.documentElement.clientWidth), `${what}: the page is wider than the screen`)

  try {
    await page.goto(base + '/market?tab=mylistings', { waitUntil: 'networkidle' })
    await chips.nth(3).waitFor()
    check(await chips.nth(3).locator('.radio-inputs__badge').textContent() === '1', 'the chip does not count the bike')
    await fits('the listings')
    await shot('1-listings')

    // Sold: the form is there at once, in the dialog that asked for the buyer.
    await sell('实木书桌')
    check(await page.locator('.modal').count() === 1, 'two dialogs are open')
    check((await form.textContent()).includes('Leo') && await page.locator('.modal-header .fa-circle-check').count() === 1, 'the form does not say who, or that it is sold')
    if (touch) check(await form.locator('button').evaluateAll(b => b.every(x => x.getBoundingClientRect().height >= 44)), 'a button in the form is under 44px')
    await shot('2-review')
    await page.mouse.click(4, 4)
    check(await form.count() === 1, 'a tap beside the form loses it')
    await press(form.locator('.btn-outline-secondary').last())      // Skip
    await closed()
    check(reviews().length === 0, 'Skip sent a review')

    // Skipped, so it waits with the bike.
    await page.waitForFunction(() => document.querySelector('.cat-chips .radio-inputs__badge')?.textContent === '2')
    await press(chips.nth(3))
    await rows.nth(1).waitFor()
    check(await page.locator('.market-card, .market-mine-bar').count() === 0, 'the listings still show under the to-review list')
    await page.waitForFunction(() => {
      const i = [...document.querySelectorAll('.card > .fr-deal img')]
      return i.length === 2 && i.every(x => x.naturalWidth > 0)
    })
    if (touch) check(await rows.locator('.btn').evaluateAll(b => b.every(x => x.getBoundingClientRect().height >= 44)), 'a review button is under 44px')
    await fits('the to-review list')
    await shot('3-to-review')

    for (const left of [1, 0]) {
      await press(rows.first().locator('.btn'))
      await form.waitFor()
      check(await page.locator('.modal-header').count() === 0, 'an older deal says sold again')
      await press(form.locator('button[type=submit]'))
      await closed()
      await page.waitForFunction(n => document.querySelectorAll('.card > .fr-deal').length === n, left)
    }
    check(reviews().length === 2, `${reviews().length} reviews sent for two deals`)
    await page.locator('.market-card').first().waitFor()
    check(await chips.count() === 3 && await chips.first().evaluate(c => c.classList.contains('is-on')), 'after the last review the page does not go back to all listings')

    // And a sale reviewed on the spot leaves nothing waiting, and the listings where they were.
    await sell('阅读椅')
    await chips.nth(3).waitFor()
    check(await page.locator('.market-card').count() > 0, 'a new sale opens the to-review list by itself')
    await press(form.locator('button[type=submit]'))
    await closed()
    await sleep(300)
    check(reviews().length === 3 && await chips.count() === 3, 'a deal reviewed on the spot still waits')
  } catch (e) {
    failures.push(`${BROWSER} ${name}: stopped: ${e.message.split('\n')[0]}`)
    await shot('failed').catch(() => {})
  }
  check(errors.length === 0, `console: ${errors.slice(0, 3).join(' | ')}`)
  await context.close()
}

await browser.close()
await stop()
const annotate = (kind, text) => console.log(process.env.GITHUB_ACTIONS ? `::${kind}::${text}` : text)
for (const f of failures) annotate('error', f)
annotate('notice', `market-review ${BROWSER}: ${passed} passed, ${failures.length} failed`)
process.exit(failures.length ? 1 : 0)
