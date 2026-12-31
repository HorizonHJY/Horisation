// Home → Market rail placement check.
// One DOM order at every width: the weather card, the daily card, the poll,
// then the shelf — and the page never widens. The shelf is one fanned stack
// (StallStack) linking to /market/swipe.
// Writes home-rail-<lang>-<width>.png and prints the measurements.
//
// Env: PLAYWRIGHT_MODULE, CHROME_PATH, TEST_URL (default :5188), SHOT_DIR
import fs from 'node:fs/promises'
import path from 'node:path'
import { fileURLToPath } from 'node:url'

const PW = process.env.PLAYWRIGHT_MODULE
const EXE = process.env.CHROME_PATH
if (!PW || !EXE) { console.error('Set PLAYWRIGHT_MODULE and CHROME_PATH'); process.exit(2) }
const { chromium } = await import(PW)
const HERE = path.dirname(fileURLToPath(import.meta.url))
const BASE = process.env.TEST_URL || 'http://127.0.0.1:5188'
const OUT = process.env.SHOT_DIR || path.resolve(HERE, '../../Doc/fix-shots/20261209')
await fs.mkdir(OUT, { recursive: true })

const USER = { id: 1, username: 'horizon', display_name: 'Horizon', role: 'horizon', lang: null, avatar_url: null }
const WEATHER = {
  wmo: 2, wind_speed_kmh: 12, wind_gusts_kmh: 20,
  ok: true, city: 'St. Louis', temp_f: 58, feels_like_f: 55, feels_like_c: 13,
  label: 'Partly cloudy', icon: 'fa-cloud-sun', greeting: 'Good morning, {name}',
  sunrise: '2026-12-09T07:10', sunset: '2026-12-09T16:40',
  tomorrow: { label: 'Sunny', high_f: 62, low_f: 40 },
}
const img = (t) => [{ url: `https://placehold.co/300x300/eee/304e42?text=${t}` }]
const RAIL = { ok: true, items: [
  { id: 11, title: 'Floor lamp', price: 24, slot: 'hot',    images: img('Lamp'),  seller_display: 'Alex', seller_username: 'alex' },
  { id: 12, title: 'Oak chair',  price: 45, slot: 'fresh',  images: img('Chair'), seller_display: 'Mia',  seller_username: 'mia' },
  { id: 13, title: 'Bookshelf',  price: 60, slot: 'rotate', images: img('Shelf'), seller_display: 'Sam',  seller_username: 'sam' },
] }
const DAILY = { ok: true, daily: {
  day: '2026-12-22', card: { id: 1, name: 'The Sun', name_zh: '太阳', img: '', arcana: 'major' },
  upright: true, text: 'today', source: 'fallback', revealed: false,
} }
// A poll and daily card make the new module order non-vacuous.
const POLL = { ok: true, poll: {
  id: 7, question: 'Which night suits a potluck?', remaining_seconds: 86_400,
  total_votes: 0, my_vote: null, counts_visible: false,
  options: [{ id: 1, text: 'Friday' }, { id: 2, text: 'Saturday' }],
} }

async function mock(context) {
  const json = (body) => (r) => r.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify(body) })
  await context.route('**/api/**', json({ ok: true }))
  await context.route('**/api/tarot/daily/followups', json({ ok: true, day: '2026-12-22', followups: [], quota: { used: 0, limit: 3, remaining: 3 } }))
  await context.route('**/api/tarot/daily/reveal', json({ ok: true }))
  await context.route('**/api/tarot/daily/**', json({ ok: true, items: [] }))
  await context.route('**/api/tarot/daily*', json(DAILY))
  await context.route('**/api/market/rail/deck', json(RAIL))
  await context.route('**/api/polls/current', json(POLL))
  await context.route('**/api/weather/**', json({ ok: true, days: [] }))
  await context.route('**/api/weather', json(WEATHER))
  await context.route('**/api/auth/check-session', json({ ok: true, logged_in: true, local_dev: false, user: USER }))
  await context.route('https://placehold.co/**', r => r.fulfill({
    status: 200, contentType: 'image/svg+xml',
    body: '<svg xmlns="http://www.w3.org/2000/svg" width="300" height="300"><rect width="300" height="300" fill="#e6e1d8"/></svg>',
  }))
}

const browser = await chromium.launch({ headless: true, executablePath: EXE })
const failures = []
const report = []

for (const lang of ['zh', 'en']) {
  for (const width of [390, 1440]) {
    const context = await browser.newContext({ viewport: { width, height: width === 390 ? 844 : 900 } })
    await mock(context)
    const page = await context.newPage()
    // socket.io polling hits the Vite proxy with no Flask behind it and logs
    // a generic "Failed to load resource" — not a page error, so it is dropped.
    const errors = []
    const badUrls = []
    page.on('response', r => { if (r.status() >= 400 && !r.url().includes('/socket.io/')) badUrls.push(`${r.status()} ${r.url()}`) })
    page.on('console', m => { if (m.type() === 'error' && !/Failed to load resource/.test(m.text())) errors.push(m.text()) })
    page.on('pageerror', e => errors.push(String(e)))
    await page.addInitScript((l) => {
      localStorage.setItem('archbay.lang', l)
      localStorage.setItem('theme', 'light')
      localStorage.setItem('archbay.nav', 'closed')
      localStorage.setItem('archbay.guest', '1')
    }, lang)
    await page.goto(`${BASE}/`, { waitUntil: 'networkidle' })
    await page.waitForSelector('.home-stack > .market-rail .swipe-card--0', { timeout: 10_000 })
    await page.waitForSelector('.home-stack > .home-weather .awc-section .awc-card', { timeout: 10_000 })
    await page.waitForSelector('.home-stack > .poll-card', { timeout: 10_000 })
    await page.waitForSelector('.home-stack > .card .tarot-flip', { timeout: 10_000 })
    await page.waitForTimeout(500)

    const m = await page.evaluate(() => {
      const top = (el) => Math.round(el.getBoundingClientRect().top + window.scrollY)
      const bottom = (el) => Math.round(el.getBoundingClientRect().bottom + window.scrollY)
      const stack = document.querySelector('.home-stack')
      const hero = stack.querySelector('.home-weather')
      const rail = stack.querySelector('.market-rail')
      const poll = stack.querySelector('.poll-card')
      const dailyCard = stack.querySelector('.tarot-flip')?.closest('.card')
      const rowGap = parseFloat(getComputedStyle(stack).rowGap) || 0
      const top0 = rail.querySelector('.swipe-card--0')
      const first = top0.querySelector('.swipe-face__price')
      const seller = top0.querySelector('.swipe-face__seller')
      const visible = (el) => {
        const r = el.getBoundingClientRect()
        const tr = top0.getBoundingClientRect()
        return r.width > 0 && r.height > 0 && r.left >= tr.left - 1 && r.right <= tr.right + 1
      }
      return {
        heroBottom: bottom(hero),
        pollTop: top(poll), pollBottom: bottom(poll),
        railTop: top(rail), railBottom: bottom(rail),
        dailyTop: dailyCard ? top(dailyCard) : null,
        dailyBottom: dailyCard ? bottom(dailyCard) : null,
        railIsLast: stack.lastElementChild === rail,
        rowGap,
        gapAfterHero: dailyCard ? top(dailyCard) - bottom(hero) : null,
        gapAfterDaily: dailyCard ? top(poll) - bottom(dailyCard) : null,
        gapAfterPoll: top(rail) - bottom(poll),
        railTitleTag: rail.querySelector('.home-title')?.tagName || null,
        hasRailSub: !!rail.querySelector('.market-rail__sub'),
        hasIllus: !!document.querySelector('.awc-card'),
        hasTempBig: !!document.querySelector('.awc-temp'),
        hasFeels: !!document.querySelector('.awc-small'),
        hasTrendToggle: !!document.querySelector('.wg-trend-toggle'),
        hasLinks: !!stack.querySelector('.home-links'),
        h1Count: document.querySelectorAll('h1').length,
        stackHref: top0.getAttribute('href'),
        priceText: first.textContent, priceVisible: visible(first),
        sellerText: seller.textContent, sellerVisible: visible(seller),
        docScrollW: document.documentElement.scrollWidth,
        docClientW: document.documentElement.clientWidth,
        bodyScrollW: document.body.scrollWidth,
        mainScroll: (() => { const main = rail.closest('main') || rail.parentElement; return [main.scrollWidth, main.clientWidth] })(),
      }
    })

    const check = (cond, msg) => { if (!cond) failures.push(`${lang}@${width}: ${msg}`) }
    check(m.docScrollW <= m.docClientW, `page overflow ${m.docScrollW} > ${m.docClientW}`)
    check(m.bodyScrollW <= m.docClientW, `body overflow ${m.bodyScrollW} > ${m.docClientW}`)
    check(m.priceVisible && m.sellerVisible, 'price/seller not visible on first card')
    // Shared at both widths: greeting + weather → daily tarot → poll → shelf,
    // with one module gap between each block.
    check(m.dailyTop !== null, 'daily tarot card not rendered')
    check(m.dailyTop === null || m.heroBottom <= m.dailyTop, `weather block bottom (${m.heroBottom}) not above daily card (${m.dailyTop})`)
    check(m.dailyBottom === null || m.dailyBottom <= m.pollTop, `daily card bottom (${m.dailyBottom}) not above poll (${m.pollTop})`)
    check(m.pollBottom <= m.railTop, `poll bottom (${m.pollBottom}) not above rail (${m.railTop})`)
    check(m.railIsLast, 'the shelf is not the last module')
    check(m.rowGap === 32, `module gap token is ${m.rowGap}px, expected 32px`)
    check(m.gapAfterHero === null || Math.abs(m.gapAfterHero - m.rowGap) <= 1,
      `weather→daily gap ${m.gapAfterHero}px != module gap ${m.rowGap}px`)
    check(m.gapAfterDaily === null || Math.abs(m.gapAfterDaily - m.rowGap) <= 1,
      `daily→poll gap ${m.gapAfterDaily}px != module gap ${m.rowGap}px`)
    check(Math.abs(m.gapAfterPoll - m.rowGap) <= 1,
      `poll→rail gap ${m.gapAfterPoll}px != module gap ${m.rowGap}px`)
    check(m.hasIllus, 'weather illustration box missing')
    check(m.hasTempBig, 'large temperature missing')
    check(m.hasFeels, 'feels-like line missing')
    check(m.hasTrendToggle, '30-day trend toggle missing')
    check(!m.hasLinks, 'old text link row still rendered')
    check(!m.hasRailSub, 'rail subtitle still rendered')
    check(m.railTitleTag === 'H2', `rail title tag ${m.railTitleTag}`)
    check(m.h1Count === 1, `expected exactly one h1, found ${m.h1Count}`)
    check(m.stackHref === '/market/swipe', `stack links to ${m.stackHref}`)
    check(errors.length === 0, `console errors: ${errors.join(' | ')}`)
    check(badUrls.length === 0, `failed requests: ${badUrls.join(' | ')}`)

    report.push({ lang, width, ...m, errors, badUrls })
    const shot = `home-rail-${lang}-${width}.png`
    await page.screenshot({ path: path.join(OUT, shot), fullPage: true })
    if (width === 390) {
      await page.evaluate(() => document.querySelector('.market-rail').scrollIntoView({ block: 'start' }))
      await page.screenshot({ path: path.join(OUT, `home-rail-${lang}-390-strip.png`), fullPage: false })
      // The fan: open down here, folded once back up at the weather, open again.
      for (const [y, open] of [[1e4, true], [0, false], [1e4, true]]) {
        await page.evaluate(top => window.scrollTo({ top, behavior: 'instant' }), y)
        await page.waitForTimeout(800)
        const [seen, turn] = await page.evaluate(() => [
          !!document.querySelector('.stall-stack.is-seen'),
          getComputedStyle(document.querySelector('.stall-stack .swipe-card--1')).transform.split(',')[1] > 0.01,
        ])
        check(seen === open && turn === open, `fan at ${y ? 'the bottom' : 'the top'}: is-seen ${seen}, turned ${turn}`)
      }
    }
    await context.close()
  }
}

await browser.close()
for (const r of report) console.log(JSON.stringify(r))
if (failures.length) { console.error('FAIL\n' + failures.join('\n')); process.exit(1) }
console.log('ok')
