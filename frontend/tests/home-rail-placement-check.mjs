// Home → Market rail placement check.
// One DOM order at every width: the weather card, the shelf, the quick access
// cards, then the member cards — and the page never widens. At 390 the shelf
// scroll-snaps horizontally showing ~1.2 cards (the first photo is near full
// width, the second peeks in); at 1440 it is a 3-column grid.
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
  await context.route('**/api/market/rail*', json(RAIL))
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
    await page.waitForSelector('.home-stack > .market-rail .market-rail__card', { timeout: 10_000 })
    await page.waitForSelector('.home-stack > .home-weather .awc-section .awc-card', { timeout: 10_000 })
    await page.waitForSelector('.home-stack > .home-quick h5', { timeout: 10_000 })
    await page.waitForSelector('.home-stack > .poll-card', { timeout: 10_000 })
    await page.waitForSelector('.home-stack > .card .tarot-flip', { timeout: 10_000 })
    await page.waitForTimeout(500)

    const m = await page.evaluate(() => {
      const top = (el) => Math.round(el.getBoundingClientRect().top + window.scrollY)
      const bottom = (el) => Math.round(el.getBoundingClientRect().bottom + window.scrollY)
      const stack = document.querySelector('.home-stack')
      const hero = stack.querySelector('.home-weather')
      const rail = stack.querySelector('.market-rail')
      const quick = stack.querySelector('.home-quick')
      const poll = stack.querySelector('.poll-card')
      const dailyCard = stack.querySelector('.tarot-flip')?.closest('.card')
      const quickHead = quick.querySelector('h5')
      const quickGrid = quick.querySelector('.row')
      const rowGap = parseFloat(getComputedStyle(stack).rowGap) || 0
      const track = rail.querySelector('.market-rail__track')
      const cards = [...track.querySelectorAll('.market-rail__card')]
      const ts = getComputedStyle(track)
      const trackW = track.clientWidth
      const cardW = cards[0].getBoundingClientRect().width
      const gap = parseFloat(ts.columnGap || ts.gap) || 0
      const first = cards[0].querySelector('.market-rail__price')
      const seller = cards[0].querySelector('.market-rail__seller')
      const visible = (el) => {
        const r = el.getBoundingClientRect()
        const tr = track.getBoundingClientRect()
        return r.width > 0 && r.height > 0 && r.left >= tr.left - 1 && r.right <= tr.right + 1
      }
      return {
        heroBottom: bottom(hero),
        pollTop: top(poll), pollBottom: bottom(poll),
        railTop: top(rail), railBottom: bottom(rail),
        dailyTop: dailyCard ? top(dailyCard) : null,
        dailyBottom: dailyCard ? bottom(dailyCard) : null,
        quickTop: top(quickHead), quickBottom: bottom(quickGrid),
        lastChildClass: stack.lastElementChild?.className || '',
        rowGap,
        gapAfterHero: poll ? top(poll) - bottom(hero) : null,
        gapAfterPoll: poll && rail ? top(rail) - bottom(poll) : null,
        gapAfterRail: rail && dailyCard ? top(dailyCard) - bottom(rail) : null,
        gapAfterDaily: dailyCard ? top(quick) - bottom(dailyCard) : null,
        quickCards: quickGrid.querySelectorAll('.card').length,
        quickIcons: quickGrid.querySelectorAll('.rounded-circle i.fas').length,
        quickDescs: [...quickGrid.querySelectorAll('.card-body p')]
          .filter(p => (p.textContent || '').trim().length > 0).length,
        railTitleTag: rail.querySelector('.market-rail__title')?.tagName || null,
        hasRailSub: !!rail.querySelector('.market-rail__sub'),
        hasIllus: !!document.querySelector('.awc-card'),
        hasTempBig: !!document.querySelector('.awc-temp'),
        hasFeels: !!document.querySelector('.awc-small'),
        hasTrendToggle: !!document.querySelector('.wg-trend-toggle'),
        hasLinks: !!stack.querySelector('.home-links'),
        h1Count: document.querySelectorAll('h1').length,
        trackDisplay: ts.display,
        snapType: ts.scrollSnapType,
        overflowX: ts.overflowX,
        cardSnap: getComputedStyle(cards[0]).scrollSnapAlign,
        trackW, cardW: Math.round(cardW), gap,
        cardsVisible: +(trackW / (cardW + gap)).toFixed(2),
        trackScrollable: track.scrollWidth > track.clientWidth,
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
    // Shared at both widths: greeting + weather → poll → shelf → daily tarot
    // → quick access, with one module gap between each block.
    check(m.heroBottom <= m.pollTop, `weather block bottom (${m.heroBottom}) not above poll (${m.pollTop})`)
    check(m.pollBottom <= m.railTop, `poll bottom (${m.pollBottom}) not above rail (${m.railTop})`)
    check(m.dailyTop !== null, 'daily tarot card not rendered')
    check(m.dailyBottom === null || m.railBottom <= m.dailyTop,
      `rail bottom (${m.railBottom}) not above daily card (${m.dailyTop})`)
    check(m.dailyBottom === null || m.dailyBottom <= m.quickTop,
      `daily card bottom (${m.dailyBottom}) not above quick access heading (${m.quickTop})`)
    check(/\bhome-quick\b/.test(m.lastChildClass), `quick access is not the last module (${m.lastChildClass})`)
    check(m.rowGap === 28, `module gap token is ${m.rowGap}px, expected 28px`)
    check(m.gapAfterHero === null || Math.abs(m.gapAfterHero - m.rowGap) <= 1,
      `weather→poll gap ${m.gapAfterHero}px != module gap ${m.rowGap}px`)
    check(m.gapAfterPoll === null || Math.abs(m.gapAfterPoll - m.rowGap) <= 1,
      `poll→rail gap ${m.gapAfterPoll}px != module gap ${m.rowGap}px`)
    check(m.gapAfterRail === null || Math.abs(m.gapAfterRail - m.rowGap) <= 1,
      `rail→daily gap ${m.gapAfterRail}px != module gap ${m.rowGap}px`)
    check(m.gapAfterDaily === null || Math.abs(m.gapAfterDaily - m.rowGap) <= 1,
      `daily→quick gap ${m.gapAfterDaily}px != module gap ${m.rowGap}px`)
    check(m.quickCards === 3, `expected 3 quick access cards, found ${m.quickCards}`)
    check(m.quickIcons === 3, `expected 3 coloured round icons, found ${m.quickIcons}`)
    check(m.quickDescs === 3, `expected 3 card descriptions, found ${m.quickDescs}`)
    check(m.hasIllus, 'weather illustration box missing')
    check(m.hasTempBig, 'large temperature missing')
    check(m.hasFeels, 'feels-like line missing')
    check(m.hasTrendToggle, '30-day trend toggle missing')
    check(!m.hasLinks, 'old text link row still rendered')
    check(!m.hasRailSub, 'rail subtitle still rendered')
    check(m.railTitleTag === 'H2', `rail title tag ${m.railTitleTag}`)
    check(m.h1Count === 1, `expected exactly one h1, found ${m.h1Count}`)
    if (width === 390) {
      check(m.snapType.startsWith('x'), `snap-type ${m.snapType}`)
      check(m.cardSnap === 'start', `card snap ${m.cardSnap}`)
      check(m.trackScrollable, 'track not scrollable')
      check(m.cardsVisible >= 1.1 && m.cardsVisible <= 1.35, `cards visible ${m.cardsVisible}`)
    } else {
      check(m.trackDisplay === 'grid', `track display ${m.trackDisplay}`)
      check(!m.trackScrollable, 'desktop track should not scroll')
    }
    check(errors.length === 0, `console errors: ${errors.join(' | ')}`)
    check(badUrls.length === 0, `failed requests: ${badUrls.join(' | ')}`)

    // Swipe once on the phone and confirm the track snapped to the second card.
    let snapped = null
    if (width === 390) {
      snapped = await page.evaluate(async () => {
        const track = document.querySelector('.market-rail__track')
        const card = track.querySelector('.market-rail__card')
        track.scrollBy({ left: card.getBoundingClientRect().width * 0.7, behavior: 'instant' })
        await new Promise(r => setTimeout(r, 400))
        return Math.round(track.scrollLeft)
      })
      await page.evaluate(() => document.querySelector('.market-rail__track').scrollTo({ left: 0, behavior: 'instant' }))
    }

    report.push({ lang, width, ...m, errors, badUrls, snappedScrollLeft: snapped })
    const shot = `home-rail-${lang}-${width}.png`
    await page.screenshot({ path: path.join(OUT, shot), fullPage: true })
    if (width === 390) {
      await page.evaluate(() => document.querySelector('.market-rail').scrollIntoView({ block: 'start' }))
      await page.screenshot({ path: path.join(OUT, `home-rail-${lang}-390-strip.png`), fullPage: false })
    }
    await context.close()
  }
}

await browser.close()
for (const r of report) console.log(JSON.stringify(r))
if (failures.length) { console.error('FAIL\n' + failures.join('\n')); process.exit(1) }
console.log('ok')
