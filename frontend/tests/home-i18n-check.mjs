// Home page i18n screenshot check.
// Opens the Home route with the auth session mocked (role=horizon, so the
// language switch is active) and weather/market endpoints returning a small
// deterministic payload. Writes four PNGs: home-i18n-<lang>-<width>.png.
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

const USER = {
  id: 1, username: 'horizon', display_name: 'Horizon',
  role: 'horizon', lang: null, avatar_url: null,
}
const WEATHER = {
  ok: true, city: 'St. Louis',
  temp_f: 58, feels_like_f: 55, feels_like_c: 13,
  label: 'Partly cloudy',
  icon: 'fa-cloud-sun',
  greeting: 'Good morning, {name}',
  sunrise: '2026-12-09T07:10', sunset: '2026-12-09T16:40',
  tomorrow: { label: 'Sunny', high_f: 62, low_f: 40 },
}
const RAIL = {
  ok: true,
  items: [
    { id: 11, title: 'Floor lamp', price: 24, slot: 'hot',
      images: [{ url: 'https://placehold.co/300x300/eee/304e42?text=Lamp' }],
      seller_display: 'Alex', seller_username: 'alex' },
    { id: 12, title: 'Oak chair', price: 45, slot: 'fresh',
      images: [{ url: 'https://placehold.co/300x300/eee/304e42?text=Chair' }],
      seller_display: 'Mia', seller_username: 'mia' },
    { id: 13, title: 'Bookshelf', price: 60, slot: 'rotate',
      images: [{ url: 'https://placehold.co/300x300/eee/304e42?text=Shelf' }],
      seller_display: 'Sam', seller_username: 'sam' },
  ],
}
const DAILY = { ok: true, has_card: false }

async function mock(context) {
  // Playwright evaluates routes in reverse registration order, so register
  // the catch-all first and the specific ones after.
  await context.route('**/api/**', r => r.fulfill({
    status: 200, contentType: 'application/json', body: JSON.stringify({ ok: true }),
  }))
  await context.route('**/api/tarot/daily/**', r => r.fulfill({
    status: 200, contentType: 'application/json', body: JSON.stringify({ ok: true, items: [] }),
  }))
  await context.route('**/api/tarot/daily*', r => r.fulfill({
    status: 200, contentType: 'application/json', body: JSON.stringify(DAILY),
  }))
  await context.route('**/api/market/rail/deck', r => r.fulfill({
    status: 200, contentType: 'application/json', body: JSON.stringify(RAIL),
  }))
  await context.route('**/api/weather/**', r => r.fulfill({
    status: 200, contentType: 'application/json', body: JSON.stringify({ ok: true, days: [] }),
  }))
  await context.route('**/api/weather', r => r.fulfill({
    status: 200, contentType: 'application/json', body: JSON.stringify(WEATHER),
  }))
  await context.route('**/api/auth/check-session', r => r.fulfill({
    status: 200, contentType: 'application/json',
    body: JSON.stringify({ ok: true, logged_in: true, local_dev: false, user: USER }),
  }))
}

const browser = await chromium.launch({ headless: true, executablePath: EXE })
let langToggleProved = false

const only = process.env.ONLY ? JSON.parse(process.env.ONLY) : null
for (const lang of ['zh', 'en']) {
  for (const width of [390, 1440]) {
    if (only && !only.find(p => p[0] === lang && p[1] === width)) continue
    const context = await browser.newContext({
      viewport: { width, height: width === 390 ? 844 : 900 },
    })
    await mock(context)
    const page = await context.newPage()
    await page.addInitScript((l) => {
      localStorage.setItem('archbay.lang', l)
      localStorage.setItem('theme', 'light')
      localStorage.setItem('archbay.nav', 'closed')
      // Guest mode so PageRoute lets us in without a redirect race while the
      // check-session mock is in flight. We layer the signed-in state via the
      // mock itself; AuthProvider promotes guest → user when the mock returns.
      localStorage.setItem('archbay.guest', '1')
    }, lang)

    await page.goto(`${BASE}/`, { waitUntil: 'networkidle' })
    try {
      await page.waitForFunction(() => {
        const t = document.body.innerText || ''
        return /Good (morning|afternoon|evening)|早上好|下午好|晚上好/.test(t)
          && /Today's picks|今日推荐/.test(t)
          && /Quick Access|常用功能/.test(t)
      }, { timeout: 10_000 })
    } catch {
      const t = await page.evaluate(() => document.body.innerText.slice(0, 400))
      console.warn(`wait timed out ${lang} ${width} body:`, t)
    }
    await page.waitForTimeout(800)
    const shot = `home-i18n-${lang}-${width}.png`
    await page.screenshot({ path: path.join(OUT, shot), fullPage: true })
    console.log('wrote', shot)
    await context.close()
  }
}

// One extra context to prove in-place language switch without reload.
{
  const context = await browser.newContext({ viewport: { width: 1440, height: 900 } })
  await mock(context)
  const page = await context.newPage()
  await page.addInitScript(() => localStorage.setItem('archbay.lang', 'en'))
  await page.goto(`${BASE}/`, { waitUntil: 'networkidle' })
  await page.waitForFunction(() =>
    /Good (morning|afternoon|evening)|Today's picks|Quick Access/.test(document.body.innerText),
    { timeout: 10_000 })
  const beforeNav = page.url()
  // Flip via localStorage + dispatch, then click the globe menu.
  await page.evaluate(() => {
    // Use the real control if present.
    const btn = document.querySelector('[aria-label*="language" i], [aria-label*="语言"]')
    if (btn) btn.click()
  })
  await page.waitForTimeout(100)
  const flipped = await page.evaluate(() => {
    const btns = [...document.querySelectorAll('button')]
    const zhBtn = btns.find(b => (b.textContent || '').trim() === '中文')
    if (zhBtn) { zhBtn.click(); return true }
    return false
  })
  if (flipped) {
    await page.waitForFunction(() => /今日推荐|常用功能|早上好|下午好|晚上好/.test(document.body.innerText), { timeout: 5_000 })
    const afterNav = page.url()
    if (afterNav !== beforeNav) throw new Error(`url changed on switch: ${beforeNav} → ${afterNav}`)
    langToggleProved = true
  }
  await context.close()
}

await browser.close()
console.log(langToggleProved ? 'ok (switch verified)' : 'ok (switch not probed via UI control; four shots written)')
