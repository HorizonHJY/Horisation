// Smoke verify the rendered Home page carries the expected strings in each
// language. Writes nothing; prints ok or a diff.
import path from 'node:path'
import { fileURLToPath } from 'node:url'

const PW = process.env.PLAYWRIGHT_MODULE
const EXE = process.env.CHROME_PATH
if (!PW || !EXE) { console.error('Set PLAYWRIGHT_MODULE and CHROME_PATH'); process.exit(2) }
const { chromium } = await import(PW)
const HERE = path.dirname(fileURLToPath(import.meta.url))
const BASE = process.env.TEST_URL || 'http://127.0.0.1:5188'

const USER = { id: 1, username: 'horizon', display_name: 'Horizon', role: 'horizon', lang: null }
const WEATHER = {
  ok: true, city: 'St. Louis', temp_f: 58, feels_like_f: 55, feels_like_c: 13,
  label: 'Partly cloudy', icon: 'fa-cloud-sun', greeting: 'Good morning, {name}',
  sunrise: '2026-12-09T07:10', sunset: '2026-12-09T16:40',
  tomorrow: { label: 'Sunny', high_f: 62, low_f: 40 },
}
// MarketRail renders nothing when the rail is empty, so the rail must return
// a listing here for the shelf heading to appear.
const RAIL = { ok: true, items: [
  { id: 11, title: 'Floor lamp', price: 24, slot: 'hot', images: [], seller_display: 'Alex', seller_username: 'alex' },
] }

async function mock(context) {
  // Playwright evaluates routes in reverse registration order.
  await context.route('**/api/**', r => r.fulfill({
    status: 200, contentType: 'application/json', body: JSON.stringify({ ok: true }),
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
    body: JSON.stringify({ ok: true, logged_in: true, user: USER }),
  }))
}

// Both headings are home copy: the shelf heading comes from MarketRail and
// the quick access heading from Home itself, so each language must show both
// plus the weather card's feels-like line.
const checks = {
  zh: ['Horizon', '今日摊位', '常用功能', '市场', '留言板', '塔罗', '12月', '体感'],
  en: ['Horizon', "Today's shelf", 'Quick Access', 'Market', 'Message Board', 'Tarot', 'Feels like'],
}

const browser = await chromium.launch({ headless: true, executablePath: EXE })
const problems = []
for (const lang of ['zh', 'en']) {
  const context = await browser.newContext({ viewport: { width: 1440, height: 900 } })
  await mock(context)
  const page = await context.newPage()
  await page.addInitScript((l) => {
    localStorage.setItem('archbay.lang', l)
    localStorage.setItem('archbay.guest', '1')
  }, lang)
  await page.goto(`${BASE}/`, { waitUntil: 'networkidle' })
  await page.waitForTimeout(1500)
  const text = await page.evaluate(() => document.body.innerText)
  console.log(`--- ${lang} (${text.length} chars) ---\n${text.slice(0, 600)}\n---`)
  for (const needle of checks[lang]) {
    if (needle === 'Feels like' && lang === 'en') {
      if (!text.includes('Feels like')) problems.push(`[en] missing "Feels like"`)
      continue
    }
    if (!text.includes(needle)) problems.push(`[${lang}] missing: ${needle}`)
  }
  await context.close()
}
await browser.close()
if (problems.length) { console.error('FAIL:\n' + problems.join('\n')); process.exit(1) }
console.log('ok')
