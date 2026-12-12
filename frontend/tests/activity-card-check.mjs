// One-off visual check for the System page activity card at 390 and 1440:
// the three stat numbers must share a bottom edge even when the rate label
// wraps, the card must render in both languages, and no text may sit on a
// same-colour background (contrast guard from the review gate).
//
//   PLAYWRIGHT_MODULE=… CHROME_PATH=… node tests/activity-card-check.mjs
import { VIEWPORTS, collectErrors, ensureServer, json, launchBrowser, loadPlaywright, mockApi, quietInit } from './smoke-lib.mjs'

const { chromium } = await loadPlaywright()
const server = await ensureServer({ port: Number(process.env.SMOKE_PORT || 5203) })
const browser = await launchBrowser(chromium)
const now = Date.now()
const ACTIVITY = {
  ok: true,
  online: [
    { username: 'mia', display_name: 'Mia', last_seen_at: new Date(now - 30_000).toISOString() },
    { username: 'longusernamehere', display_name: 'A rather long display name', last_seen_at: new Date(now - 3 * 3600_000).toISOString() },
  ],
  today: { day: '2026-12-12', draws: 7, reveals: 5 },
  reveal_rate: { days: 7, since: '2026-12-06', draws: 40, reveals: 31, rate: 0.775, series: [] },
}
let failed = 0
for (const lang of ['en', 'zh']) {
  for (const width of [390, 1440]) {
    const context = await browser.newContext({ viewport: VIEWPORTS[width] })
    await mockApi(context)
    await context.route('**/api/admin/activity*', json(ACTIVITY))
    const page = await context.newPage()
    const errs = collectErrors(page)
    await quietInit(page, lang)
    await page.goto(server.base + '/admin/system', { waitUntil: 'networkidle' })
    await page.waitForSelector('[data-testid="activity-stats"]', { timeout: 15_000 })
    const r = await page.evaluate(() => {
      const bottoms = ['draws', 'reveals', 'rate'].map(k => document.querySelector(`[data-testid="activity-stat-${k}"]`).getBoundingClientRect().bottom)
      const labels = [...document.querySelectorAll('[data-testid="activity-stats"] .small')].map(e => e.getBoundingClientRect().height)
      const card = document.querySelector('[data-testid="activity-section"]')
      const cs = getComputedStyle(card.querySelector('.card-body'))
      const fg = getComputedStyle(document.querySelector('[data-testid="activity-stat-rate"]')).color
      return { bottoms, labels, bg: cs.backgroundColor, fg, online: document.querySelectorAll('[data-testid="activity-online"] li').length,
               text: card.innerText.replace(/\s+/g, ' ').slice(0, 160) }
    })
    const spread = Math.max(...r.bottoms) - Math.min(...r.bottoms)
    const ok = spread <= 1 && r.online === 2 && r.bg !== r.fg && errs.pageerrors.length === 0 && errs.consoleErrors.length === 0
    if (!ok) failed++
    console.log(`${lang} ${width}: ${ok ? 'PASS' : 'FAIL'} numbers bottom spread ${spread.toFixed(1)}px, label heights ${r.labels.map(h => Math.round(h)).join('/')}, fg ${r.fg} on ${r.bg}, ${r.online} online rows`)
    if (!ok) console.log('   ', r.text, errs.pageerrors[0] || errs.consoleErrors[0] || '')
    await page.screenshot({ path: `/tmp/activity-card-${lang}-${width}.png`, fullPage: false })
    await context.close()
  }
}
await browser.close(); await server.stop()
process.exit(failed ? 1 : 0)
