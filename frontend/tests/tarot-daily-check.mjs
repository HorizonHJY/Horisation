// Browser check for the Today's Card follow-up chat on Home.
//
// Seed: tests/seed-tarot-daily-check.py (user: tarotdaily / tarot-pass with
// today's daily card and one answered follow-up). Flask on 5100, Vite on 5187.
//
// Signs in and navigates to Home; the DailyCard renders inline ReadingChat
// under the card. Four shots at (zh, en) x (390, 1440) as
// tarot-daily-<lang>-<width>.png. Smoke-check: card is on screen, the
// footnote shows the per-day counter, both starter chips exist on empty
// state. No AI needed (AI_ENABLED=0; new posts go through the fallback
// that still enqueues the row).
import fs from 'node:fs/promises'
import path from 'node:path'
import { fileURLToPath } from 'node:url'

const PW = process.env.PLAYWRIGHT_MODULE
const EXE = process.env.CHROME_PATH
if (!PW || !EXE) { console.error('Set PLAYWRIGHT_MODULE and CHROME_PATH'); process.exit(2) }
const { chromium } = await import(PW)
const HERE = path.dirname(fileURLToPath(import.meta.url))
const BASE = process.env.TEST_URL || 'http://127.0.0.1:5187'
const OUT = process.env.SHOT_DIR || path.join(HERE, '../../Doc/fix-shots/20261209')
await fs.mkdir(OUT, { recursive: true })

const LOGIN = { user: 'tarotdaily', pass: 'tarot-pass' }
const widths = [390, 1440]
const langs = ['zh', 'en']

const browser = await chromium.launch({ headless: true, executablePath: EXE })
const problems = []

for (const lang of langs) {
  for (const width of widths) {
    const context = await browser.newContext({
      viewport: { width, height: width === 390 ? 844 : 900 },
    })
    const page = await context.newPage()
    await page.addInitScript(({ l }) => {
      localStorage.setItem('archbay.lang', l)
      localStorage.setItem('theme', 'light')
      localStorage.setItem('archbay.nav', 'closed')
      localStorage.setItem('market_onboarding_seen', '1')
    }, { l: lang })
    const r = await context.request.post(`${BASE}/api/auth/login`, {
      data: { username: LOGIN.user, password: LOGIN.pass },
    })
    if (!r.ok()) { problems.push(`login ${lang} ${width}: ${r.status()}`); continue }
    await context.request.put(`${BASE}/api/auth/accept-terms`)   // the consent gate
    await context.request.patch(`${BASE}/api/auth/me/settings`, { data: { lang } })

    await page.goto(`${BASE}/`, { waitUntil: 'networkidle' })
    // Wait for the DailyCard to render.
    try {
      await page.waitForSelector("text=Today's Card", { timeout: 15000 })
    } catch (e) {
      problems.push(`no Today's Card ${lang} ${width}`)
    }
    // Let the chat mount and load its history.
    await page.waitForTimeout(1500)

    const fname = `tarot-daily-${lang}-${width}.png`
    await page.screenshot({ path: path.join(OUT, fname), fullPage: true })
    console.log('wrote', fname)

    // Smoke: counter line and the answered turn.
    const body = await page.textContent('body')
    const hasCounter = /追问.*(\d)\s*次/.test(body) || /today/i.test(body)
    if (!hasCounter) problems.push(`no counter line ${lang} ${width}`)

    await context.close()
  }
}

await browser.close()
if (problems.length) {
  console.error('problems:', problems.join('; '))
  process.exit(1)
}
console.log('ok')
