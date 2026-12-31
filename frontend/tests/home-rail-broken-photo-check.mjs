// Home → shelf stack: a photo that fails to load shows the placeholder icon,
// centred in the frame, never the browser's broken-image glyph. The other
// cards keep their photos and nothing overflows at 390 / 1440, zh / en,
// light / dark. All API calls are mocked.
//
// Env: PLAYWRIGHT_MODULE, CHROME_PATH, TEST_URL (default :5188), SHOT_DIR
// (optional: writes rail-broken-photo-<lang>-<width>-<theme>.png there; keep
// it outside the repo).
import fs from 'node:fs/promises'
import path from 'node:path'

const PW = process.env.PLAYWRIGHT_MODULE
const EXE = process.env.CHROME_PATH
if (!PW || !EXE) { console.error('Set PLAYWRIGHT_MODULE and CHROME_PATH'); process.exit(2) }
const { chromium } = await import(PW)
const BASE = process.env.TEST_URL || 'http://127.0.0.1:5188'
const OUT = process.env.SHOT_DIR
if (OUT) await fs.mkdir(OUT, { recursive: true })

const item = (id, title, price, slot) => ({
  id, title, price, slot, images: [{ url: `https://photos.test/${id}.svg` }],
  seller_display: 'Alex', seller_username: 'alex',
})
const RAIL = { ok: true, items: [
  item('gone', 'Floor lamp', 24, 'hot'), item('chair', 'Oak chair', 45, 'fresh'), item('shelf', 'Bookshelf', 60, 'rotate'),
] }
const json = (body) => (r) => r.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify(body) })

const browser = await chromium.launch({ headless: true, executablePath: EXE })
const failures = []
async function run(lang, width, theme) {
  const context = await browser.newContext({
    viewport: { width, height: 900 }, deviceScaleFactor: 2, serviceWorkers: 'block',
  })
  await context.route('**/socket.io/**', r => r.abort())
  await context.route('**/api/**', json({ ok: true }))
  await context.route('**/api/market/rail/deck', json(RAIL))
  await context.route('**/api/auth/check-session', json({ ok: true, logged_in: false }))
  await context.route('https://photos.test/**', r => r.request().url().includes('gone')
    ? r.fulfill({ status: 404, body: '' })
    : r.fulfill({ status: 200, contentType: 'image/svg+xml',
      body: '<svg xmlns="http://www.w3.org/2000/svg" width="400" height="500"><rect width="400" height="500" fill="#b9c7b0"/><circle cx="200" cy="250" r="90" fill="#6d8468"/></svg>' }))
  const page = await context.newPage()
  const errors = []
  page.on('pageerror', e => errors.push(String(e)))
  await page.addInitScript(([l, th]) => {
    localStorage.setItem('archbay.lang', l)
    localStorage.setItem('theme', th)
    localStorage.setItem('archbay.guest', '1')
  }, [lang, theme])
  await page.goto(`${BASE}/`, { waitUntil: 'domcontentloaded' })
  const rail = page.locator('.market-rail')
  await rail.waitFor({ timeout: 15_000 })
  await rail.scrollIntoViewIfNeeded()
  await page.waitForTimeout(1200)
  const m = await page.evaluate(() => {
    const [first, second] = document.querySelectorAll('.swipe-face__photo')
    const icon = first.querySelector('.placeholder-icon')
    const mid = (r) => [r.left + r.width / 2, r.top + r.height / 2]
    let off = null
    if (icon) {
      const a = mid(first.getBoundingClientRect()), b = mid(icon.getBoundingClientRect())
      off = Math.max(Math.abs(a[0] - b[0]), Math.abs(a[1] - b[1]))
    }
    return {
      brokenImgs: first.querySelectorAll('img').length, icon: !!icon, off,
      iconSize: icon ? parseFloat(getComputedStyle(icon).fontSize) : 0,
      slotLabel: !!first.querySelector('.swipe-face__slot'),
      secondLoaded: (second.querySelector('img.framed-photo')?.naturalWidth || 0) > 0,
      overflow: document.documentElement.scrollWidth - document.documentElement.clientWidth,
    }
  })
  const check = (ok, msg) => { if (!ok) failures.push(`${lang}@${width} ${theme}: ${msg}`) }
  check(m.brokenImgs === 0, 'broken <img> still in the frame')
  check(m.icon && m.off <= 1 && m.iconSize > 24, `placeholder icon missing, off-centre or tiny (${m.off}, ${m.iconSize}px)`)
  check(m.slotLabel, 'slot label lost')
  check(m.secondLoaded, 'a good photo did not load')
  check(m.overflow <= 0, `page overflow ${m.overflow}px`)
  check(errors.length === 0, `page errors: ${errors.join(' | ')}`)
  if (OUT) await rail.screenshot({ path: path.join(OUT, `rail-broken-photo-${lang}-${width}-${theme}.png`) })
  await context.close()
}
const cases = ['zh', 'en'].flatMap(l => [390, 1440].flatMap(w => ['light', 'dark'].map(t => [l, w, t])))
await Promise.all(cases.map(c => run(...c)))
await browser.close()
if (failures.length) { console.error('FAIL\n' + failures.join('\n')); process.exit(1) }
console.log(`ok (${cases.length} cases)`)
