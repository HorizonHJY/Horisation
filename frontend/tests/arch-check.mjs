// Chromium + mock API. SHOT_DIR stays outside git. EXPORT_CARDS=1 regenerates product PNGs.
import assert from 'node:assert/strict'
import { mkdir } from 'node:fs/promises'
import { ensureServer, loadPlaywright, launchBrowser, mockApi, quietInit, VIEWPORTS } from './smoke-lib.mjs'

const server = await ensureServer()
const browser = await launchBrowser((await loadPlaywright()).chromium)
const out = process.env.SHOT_DIR
if (out) await mkdir(out, { recursive: true })

async function open(route, width, theme, query, expected) {
  const menu = route === 'home'
  const recordVideo = out && process.env.RECORD_ARCH && expected && width === 1440
    ? { dir: out, size: VIEWPORTS[width] } : undefined
  const context = await browser.newContext({ viewport: VIEWPORTS[width], serviceWorkers: 'block', recordVideo })
  await mockApi(context, { loggedIn: menu })
  const page = await context.newPage()
  page.setDefaultTimeout(20000)
  page.on('pageerror', error => console.error(route, width, error.message))
  const loads = new Set()
  page.on('request', r => {
    const m = r.url().match(/\/(spring|summer|autumn|winter)(?:-[^.]+)?\.jsx?($|\?)/)
    if (m) loads.add(m[1])
  })
  await quietInit(page, 'zh', theme)
  await page.goto(`${server.base}/${route}?${query}`)
  const svg = page.locator('.arch-mark')
  await svg.waitFor({ state: 'attached' })
  if (expected) await page.waitForSelector(`[data-season="${expected}"]`, { state: 'attached' })
  await page.evaluate(() => document.fonts.ready)
  assert.equal(await svg.getAttribute('data-season'), expected)
  assert.deepEqual([...loads], expected ? [expected] : [])
  assert.equal(await svg.getAttribute('aria-hidden'), 'true')
  assert.equal(await svg.evaluate(el => getComputedStyle(el).pointerEvents), 'none')
  assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth))
  return { context, page, svg }
}

async function exportCard(page, season) {
  // #96 places the original 160x130 mark at (739,153) at 2.5x. Keep the left panel intact.
  await page.setViewportSize({ width: 1200, height: 630 })
  await page.evaluate(async () => {
    const base = new Image()
    base.src = '/market-og.png'
    await base.decode()
    const mark = document.querySelector('.arch-mark').cloneNode(true)
    document.body.replaceChildren(base, mark)
    document.documentElement.dataset.theme = 'light'
    document.body.style.cssText = 'margin:0;background:#f6f5ef!important;transition:none;height:630px'
    base.style.cssText = 'position:absolute;inset:0'
    mark.style.cssText = 'position:absolute;left:739px;top:153px;width:400px;height:325px;color:var(--brand-arch);background:#f6f5ef'
  })
  await page.screenshot({ path: 'public/market-og-' + season + '.png' })
}

try {
  for (const season of ['spring', 'summer', 'autumn', 'winter']) {
    for (const width of [390, 1440]) for (const route of ['login', 'home']) {
      const menu = route === 'home'
      const theme = menu && width === 1440 ? 'dark' : 'light'
      const { context, page, svg } = await open(route, width, theme, 'holiday=none&season=' + season, season)
      const states = () => svg.evaluate(el => el.getAnimations({ subtree: true }).map(a => a.playState))
      if (menu) {
        assert.deepEqual(await states(), ['paused', 'paused', 'paused'])
        await page.click('.hamburger-btn')
        await page.waitForTimeout(450)
        assert.equal((await svg.boundingBox()).height, 40)
        await page.locator('.logo__home').click({ trial: true })
        if (season === 'summer') assert.equal(await page.locator('.arch-night').isVisible(), theme === 'light')
      } else assert.equal((await svg.boundingBox()).width, width === 390 ? 64 : 96)
      const moving = await states()
      assert.ok(moving.length && moving.every(s => s === 'running'))
      if (page.video()) await page.waitForTimeout(8100)
      if (out && !menu) await page.waitForTimeout(2300)
      if (out) await page.screenshot({ path: `${out}/${season}-${route}-${width}.png`, fullPage: true })
      await page.evaluate(() => {
        Object.defineProperty(document, 'hidden', { value: true, configurable: true })
        document.dispatchEvent(new Event('visibilitychange'))
      })
      await page.waitForSelector('.arch-mark[data-paused]', { state: 'attached' })
      assert.ok((await states()).every(s => s === 'paused'))
      await page.emulateMedia({ reducedMotion: 'reduce' })
      await page.waitForFunction(() => {
        const mark = document.querySelector(".arch-mark")
        return matchMedia("(prefers-reduced-motion: reduce)").matches && !mark.getAnimations({ subtree: true }).length
      })
      assert.deepEqual(await states(), [])
      if (!menu && width === 1440 && process.env.EXPORT_CARDS) await exportCard(page, season)
      await context.close()
      if (page.video()) {
        await page.video().saveAs(`${out}/${season}-${route}.webm`)
        await page.video().delete()
      }
      console.log('OK', season, route, width)
    }
  }
  const redirected = await open('market', 390, 'light', 'holiday=none&season=summer', 'summer')
  await redirected.context.close()
  const handoff = await open('login', 390, 'light', 'holiday=none&next=%2Fmarket%3Fseason%3Dautumn', 'autumn')
  await handoff.context.close()
  console.log('OK market → login preview')
  for (const [route, query] of [['register','holiday=none&season=spring'], ['login','holiday=none&season=none'],
    ['login','holiday=christmas&season=autumn'], ['home','holiday=springFestival&season=summer']]) {
    const { context } = await open(route, 390, 'light', query, null)
    await context.close()
    console.log('OK', route, query)
  }
} finally {
  await browser.close()
  await server.stop()
}
