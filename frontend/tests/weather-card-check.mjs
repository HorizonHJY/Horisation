import assert from 'node:assert/strict'
import { mkdirSync } from 'node:fs'
import {
  REPO,
  VIEWPORTS,
  ensureServer,
  launchBrowser,
  loadPlaywright,
  mockApi,
  quietInit,
  collectErrors,
} from './smoke-lib.mjs'
import { mockWeather } from './weather-fixtures.mjs'

const dir = REPO + '/Doc/fix-shots/20261222-weather-card'
const server = await ensureServer()
const browser = await launchBrowser((await loadPlaywright()).chromium)
mkdirSync(dir, { recursive: true })

// Sample the rendered gradient and button underneath each hidden text run.
async function inspect(page, count) {
  const cards = page.locator('.awc-card')
  await page.locator('.awc-unit').first().waitFor()
  assert.equal(await cards.count(), count)
  await page.evaluate(() => document.fonts.ready)
  await page.mouse.move(0, 0)
  const screenshot = await page.screenshot({
    fullPage: true,
    style: '.awc-text, .awc-text * {color:transparent!important;text-shadow:none!important}',
  })
  const minimum = await page.evaluate(async (png) => {
    const img = new Image()
    img.src = 'data:image/png;base64,' + png
    await img.decode()
    const canvas = document.createElement('canvas')
    canvas.width = img.width
    canvas.height = img.height
    const ctx = canvas.getContext('2d')
    ctx.drawImage(img, 0, 0)
    const lum = (rgb) =>
      rgb.reduce((sum, v, i) => {
        const n = v / 255
        return (
          sum + [0.2126, 0.7152, 0.0722][i] * (n <= 0.04045 ? n / 12.92 : ((n + 0.055) / 1.055) ** 2.4)
        )
      }, 0.05)
    let min = Infinity
    if (document.documentElement.scrollWidth > innerWidth) throw Error('horizontal overflow')
    for (const card of document.querySelectorAll('.awc-card')) {
      const icon = card.querySelector('.awc-icon').getBoundingClientRect()
      for (const e of card.querySelectorAll('.awc-head,.awc-foot')) {
        const r = e.getBoundingClientRect()
        if (r.right > icon.left && r.top < icon.bottom && r.left < icon.right && r.bottom > icon.top)
          throw Error('icon overlap ' + card.dataset.scene)
      }
      for (const e of card.querySelectorAll('.awc-head,.awc-small,.awc-temp,.awc-unit,.awc-city')) {
        const r = e.getBoundingClientRect()
        const [red, green, blue, alpha = 1] = getComputedStyle(e)
          .color.match(/[\d.]+/g)
          .map(Number)
        for (const x of [0.15, 0.5, 0.85]) {
          const bg = Array.from(
            ctx.getImageData(r.left + scrollX + r.width * x, r.top + scrollY + r.height / 2, 1, 1).data,
          ).slice(0, 3)
          const fg = [red, green, blue].map((v, i) => v * alpha + bg[i] * (1 - alpha))
          const ratio = lum(fg) / lum(bg)
          min = Math.min(min, Math.max(ratio, 1 / ratio))
        }
      }
      for (const el of card.querySelectorAll('use,[fill^="url"]')) {
        const id = el.getAttribute('href')?.slice(1) ?? el.getAttribute('fill').slice(5, -1)
        if (document.querySelectorAll('#' + CSS.escape(id)).length !== 1)
          throw Error('SVG reference ' + id)
      }
    }
    return min
  }, screenshot.toString('base64'))
  assert(minimum >= 4.5, 'contrast ' + minimum)
  console.log(page.url(), minimum)
  if (page.viewportSize().width === 1440) {
    await cards.first().hover()
    await page.waitForTimeout(850)
    assert(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth))
  }
  await page.emulateMedia({ reducedMotion: 'reduce' })
  assert(
    await cards.evaluateAll((nodes) => nodes.every((c) => !c.getAnimations({ subtree: true }).length)),
  )
  await page.mouse.move(0, 0)
  await page.emulateMedia({ reducedMotion: 'no-preference' })
}
try {
  for (const width of [390, 1440])
    for (const lang of ['en', 'zh'])
      for (const theme of ['light', 'dark']) {
        const context = await browser.newContext({ viewport: VIEWPORTS[width] })
        await mockApi(context)
        await mockWeather(context)
        const page = await context.newPage()
        const errors = collectErrors(page)
        await quietInit(page, lang, theme)
        await page.goto(server.base + '/home')
        const shot = (name) => page.screenshot({ path: dir + '/' + name + '.png', fullPage: true })
        await page.waitForSelector('.awc-unit')

        await inspect(page, 1)
        await shot('home-' + lang + '-' + width + '-' + theme)
        if (lang === 'en' && theme === 'light') {
          await page.locator('.wg-trend-toggle').click()
          for (const unit of ['C', 'F']) {
            if (unit === 'F') await page.locator('.awc-unit').click()
            await page
              .locator('.ytitle')
              .filter({ hasText: '°' + unit })
              .waitFor()
            await page.mouse.move(0, 0)
            await page.waitForTimeout(850)
            await page
              .locator('.weather-chart')
              .screenshot({ path: dir + '/chart-' + width + '-' + unit + '.png' })
          }
        }
        await page.goto(server.base + '/dev/weather-preview')
        await page.waitForSelector('.awc-unit')

        await inspect(page, 17)
        assert.equal(
          await page
            .locator('.awc-card')
            .evaluateAll((nodes) => new Set(nodes.map((n) => n.dataset.scene)).size),
          17,
        )
        if (lang === 'zh' && theme === 'light') {
          await shot('preview-' + width + '-day')
          await page.locator('label input[type=checkbox]').first().check()
          await shot('preview-' + width + '-night')
        }
        assert.deepEqual([...errors.pageerrors, ...errors.consoleErrors], [])
        await context.close()
      }
} finally {
  await browser.close()
  await server.stop()
}
