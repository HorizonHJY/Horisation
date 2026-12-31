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

// The painting behind each line of text, 12px at a time, against its ink. The
// text is made as long as it gets: a two-line city, a minus temperature.
async function inspect(page, count) {
  const cards = page.locator('.awc-card')
  await page.addStyleTag({ content: '.wx {content-visibility:visible!important}' })
  await page.waitForFunction((n) => document.querySelectorAll('.wx.is-shown').length === n, count)
  assert.equal(await cards.count(), count)
  await page.evaluate(() => {
    for (const e of document.querySelectorAll('.awc-city')) e.textContent = 'Rancho Santa Margarita y Las Flores'
    for (const e of document.querySelectorAll('.awc-temp')) e.firstChild.data = '-18'
  })
  await page.evaluate(() => document.fonts.ready)
  await page.mouse.move(0, 0)
  const screenshot = await page.screenshot({
    fullPage: true,
    style: '.awc-text, .awc-text *, .awc-unit {color:transparent!important} .topbar, .sidebar, .glass-dock {visibility:hidden!important}',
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
    let min = { ratio: Infinity }
    if (document.documentElement.scrollWidth > innerWidth) throw Error('horizontal overflow')
    for (const card of document.querySelectorAll('.awc-card')) {
      const box = card.getBoundingClientRect()
      const walk = document.createTreeWalker(card, NodeFilter.SHOW_TEXT)
      while (walk.nextNode()) {
        const range = document.createRange()
        range.selectNodeContents(walk.currentNode)
        const fg = lum(getComputedStyle(walk.currentNode.parentElement).color.match(/[\d.]+/g).slice(0, 3).map(Number))
        for (const r of range.getClientRects()) {
          if (r.right > box.right || r.bottom > box.bottom) throw Error('text leaves the card')
          for (let x = r.left; x < r.right; x += 12) {
            const px = ctx.getImageData(x + scrollX, r.top + scrollY, 12, r.height).data
            const bg = lum([0, 1, 2].map((c) => px.reduce((sum, v, i) => (i % 4 === c ? sum + v : sum), 0) / (px.length / 4)))
            const ratio = Math.max(fg / bg, bg / fg)
            if (ratio < min.ratio)
              min = { ratio, scene: card.querySelector('.wx').dataset.scene, text: walk.currentNode.data }
          }
        }
      }
    }
    return min
  }, screenshot.toString('base64'))
  assert(minimum.ratio >= 4.5, 'contrast ' + JSON.stringify(minimum))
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

        for (const time of ['day', 'night']) {
          await page.locator('label input[type=checkbox]').first().setChecked(time === 'night')
          await inspect(page, 15)
          if (lang === 'zh' && theme === 'light') await shot('preview-' + width + '-' + time)
        }
        assert.deepEqual([...errors.pageerrors, ...errors.consoleErrors], [])
        await context.close()
      }
} finally {
  await browser.close()
  await server.stop()
}
