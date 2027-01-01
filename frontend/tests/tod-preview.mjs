// Pictures and a recording of Truth or Dare for the reviewer.
// Run with SHOT_DIR outside the checkout and Playwright + Chromium installed.
import { mkdirSync } from 'node:fs'
import path from 'node:path'
import { ensureServer, json, launchBrowser, loadPlaywright, mockApi, quietInit, USER } from './smoke-lib.mjs'

const dir = process.env.SHOT_DIR
if (!dir) throw Error('Set SHOT_DIR to an evidence directory outside git')
mkdirSync(dir, { recursive: true })
const browser = await launchBrowser((await loadPlaywright()).chromium)
const server = await ensureServer()

const prompts = [
  '上一次让你笑到停不下来的事是什么？', '你有没有偷偷哭过还假装没事？', '你小时候信以为真、长大才发现被骗的一件事是什么？',
].map((text, i) => ({ id: 't' + i, kind: 'truth', text }))
prompts.push(...['用慢动作表演一次惊险的逃跑。', '用鼻子哼一首歌，让大家猜歌名。'].map((text, i) => ({ id: 'd' + i, kind: 'dare', text, timer: 5 })))

async function capture(width, dark, movie) {
  const viewport = { width, height: width === 390 ? 844 : 900 }
  const context = await browser.newContext({
    viewport, serviceWorkers: 'block',
    ...(movie && { recordVideo: { dir, size: viewport } }),
  })
  await mockApi(context, { user: { ...USER, display_name: 'Guest' } })
  await context.route('**/api/tod/prompts*', json({ ok: true, my_ratings: {}, prompts }))
  const page = await context.newPage()
  await quietInit(page, dark ? 'en' : 'zh', dark ? 'dark' : 'light')
  await page.addInitScript(() => { Math.random = () => .1 })   // every finished card asks for stars
  await page.goto(server.base + '/fun/truth-or-dare')
  await page.waitForSelector('.tod-level')
  const shot = async (name, wait = 1700) => {
    await page.waitForTimeout(wait)
    if (!movie) await page.screenshot({ path: path.join(dir, width + (dark ? '-dark-' : '-') + name + '.png') })
  }
  const swipe = async (name) => {
    const box = await page.locator('.tod-stack').boundingBox()
    const x = box.x + box.width * .7, y = box.y + box.height * .5
    await page.mouse.move(x, y)
    await page.mouse.down()
    await page.mouse.move(x - 130, y, { steps: 24 })
    if (name) await shot(name, 100)
    await page.mouse.up()
    await page.waitForTimeout(1400)
  }
  const finish = () => page.locator('.tod-hand.is-open .tod-done').click()

  await shot('1-levels')
  await page.locator('.tod-level.tod-adult').click()
  await shot('2-adult-confirm', 600)
  await page.locator('[role="dialog"] .btn-primary').click()
  await page.waitForSelector('.tod-stack')
  await shot('3-table')
  await page.locator('.tod-land--truth').click()
  await shot('4-truth')
  await swipe('5-swipe')
  await finish()
  await shot('6-stars')
  await page.locator('.tod-star').nth(4).click()
  await shot('7-rated', 500)
  await page.locator('.tod-land--dare').click()
  await shot('8-dare', 3000)
  await swipe()
  await swipe()
  await shot('9-none-left')
  await swipe()
  await context.close()
  if (movie) {
    await page.video().saveAs(path.join(dir, movie + '.webm'))
    await page.video().delete()
  }
}

try {
  await Promise.all([390, 1440].flatMap(width => [capture(width, false), capture(width, true)]))
  await capture(390, false, 'play')
} finally {
  await browser.close()
  await server.stop()
}
