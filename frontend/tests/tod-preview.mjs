// Run with SHOT_DIR outside the checkout and Playwright + Chromium installed.
import { mkdirSync } from 'node:fs'
import path from 'node:path'
import { ensureServer, json, launchBrowser, loadPlaywright, mockApi, quietInit, USER } from './smoke-lib.mjs'

const dir = process.env.SHOT_DIR
if (!dir) throw Error('Set SHOT_DIR to an evidence directory outside git')
mkdirSync(dir, { recursive: true })
const browser = await launchBrowser((await loadPlaywright()).chromium)
const server = await ensureServer()

async function capture(width, dark, movie) {
  const viewport = { width, height: width === 390 ? 844 : 900 }
  const context = await browser.newContext({
    viewport, serviceWorkers: 'block',
    ...(movie && { recordVideo: { dir, size: viewport } }),
  })
  await mockApi(context, { user: { ...USER, display_name: 'Guest' } })
  await context.route('**/api/tod/prompts*', json({
    ok: true, my_ratings: {},
    prompts: [
      { id: 't', kind: 'truth', text: '上一次让你笑到停不下来的事是什么？' },
      { id: 'd', kind: 'dare', text: '用慢动作表演一次惊险的逃跑。', timer: 5 },
    ],
  }))
  const page = await context.newPage()
  await quietInit(page, dark ? 'en' : 'zh', dark ? 'dark' : 'light')
  await page.goto(server.base + '/fun/truth-or-dare')
  await page.waitForSelector('.tod-level')
  const shot = async name => {
    await page.waitForTimeout(650)
    await page.screenshot({ path: path.join(dir, width + (dark ? '-dark-' : '-') + name + '.png'), fullPage: true })
  }
  const choose = async level => {
    await page.locator('.tod-level.tod-' + level).click()
    if (level === 'adult') {
      await page.waitForSelector('[role="dialog"]')
      await shot('adult-confirm')
      await page.locator('[role="dialog"] .btn-primary').click()
    }
    await page.waitForSelector('.tod-table')
  }
  if (movie === 'weather') {
    await page.waitForTimeout(6600)
  } else if (movie === 'flip') {
    await choose('ice')
    await page.waitForTimeout(3200)
    await page.locator('.tod-card__inner').first().click()
    await page.waitForTimeout(1200)
    await page.locator('.tod-card__inner').last().click()
    await page.waitForTimeout(5800)
  } else {
    await shot('levels')
    for (const level of ['normal', 'adult', 'random', 'ice']) {
      await choose(level)
      await shot(level)
      if (level !== 'ice') await page.locator('.tod-back').click()
    }
    await page.locator('.tod-card__inner').first().click()
    await shot('truth')
    await page.locator('.tod-card__inner').last().click()
    await shot('timer')
    await page.waitForSelector('.tod-timer.is-done')
    await shot('done')
    await page.locator('.tod-mini--done').first().click()
    await page.locator('.tod-star').last().click()
    await page.locator('.tod-tag').last().click()
    await shot('rate')
  }
  await context.close()
  if (movie) {
    await page.video().saveAs(path.join(dir, movie + '.webm'))
    await page.video().delete()
  }
}

try {
  for (const width of [390, 1440]) {
    await capture(width, false)
    await capture(width, true)
  }
  await capture(390, false, 'weather')
  await capture(390, false, 'flip')
} finally {
  await browser.close()
  await server.stop()
}
