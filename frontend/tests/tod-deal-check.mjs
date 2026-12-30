// Truth or Dare in the browser: the page keeps one record of used prompts
// through "deal again", swaps and level changes, and says so when a pile is
// shuffled again. Mocked API, the real question bank, 390 and 1440, zh and en.
//
//   PLAYWRIGHT_MODULE=/abs/playwright-core/index.mjs CHROME_PATH=/abs/chrome \
//     [SHOT_DIR=/abs/outside/the/repo] node tests/tod-deal-check.mjs
//
// Starts Vite itself unless TEST_URL is set. Exits 1 on any FAIL.
import { mkdirSync, readFileSync } from 'node:fs'
import path from 'node:path'
import {
  REPO, collectErrors, ensureServer, json, launchBrowser, loadPlaywright, mockApi, quietInit,
} from './smoke-lib.mjs'
import { translate } from '../src/i18n/dict.js'

// Without the normal prompts that stand for an ice one: drawing such a card
// rightly uses up an ice prompt too, and the ice level would end a round early.
const BANK = JSON.parse(readFileSync(path.join(REPO, 'Backend/data/tod_prompts.json'), 'utf8')).prompts
  .filter(p => !(p.level === 'normal' && p.same_as))
const LEVELS = ['ice', 'normal', 'adult', 'random']
const SHOTS = process.env.SHOT_DIR
if (SHOTS) mkdirSync(SHOTS, { recursive: true })

let failed = false
const check = (name, ok, detail = '') => {
  console.log(`${ok ? 'PASS' : 'FAIL'}  ${name}${ok || !detail ? '' : `  (${detail})`}`)
  if (!ok) failed = true
}

async function run(browser, base, { width, height, lang, theme }) {
  const tag = `${width}-${lang}-${theme}`
  // Keep the PWA worker from intercepting requests before the API mocks.
  const context = await browser.newContext({ serviceWorkers: 'block', viewport: { width, height }, deviceScaleFactor: width < 500 ? 2 : 1 })
  await mockApi(context)
  await context.route('**/api/tod/prompts*', json((route) => {
    const level = new URL(route.request().url()).searchParams.get('level')
    return { ok: true, prompts: BANK.filter(p => level === 'random' || p.level === level), my_ratings: {} }
  }))
  const page = await context.newPage()
  const errors = collectErrors(page)
  await quietInit(page, lang, theme)
  await page.goto(`${base}/fun/truth-or-dare`)
  await page.waitForSelector('.tod-level').catch(async error => {
    console.error(tag, page.url(), await page.locator('body').innerText(), errors)
    throw error
  })

  const click = (sel) => page.evaluate(s => document.querySelector(s).click(), sel)
  const TRUTH = '.tod-card:not(.tod-card--dare)'
  const chooseLevel = async (level) => {
    if (await page.$('.tod-back')) await click('.tod-back')
    await page.waitForSelector('.tod-level')
    await page.locator('.tod-level').nth(LEVELS.indexOf(level)).click()
    await page.waitForSelector('.tod-table')
  }
  const flipBoth = async () => {
    await click(`${TRUTH} .tod-card__inner`)
    await click('.tod-card--dare .tod-card__inner')
    await page.waitForFunction(() => document.querySelectorAll('.tod-card.is-flipped').length === 2)
    return page.$$eval('.tod-card__text', els => els.map(e => e.textContent))
  }
  const dealAgain = async () => {
    await click('.tod-reset')
    await page.waitForFunction(() => !document.querySelector('.tod-card.is-flipped'))
  }
  const toast = () => page.evaluate(() => document.querySelector('.tod-toast')?.textContent || null)
  const shot = async (name) => {
    if (!SHOTS) return
    await page.waitForTimeout(700)   // let the card finish turning
    await page.screenshot({ path: path.join(SHOTS, `${tag}-${name}.png`) })
  }

  // 18+ and Random share one question: nothing is fetched before a yes, and
  // a yes on either is remembered for both.
  const adult = page.locator('.tod-level.tod-adult')
  const mixed = page.locator('.tod-level.tod-random')
  let fetched = 0
  const count = r => { if (r.url().includes('/api/tod/prompts')) fetched += 1 }
  page.on('request', count)
  check(`${tag} the adult level says 18+`, (await adult.innerText()).trim() === '18+')
  for (const tile of [adult, mixed]) {
    await tile.click()
    await page.waitForSelector('[role="dialog"]')
    if (tile === adult) await shot('0-adult-confirm')
    await page.locator('[role="dialog"] .btn-secondary').click()
    await page.waitForSelector('[role="dialog"]', { state: 'detached' })
  }
  check(`${tag} cancel stays on the levels, nothing fetched`, fetched === 0 && await adult.isVisible())
  await mixed.click()
  await page.locator('[role="dialog"] .btn-primary').click()
  await page.waitForSelector('.tod-table')
  for (const tile of [adult, mixed]) {
    await click('.tod-back')
    await tile.click()
    await page.waitForSelector('.tod-table, [role="dialog"]')
  }
  check(`${tag} one yes covers both`, fetched === 3 && await page.locator('[role="dialog"]').count() === 0, `${fetched} fetches`)
  page.off('request', count)

  // A few rounds elsewhere first: leaving a level and coming back keeps the record.
  await chooseLevel('ice')
  await shot('1-face-down')
  check(`${tag} face-down prompts stay out of the DOM`, await page.locator('.tod-card__text').count() === 0)
  const ice = await flipBoth()
  await shot('2-turned-over')
  let clipped = 0
  const seen = [...ice]
  await chooseLevel('normal')
  seen.push(...await flipBoth())
  await chooseLevel('ice')
  const size = BANK.filter(p => p.level === 'ice' && p.kind === 'truth').length
  for (let i = 1; i < size; i++) {
    if (i > 1) await dealAgain()
    if (await toast()) check(`${tag} no early shuffle`, false, `round ${i}`)
    const cards = await flipBoth()
    ice.push(...cards)
    seen.push(...cards)
    if (await page.$$eval('.tod-card__front, .tod-card__inner', els => els.some(e =>
      e.scrollHeight > e.clientHeight + 1 || e.scrollWidth > e.clientWidth + 1))) clipped += 1
  }
  check(`${tag} the whole level, none twice`, new Set(seen).size === seen.length && ice.length === size * 2, `${new Set(seen).size}/${seen.length}`)
  check(`${tag} text fits the card`, clipped === 0, `${clipped} clipped`)

  await dealAgain()
  await page.waitForSelector('.tod-toast')
  check(`${tag} says the level was shuffled again`, await toast() === translate(lang, 'games.truthOrDare.reshuffledBoth'), await toast())
  await shot('3-shuffled-again')

  const round = await flipBoth()
  check(`${tag} the last two cards do not come straight back`, !round.some(x => ice.slice(-2).includes(x)))
  for (let i = 0; i < 8; i++) {
    await click(`${TRUTH} .tod-mini`)
    await page.waitForFunction(s => !document.querySelector(`${s}.is-flipped`), TRUTH)
    await click(`${TRUTH} .tod-card__inner`)
    await page.waitForSelector(`${TRUTH}.is-flipped`)
    round.push(await page.$eval(`${TRUTH} .tod-card__text`, e => e.textContent))
  }
  check(`${tag} eight swaps in one round, none twice`, new Set(round).size === round.length)

  // A fixed pair makes timer, rating and worst-case wrapping deterministic.
  const longest = BANK.reduce((a, b) => a.text.length >= b.text.length ? a : b)
  const prompts = ['truth', 'dare'].map(kind => ({
    id: 'fixture-' + kind, kind, level: 'ice', text: longest.text, timer: kind === 'dare' ? 2 : null,
  }))
  await context.route('**/api/tod/prompts*', json({ ok: true, prompts, my_ratings: {} }))
  await page.emulateMedia({ reducedMotion: 'reduce' })
  await chooseLevel('ice')
  const bottom = () => page.locator('.tod-foot').evaluate(e => e.getBoundingClientRect().top + scrollY)
  const before = await bottom()
  await page.locator('.tod-card__inner').first().press('Enter')
  await page.locator('.tod-card__inner').last().press('Space')
  await page.waitForSelector('.tod-timer')
  check(`${tag} longest prompts fit`, await page.$$eval('.tod-card__inner, .tod-card__front', els =>
    els.every(e => e.scrollWidth <= e.clientWidth + 1 && e.scrollHeight <= e.clientHeight + 1)))
  check(`${tag} controls stay put`, Math.abs(await bottom() - before) <= 1)
  // Let the media-query event and React's cleanup commit before reading animations.
  await page.waitForSelector('.tod-page[data-paused="true"]')
  const animations = await page.locator('.tod-page').evaluate(e =>
    e.getAnimations({ subtree: true }).map(a => a.animationName || a.transitionProperty || a.playState))
  check(`${tag} reduced motion`, !animations.length, animations.join(', '))
  await page.waitForSelector('.tod-timer.is-done')
  await page.locator('.tod-mini--done').first().click()
  await page.locator('.tod-star').last().click()
  await page.locator('.tod-tag').last().click()
  const saved = page.waitForRequest('**/api/tod/rate')
  await page.locator('.tod-submit').click()
  const rating = (await saved).postDataJSON()
  check(`${tag} translated rating preserves wire value`, rating.rating === 5 &&
    rating.prompt_id === prompts[0].id && rating.tags[0] === translate('zh', 'games.truthOrDare.tag.fun'))

  const wide = await page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth)
  check(`${tag} no horizontal overflow`, wide <= 0, `${wide}px`)
  const all = [...errors.pageerrors, ...errors.consoleErrors]
  check(`${tag} no page errors`, !all.length, all.join(' | ').slice(0, 400))
  await context.close()
}

const { chromium } = await loadPlaywright()
const server = await ensureServer()
const browser = await launchBrowser(chromium)
try {
  for (const c of [
    { width: 390, height: 844, lang: 'zh', theme: 'light' },
    { width: 1440, height: 900, lang: 'zh', theme: 'light' },
    { width: 390, height: 844, lang: 'en', theme: 'dark' },
    { width: 1440, height: 900, lang: 'en', theme: 'light' },
  ]) await run(browser, server.base, c)
} finally {
  await browser.close()
  await server.stop()
}
process.exit(failed ? 1 : 0)
