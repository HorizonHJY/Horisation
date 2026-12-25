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
  const context = await browser.newContext({ viewport: { width, height }, deviceScaleFactor: width < 500 ? 2 : 1 })
  await mockApi(context)
  await context.route('**/api/tod/prompts*', json((route) => {
    const level = new URL(route.request().url()).searchParams.get('level')
    return { ok: true, prompts: BANK.filter(p => level === 'random' || p.level === level), my_ratings: {} }
  }))
  const page = await context.newPage()
  const errors = collectErrors(page)
  await quietInit(page, lang, theme)
  await page.goto(`${base}/fun/truth-or-dare`)
  await page.waitForSelector('.tod-level')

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

  // A few rounds elsewhere first: leaving a level and coming back keeps the record.
  await chooseLevel('ice')
  await shot('1-face-down')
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
    if (await page.$$eval('.tod-card__front', els => els.some(e => e.scrollHeight > e.clientHeight + 1))) clipped += 1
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
  await Promise.all([
    { width: 390, height: 844, lang: 'zh', theme: 'light' },
    { width: 1440, height: 900, lang: 'zh', theme: 'light' },
    { width: 390, height: 844, lang: 'en', theme: 'dark' },
    { width: 1440, height: 900, lang: 'en', theme: 'light' },
  ].map(c => run(browser, server.base, c)))
} finally {
  await browser.close()
  await server.stop()
}
process.exit(failed ? 1 : 0)
