// Truth or Dare in the browser: the 18+ question, one record of used prompts
// through every card and level, the left swipe and its three cards at 18+, the
// fuse, the stars. Mocked API, the real question bank, 390 and 1440, zh and en.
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

const BANK = JSON.parse(readFileSync(path.join(REPO, 'Backend/data/tod_prompts.json'), 'utf8')).prompts
const SHOTS = process.env.SHOT_DIR
if (SHOTS) mkdirSync(SHOTS, { recursive: true })

let failed = false
const check = (name, ok, detail = '') => {
  console.log(`${ok ? 'PASS' : 'FAIL'}  ${name}${ok || !detail ? '' : `  (${detail})`}`)
  if (!ok) failed = true
}

async function run(browser, base, { width, height, lang, theme }) {
  const tag = `${width}-${lang}-${theme}`
  const t = (key, vars) => translate(lang, 'games.truthOrDare.' + key, vars)
  // Keep the PWA worker from intercepting requests before the API mocks.
  const context = await browser.newContext({ serviceWorkers: 'block', viewport: { width, height }, deviceScaleFactor: width < 500 ? 2 : 1 })
  await mockApi(context)
  const serve = (prompts) => context.route('**/api/tod/prompts*', json((route) => {
    const level = new URL(route.request().url()).searchParams.get('level')
    return { ok: true, prompts: prompts.filter(p => level === 'random' || p.level === level), my_ratings: {} }
  }))
  await serve(BANK)
  const page = await context.newPage()
  const errors = collectErrors(page)
  await quietInit(page, lang, theme)
  // Stars come at random; the check says when.
  await page.addInitScript(() => { const real = Math.random; window.luck = null; Math.random = () => window.luck ?? real() })
  await page.goto(`${base}/fun/truth-or-dare`)
  await page.waitForSelector('.tod-level')

  const TRUTH = '.tod-land--truth', DARE = '.tod-land--dare', OPEN = '.tod-hand.is-open'
  const click = (sel) => page.evaluate(s => document.querySelector(s).click(), sel)
  const back = async () => {
    await page.getByRole('button', { name: translate(lang, 'shell.backTo', { page: t('title') }) }).click()
    await page.waitForSelector('.tod-level')
  }
  const enter = async (level) => {
    await page.locator('.tod-level.tod-' + level).click()
    await page.waitForSelector('.tod-stack')
  }
  const text = () => page.$eval(`${OPEN} .tod-q`, e => e.textContent)
  const pick = async (land) => { await click(land); await page.waitForSelector(OPEN); return text() }
  const done = async () => { await click(`${OPEN} .tod-done`); await page.waitForSelector(OPEN, { state: 'detached' }) }
  const spent = () => page.locator('.tod-spares .is-spent').count()
  const toast = () => page.evaluate(() => document.querySelector('.tod-toast')?.textContent || null)
  const settle = () => page.waitForTimeout(1000)   // the card is down and the piles are out
  const swipe = async (by) => {
    const box = await page.locator('.tod-stack').boundingBox()
    const x = box.x + box.width * .6, y = box.y + box.height * .5
    await page.mouse.move(x, y)
    await page.mouse.down()
    await page.mouse.move(x + by, y, { steps: 8 })
    await page.waitForTimeout(100)   // held still, so only the distance counts
    await page.mouse.up()
  }
  const shot = async (name) => {
    if (SHOTS) await page.screenshot({ path: path.join(SHOTS, `${tag}-${name}.png`) })
  }

  // 18+ and Random share one question: nothing is fetched before a yes, and
  // a yes on either is remembered for both.
  const adult = page.locator('.tod-level.tod-adult')
  const mixed = page.locator('.tod-level.tod-random')
  let fetched = 0
  page.on('request', r => { if (r.url().includes('/api/tod/prompts')) fetched += 1 })
  check(`${tag} the adult level says 18+`, (await adult.innerText()).trim() === '18+')
  for (const tile of [adult, mixed]) {
    await tile.click()
    await page.waitForSelector('[role="dialog"]')
    await page.locator('[role="dialog"] .btn-secondary').click()
    await page.waitForSelector('[role="dialog"]', { state: 'detached' })
  }
  check(`${tag} cancel stays on the levels, nothing fetched`, fetched === 0 && await adult.isVisible())
  await mixed.click()
  await page.locator('[role="dialog"] .btn-primary').click()
  await page.waitForSelector('.tod-stack')
  check(`${tag} no spare cards outside 18+`, await page.locator('.tod-spares').count() === 0)
  await back()
  await enter('adult')
  check(`${tag} one yes covers both`, fetched === 2, `${fetched} fetches`)

  // 18+: three cards may be thrown away, then the card springs back.
  check(`${tag} face-down prompts stay out of the DOM`, await page.locator('.tod-q').count() === 0)
  const hand = [await pick(TRUTH)]
  await settle()
  await shot('1-open')
  check(`${tag} the other card is gone while one is open`, await page.locator(DARE).evaluate(e => getComputedStyle(e).opacity === '0'))
  await swipe(-40)
  check(`${tag} a short drag keeps the card`, await text() === hand[0] && await spent() === 0)
  // A second finger on the card neither throws it nor leaves it hanging.
  await page.$eval(OPEN, async e => {
    e.setPointerCapture = () => {}
    const fire = (type, pointerId, clientX) => e.dispatchEvent(new PointerEvent(type, { bubbles: true, pointerId, clientX, buttons: type === 'pointerup' ? 0 : 1 }))
    for (const step of [['pointerdown', 1, 200], ['pointermove', 1, 160], ['pointerdown', 2, 340], ['pointermove', 1, 158]]) fire(...step)
    await new Promise(r => setTimeout(r, 100))   // held still, as in swipe()
    fire('pointerup', 2, 340)
    fire('pointerup', 1, 158)
    delete e.setPointerCapture
  })
  check(`${tag} a second finger changes nothing`, await text() === hand[0] && await spent() === 0 && await page.locator(`${OPEN}.is-held`).count() === 0)
  for (let i = 1; i <= 3; i++) {
    await swipe(-150)
    await page.waitForFunction(n => document.querySelectorAll('.tod-spares .is-spent').length === n, i)
    await settle()
    hand.push(await text())
  }
  check(`${tag} three swipes, three new cards`, new Set(hand).size === 4)
  await swipe(-150)
  await page.waitForTimeout(600)
  const rest = await page.$eval(OPEN, e => e.getBoundingClientRect().left - e.parentElement.getBoundingClientRect().left)
  check(`${tag} with none left the card springs back`, await text() === hand[3] && Math.abs(rest) < 1, `${rest}px`)
  await shot('2-none-left')

  // The stars: not every card, one tap, and never in the way of the next card.
  await page.evaluate(() => { window.luck = .9 })
  await done()
  check(`${tag} most cards end without stars`, await page.locator('.tod-stars').count() === 0)
  await page.evaluate(() => { window.luck = .1 })
  const asked = await pick(DARE)
  await done()
  await page.waitForTimeout(1700)
  const saved = page.waitForRequest('**/api/tod/rate')
  await page.locator('.tod-star').nth(3).click()
  const rating = (await saved).postDataJSON()
  check(`${tag} one tap saves the stars`, rating.rating === 4 && BANK.find(p => p.id === rating.prompt_id).text.replace(/\s/g, '') === asked.replace(/\s/g, ''))
  await shot('3-stars')
  await pick(TRUTH)
  await done()
  await pick(DARE)
  check(`${tag} the next card goes on without them`, await page.locator('.tod-stars').count() === 0)
  await done()
  await page.evaluate(() => { window.luck = null })

  // The whole ice pile of truths, a visit to another level in the middle. A
  // new game: an 18+ card above may ask the same as an ice one (`same_as`).
  await page.reload()
  await page.waitForSelector('.tod-level')
  await enter('ice')
  const pile = new Set(BANK.filter(p => p.level === 'ice' && p.kind === 'truth').map(p => p.same_as || p.id)).size
  const seen = []
  let clipped = 0
  for (let i = 0; i < pile; i++) {
    if (i === 10) { await back(); await enter('normal'); await pick(DARE); await back(); await enter('ice') }
    seen.push(await pick(TRUTH))
    if (await toast()) { check(`${tag} no early shuffle`, false, `card ${i}`); break }
    if (await page.$eval(`${OPEN} .tod-q`, q => q.scrollHeight > q.clientHeight + 1 || [...q.children].some(l => l.offsetWidth > q.clientWidth))) clipped += 1
    await done()
  }
  check(`${tag} the whole pile, none twice`, new Set(seen).size === pile, `${new Set(seen).size}/${pile}`)
  check(`${tag} text fits the card`, clipped === 0, `${clipped} clipped`)
  const again = await pick(TRUTH)
  await page.waitForSelector('.tod-toast')
  check(`${tag} says the pile was shuffled again`, await toast() === t('reshuffled', { kind: t('truth') }), await toast())
  check(`${tag} the latest half does not come straight back`, !seen.slice(-Math.floor(pile / 2)).includes(again))
  await back()

  // A fixed card, the longest text on it: keyboard, fuse, reduced motion.
  const longest = BANK.reduce((a, b) => a.text.length >= b.text.length ? a : b).text
  await serve(['one', 'two'].map(id => ({ id, kind: 'dare', level: 'ice', text: longest, timer: 2 })))
  await page.emulateMedia({ reducedMotion: 'reduce' })
  await enter('ice')
  await page.locator(DARE).press('Enter')
  await page.waitForSelector(OPEN)
  check(`${tag} the open card has the focus`, await page.evaluate(() => document.activeElement.matches('.tod-hand.is-open')))
  check(`${tag} the longest prompt fits`, await page.$eval(`${OPEN} .tod-q`, q => q.scrollHeight <= q.clientHeight + 1))
  const animations = await page.locator('.tod-page').evaluate(e =>
    e.getAnimations({ subtree: true }).map(a => a.animationName || a.transitionProperty || a.playState))
  check(`${tag} reduced motion`, !animations.length, animations.join(', '))
  const first = await page.$eval(OPEN, e => { e.id = 'first'; return true })
  await page.keyboard.press('ArrowLeft')
  await page.waitForSelector(`${OPEN}:not(#first)`)
  check(`${tag} the arrow key swaps too`, first && await page.locator('#first').isHidden())
  await page.waitForSelector(`${OPEN} .tod-tag.is-out`)
  check(`${tag} the fuse burns down to zero`, await page.locator(`${OPEN} .tod-tag`).innerText() === '0'
    && await page.locator(`${OPEN} .tod-tag`).getAttribute('aria-label') === t('timeUp'))
  await done()
  await page.waitForTimeout(50)
  check(`${tag} then the focus is back on its card`, await page.evaluate(s => document.activeElement.matches(s), DARE))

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
    { width: 375, height: 667, lang: 'en', theme: 'dark' },
    { width: 1440, height: 900, lang: 'en', theme: 'dark' },
  ]) await run(browser, server.base, c)
} finally {
  await browser.close()
  await server.stop()
}
process.exit(failed ? 1 : 0)
