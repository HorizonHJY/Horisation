// The tarot ring in a real browser (mocked API), at 390, 1440 and 3440, light
// and dark: a drag takes the card it stopped on, a second flick adds to the
// first, a tap beside the front card rolls it round, the keyboard, a refused
// seat, reduced motion, and the frame rate while the ring rolls on a slowed CPU.
//
//   PLAYWRIGHT_MODULE=… CHROME_PATH=… [SHOT_DIR=…] node tests/tarot-ring-check.mjs
//
// With SHOT_DIR it also leaves stills there, and a recording of the phone and
// of the desktop page.
import { mkdirSync, renameSync } from 'node:fs'
import path from 'node:path'
import { CARD_PX, OPEN, place, sizeFor } from '../src/lib/tarotRing.js'
import {
  DECK, POSITIONS, USER, collectErrors, ensureServer, json, launchBrowser, loadPlaywright, mockApi, printTable, quietInit, sleep,
} from './smoke-lib.mjs'

const SHOTS = process.env.SHOT_DIR
if (SHOTS) mkdirSync(SHOTS, { recursive: true })
const VIEWS = {
  390: { viewport: { width: 390, height: 844 }, deviceScaleFactor: 3, hasTouch: true, isMobile: true },
  1440: { viewport: { width: 1440, height: 900 }, deviceScaleFactor: 2 },
  3440: { viewport: { width: 3440, height: 1440 }, deviceScaleFactor: 1 },
}

const { chromium } = await loadPlaywright()
const server = await ensureServer()
const browser = await launchBrowser(chromium)
const rows = []

async function scenario(name, width, fn, { theme = 'light', video, ...options } = {}) {
  const view = VIEWS[width]
  const context = await browser.newContext({
    ...view, ...options,
    serviceWorkers: 'block',        // sw.js sets the app badge; headless Chromium kills the page for it
    ...(video && SHOTS && { recordVideo: { dir: SHOTS, size: view.viewport } }),
  })
  await mockApi(context, { user: { ...USER, lang: 'zh' } })
  const picks = []
  const server409 = { seat: null }                 // the seat somebody else holds
  await context.route('**/api/tarot/draw', json(() => { picks.length = 0; return { ok: true, reading_id: 'ring' } }))
  await context.route('**/api/tarot/pick', (route) => {
    const { seat } = route.request().postDataJSON()
    if (seat === server409.seat || picks.some(p => p.seat === seat)) return json({ ok: false, error: 'That card is already on the table' }, 409)(route)
    picks.push({ position: POSITIONS[picks.length], card: DECK[seat], seat })
    return json({ ok: true, pick: picks.at(-1), done: picks.length === 3 })(route)
  })
  await context.route('**/api/tarot/readings/*/followups', json({ ok: true, followups: [] }))
  const page = await context.newPage()
  page.setDefaultTimeout(15_000)
  await quietInit(page, 'zh', theme)
  const errs = collectErrors(page)
  const problems = []
  const check = (ok, msg) => { if (!ok) problems.push(msg) }
  const grip = page.locator('.tarot__grip')
  const cdp = await context.newCDPSession(page)
  const hand = {
    picks, server409, grip, cdp,
    shot: (tag) => SHOTS && page.screenshot({ path: path.join(SHOTS, `${width}-${theme}-${tag}.png`) }),
    async front() { const b = await grip.boundingBox(); return [b.x + b.width / 2, b.y + b.height / 2] },
    async shuffle() {
      await grip.click()
      await page.waitForSelector('.tarot__deck--choosing')
      await sleep(400)
    },
    /** Slowly along by `cards`, held still, then let go. */
    async drag(cards) {
      const [x, y] = await hand.front()
      await page.mouse.move(x, y)
      await page.mouse.down()
      await page.mouse.move(x - cards * CARD_PX, y, { steps: 12 })
      await sleep(150)
      await page.mouse.up()
      await sleep(500)
    },
    /** A finger on the phone, the mouse on the desktop: 130 px in a tenth of a
     *  second by the events' own clock, however slowly the runner draws. */
    async flick(px = 130, py = 0) {
      const [x, y] = await hand.front()
      const start = Date.now() / 1000 - 0.12
      const at = (i) => [x + px / 2 - px * i / 6, y + py / 2 - py * i / 6]
      const send = (kind, i) => {
        const [cx, cy] = at(i)
        const timestamp = start + 0.016 * i
        return view.hasTouch
          ? cdp.send('Input.dispatchTouchEvent', { type: `touch${kind}`, timestamp, touchPoints: kind === 'End' ? [] : [{ x: cx, y: cy }] })
          : cdp.send('Input.dispatchMouseEvent', { type: { Start: 'mousePressed', Move: 'mouseMoved', End: 'mouseReleased' }[kind], timestamp, x: cx, y: cy, button: 'left', buttons: kind === 'End' ? 0 : 1, clickCount: 1 })
      }
      await Promise.all([send('Start', 0), ...[1, 2, 3, 4, 5, 6].map(i => send('Move', i)), send('End', 6)])
    },
    tap: (x, y) => (view.hasTouch ? page.touchscreen.tap(x, y) : page.mouse.click(x, y)),
    async take() {
      const n = await page.locator('.tarot__slot--revealed').count()
      await grip.click()
      await page.waitForFunction(k => document.querySelectorAll('.tarot__slot--revealed').length > k, n)
    },
  }
  let detail = ''
  try {
    await page.goto(server.base + '/tarot', { waitUntil: 'networkidle' })
    await grip.waitFor()
    detail = await fn({ page, context, check, ...hand }) || ''
    check(!errs.pageerrors.length, `pageerror: ${errs.pageerrors[0]}`)
    check(!errs.consoleErrors.length, `console: ${errs.consoleErrors[0]}`)
  } catch (e) {
    problems.push(`threw: ${String(e.message || e).split('\n')[0]} ${errs.pageerrors[0] || ''}`)
    if (SHOTS) await hand.shot(`${name}-failure`).catch(() => {})
  }
  rows.push({ scenario: name, width, theme, result: problems.length ? 'FAIL' : 'PASS', detail: problems.join(' | ') || detail })
  await context.close()
  if (video && SHOTS) renameSync(await page.video().path(), path.join(SHOTS, `${width}.webm`))
}

// ── The whole reading, at every width, in both themes ──
for (const width of [390, 1440, 3440]) for (const theme of ['light', 'dark']) {
  await scenario('reading', width, async ({ page, check, shot, shuffle, drag, take, picks }) => {
    check(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), 'the page scrolls sideways')
    await sleep(4200)
    await shot('1-pile')
    await shuffle()
    await shot('2-ring')
    await drag(3)
    await take()
    check(picks[0]?.seat === 3, `three cards along, the tap took seat ${picks[0]?.seat}`)
    await sleep(300)
    await shot('3-one-taken')
    await take()                                    // the card that closed the gap: seat 4
    await drag(-10)
    await take()                                    // back past the two that left: ten places, seat 71
    check(new Set(picks.map(p => p.seat)).size === 3 && picks[1].seat === 4 && picks[2].seat === 71, `seats ${picks.map(p => p.seat)}`)
    await sleep(2500)
    await shot('4-done')
    check(await page.locator('.tarot__entry').count() === 3, 'not three readings')
    return `seats ${picks.map(p => p.seat).join(', ')}`
  }, { theme })
}

// ── The hand ──
const rolled = {}
for (const width of [390, 1440]) {
  for (const flicks of [1, 2]) await scenario(`${flicks} flick`, width, async ({ shuffle, flick, take, picks, check }) => {
    await shuffle()
    for (let i = 0; i < flicks; i++) { await flick(); await sleep(180) }
    check(picks.length === 0, 'a flick took a card')
    await sleep(4500)
    await take()
    rolled[flicks] = picks[0].seat
    check(picks[0].seat > (flicks > 1 ? rolled[1] * 1.6 : 4), `went ${rolled[1]} cards, then ${rolled[2]}`)
    return `${picks[0].seat} cards`
  })
  await scenario('tap beside', width, async ({ page, shuffle, front, tap, take, picks, check }) => {
    await shuffle()
    const [x, y] = await front()
    const size = sizeFor(await page.locator('.tarot__deck').evaluate(el => el.clientWidth))
    await tap(x + place(3, DECK.length, size).x, y)
    await sleep(700)
    check(picks.length === 0, 'the tap beside the front card took one')
    await take()
    check(picks[0].seat === 3, `the third card along was seat ${picks[0].seat}`)
  })
}
await scenario('a press stops the roll', 390, async ({ shuffle, flick, front, tap, picks, check }) => {
  await shuffle()
  await flick()
  await sleep(250)
  await tap(...await front())
  await sleep(900)
  check(picks.length === 0, 'the press that stopped the ring took a card')
})
await scenario('up and down is the page', 390, async ({ page, shuffle, flick, take, picks, check }) => {
  await shuffle()
  const before = await page.evaluate(() => scrollY)
  await flick(0, 160)
  await sleep(1200)
  const after = await page.evaluate(() => scrollY)
  check(after > before + 40, `a swipe up over the ring scrolled ${after - before}px`)
  await page.evaluate(() => scrollTo(0, 0))
  await take()
  check(picks[0].seat === 0, `the ring moved to seat ${picks[0].seat}`)
})
await scenario('keyboard', 1440, async ({ page, grip, picks, check, shot }) => {
  await grip.focus()
  await page.keyboard.press('Enter')
  await page.waitForSelector('.tarot__deck--choosing')
  await sleep(400)
  check(await grip.evaluate(el => el === document.activeElement), 'the shuffle lost the focus')
  for (let i = 0; i < 3; i++) { await page.keyboard.press('ArrowRight'); await sleep(i * 300) }
  await shot('keyboard')
  await page.keyboard.press('Enter')
  await page.waitForSelector('.tarot__slot--revealed')
  check(picks[0].seat === 3, `three to the right was seat ${picks[0].seat}`)
  check(await grip.evaluate(el => el === document.activeElement), 'taking a card lost the focus')
  const label = await grip.getAttribute('aria-label')
  for (let i = 1; i < 3; i++) {
    await sleep(900)
    await page.keyboard.press('Enter')
    await page.waitForFunction(k => document.querySelectorAll('.tarot__slot--revealed').length > k, i)
  }
  await sleep(200)
  check(await page.locator('.tarot__actions .tarot__btn').evaluate(el => el === document.activeElement), 'the last card lost the focus')
  await page.keyboard.press('Enter')
  await sleep(200)
  check(await grip.evaluate(el => el === document.activeElement), 'drawing again lost the focus')
  return label
})
await scenario('started over out of sight', 1440, async ({ page, shuffle, take, picks, check }) => {
  await shuffle()
  await take()
  await page.evaluate(() => scrollTo(0, 720))
  await page.locator('.tarot__actions .tarot__btn').focus()
  await page.keyboard.press('Enter')
  await sleep(OPEN * 1000 + 600)
  await page.evaluate(() => scrollTo(0, 0))
  await sleep(OPEN * 1000 + 900)                    // the shuffle waited for you
  await page.keyboard.press('ArrowLeft')
  await sleep(600)
  await take()
  check(picks.length === 1 && picks[0].seat === DECK.length - 1, `one to the left was seat ${picks[0]?.seat}`)
}, { viewport: { width: 1440, height: 420 } })
await scenario('seat taken', 390, async ({ page, shuffle, grip, take, server409, picks, check, shot }) => {
  await shuffle()
  server409.seat = 0
  await grip.click()
  await page.waitForSelector('.alert-danger')
  await sleep(1200)
  check(await page.locator('.tarot__deck--ready').count() === 1, 'not back at the pile')
  await shot('refused')
  server409.seat = null
  await shuffle()
  await take()
  check(picks.length === 1, 'no card after shuffling again')
})
await scenario('reduced motion', 390, async ({ page, grip, drag, take, picks, check, shot }) => {
  await sleep(300)
  await shot('reduced-pile')
  await grip.click()
  await page.waitForSelector('.tarot__deck--choosing', { timeout: 1500 })
  await sleep(100)
  await shot('reduced-ring')
  await drag(2)
  for (let i = 0; i < 3; i++) { await take(); await sleep(200) }
  check(picks[0].seat === 2 && picks.length === 3, `seats ${picks.map(p => p.seat)}`)
}, { reducedMotion: 'reduce' })

// ── Frames while the ring rolls ──
for (const [width, slow] of [[390, 1], [390, 4], [390, 6], [1440, 1], [3440, 1]]) {
  await scenario(`frames, CPU /${slow}`, width, async ({ page, cdp, shuffle, flick, take, picks, check }) => {
    const frames = (ms) => page.evaluate(async (ms) => {
      const f = []
      const start = performance.now()
      for (let last = start; last - start < ms;) {
        const now = await new Promise(requestAnimationFrame)
        f.push(now - last); last = now
      }
      f.sort((a, b) => a - b)
      return [f[f.length >> 1], f[Math.floor(f.length * 0.95)]].map(ms => Math.round(ms))
    }, ms)
    await cdp.send('Emulation.setCPUThrottlingRate', { rate: slow })
    const idle = await frames(1500)
    await shuffle()
    await flick()
    const roll = await frames(2000)
    await sleep(2500)
    await cdp.send('Emulation.setCPUThrottlingRate', { rate: 1 })
    await take()
    check(picks[0].seat > 4, `the flick went ${picks[0].seat} cards`)
    if (slow === 1) check(roll[0] <= 34, `half the frames took over ${roll[0]} ms`)
    return `ms a frame, median / 95%: pile ${idle.join(' / ')}, rolling ${roll.join(' / ')}`
  })
}

// ── For the eye ──
for (const width of SHOTS ? [390, 1440] : []) {
  await scenario('recording', width, async ({ page, grip, flick, take }) => {
    await sleep(5200)
    await grip.click()
    await sleep(OPEN * 1000 + 900)
    await flick(); await sleep(3200)
    await take(); await sleep(700)
    await flick(); await sleep(450); await flick(); await sleep(450); await flick(); await sleep(4600)
    await take(); await sleep(700)
    await flick(-130); await sleep(3200)
    await take()
    await page.mouse.move(5, 5)
    await sleep(3000)
  }, { video: true })
}

printTable(rows, ['scenario', 'width', 'theme', 'result', 'detail'])
await browser.close()
await server.stop()
process.exit(rows.some(r => r.result === 'FAIL') ? 1 : 0)
