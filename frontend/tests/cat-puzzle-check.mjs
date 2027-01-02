// The cat puzzle in a real browser (mocked API), at 390 and 1440, light and
// dark: taps, double taps, a finger drawn over cells and back, the cues, hearts, a cleared level,
// retries that turn the board and wait, the wait after twenty, the daily clock, the leaderboards, and a page that neither
// scrolls nor zooms under the finger.
//
//   PLAYWRIGHT_MODULE=… [ENGINE=webkit] [SHOT_DIR=…] node tests/cat-puzzle-check.mjs
//
// With SHOT_DIR it also leaves stills there and, in Chromium, a recording.
import { mkdirSync, readFileSync, renameSync } from 'node:fs'
import path from 'node:path'
import { solutions } from '../src/lib/catPuzzle.js'
import { plan } from '../../scripts/build-cat-levels.mjs'
import { REPO, USER, collectErrors, ensureServer, json, launchBrowser, loadPlaywright, mockApi, printTable, quietInit, sleep } from './smoke-lib.mjs'

const SHOTS = process.env.SHOT_DIR, ENGINE = process.env.ENGINE || 'chromium'
if (SHOTS) mkdirSync(SHOTS, { recursive: true })
const VIEWS = {
  390: { viewport: { width: 390, height: 844 }, deviceScaleFactor: 3, hasTouch: true, isMobile: true },
  1024: { viewport: { width: 1024, height: 768 }, deviceScaleFactor: 2, hasTouch: true },                 // an iPad on its side, sidebar open
  1440: { viewport: { width: 1440, height: 900 }, deviceScaleFactor: 2 },
}
const { start, levels, daily } = JSON.parse(readFileSync(path.join(REPO, 'Backend/data/cat_levels.json'), 'utf8'))
const answerOf = regions => solutions({ n: Math.sqrt(regions.length), regions }, 1)[0]
const FIVE = Object.values(start), LEVELS = [...FIVE, ...levels]
/** The nth level somebody plays, as the server gives it. Numbers start at 201 after the five. */
const nth = n => ({ level: n > 5 ? 195 + n : Number(Object.keys(start)[n - 1]), regions: LEVELS[n - 1], ...(n > 5 ? { number: n - 5 } : { number: n, of: 5 }) })
const REST = { limit: 20, opens_at: Date.parse('2027-01-01T00:00:00Z') }                         // 18:00 in Chicago, and past
const BIG = LEVELS.findIndex(l => l.length === 81) + 1
const TIERS = [1, 2, 3, 4, 5].map(tier => FIVE.length + plan('levels', 100).findIndex(p => p.tier === tier) + 1)   // the first level of each
const PEOPLE = ['Mia', 'Leo', 'Ana', 'Kai', 'Zoe'].map((display_name, i) => ({ username: display_name.toLowerCase(), display_name, avatar_url: null, place: i + 1 }))

/** Waits with frames running: an idle headless WebKit draws none, so nothing would move. */
const frames = (page, ms) => page.evaluate(ms => new Promise(done => { const end = performance.now() + ms, f = () => performance.now() < end ? requestAnimationFrame(f) : done(); f() }), ms)

const server = await ensureServer()
const browser = await launchBrowser((await loadPlaywright())[ENGINE])
const rows = []

async function scenario(name, width, fn, { theme = 'light', lang = 'zh', video, at = 1, rest, tab, height } = {}) {
  const view = { ...VIEWS[width], ...(height && { viewport: { width, height } }) }
  const context = await browser.newContext({ ...view, serviceWorkers: 'block', ...(video && { recordVideo: { dir: SHOTS, size: view.viewport } }) })
  await mockApi(context, { user: { ...USER, lang } })
  const posts = [], server_ = { at, rest, ms: null, opened: false, down: false }
  const api = (url, body) => context.route(`**/api/cat-puzzle/${url}`, (route) => {
    const post = route.request().method() === 'POST' ? route.request().postDataJSON() || {} : null
    if (post) posts.push([url, post])
    return server_.down ? json({ ok: false, error: 'x' }, 500)(route) : json({ ok: true, ...body(route, post) })(route)
  })
  const today = () => ({ day: '2027-01-01', regions: daily[0], ms: server_.ms, elapsed: 65_000 })
  const reached = () => server_.at === server_.rest ? REST : nth(server_.at)
  await api('level', reached)
  await api('level/*', () => { server_.at++; return reached() })
  await api('daily', (route, post) => { if (post) server_.opened = true; return server_.opened ? today() : {} })
  await api('daily/clear', () => { server_.ms = 83_000; return today() })
  await api('leaderboard/daily', () => ({ rows: PEOPLE.map((p, i) => ({ ...p, ms: 71_000 + i * 23_400 })), me: null }))
  await api('leaderboard/levels', () => {
    const mine = { username: USER.username, display_name: USER.display_name, avatar_url: null, cleared: 31, place: 3 }
    return { rows: [...PEOPLE.slice(0, 2), mine, ...PEOPLE.slice(3)].map((p, i) => ({ ...p, cleared: [64, 47, 31, 12, 5][i] })), me: mine }
  })
  const page = await context.newPage()
  page.setDefaultTimeout(10_000)
  await quietInit(page, lang, theme)
  await page.addInitScript((cues) => {                                                       // a player that writes down what it plays
    window.cues = []; window.players = 0
    const param = { setValueAtTime() {}, setTargetAtTime() {}, exponentialRampToValueAtTime() {} }
    window.AudioContext = class {
      state = 'suspended'; currentTime = 0
      constructor() { window.players++ }
      async resume() { this.state = 'running' }
      createOscillator() { return { frequency: { ...param, setValueAtTime(hz) { if (cues[hz]) window.cues.push(cues[hz]) } }, connect: node => node, start() {}, stop() {} } }
      createGain() { return { gain: param, connect: node => node } }
      async suspend() {}
      async close() { window.players-- }
    }
  }, { 1900: 'cross', 1500: 'clear', 2350: 'cat', 440: 'miss', 523: 'done' })                 // a note only that cue has
  await page.addInitScript(() => { let last = 0; addEventListener('pointerup', (e) => { window.tapGap = e.timeStamp - last; last = e.timeStamp }, true) })
  if (width === 1024) await page.addInitScript(() => localStorage.setItem('archbay.nav', 'open'))
  if (video) await page.addInitScript(() => addEventListener('pointerdown', (e) => {          // a finger to see in the recording
    const dot = Object.assign(document.createElement('i'), { style: 'position:fixed;z-index:9999;width:38px;height:38px;margin:-19px;border-radius:50%;background:rgba(40,40,60,.28);border:2px solid rgba(255,255,255,.85);pointer-events:none;transition:opacity .25s' })
    const at = (m) => { dot.style.left = `${m.clientX}px`; dot.style.top = `${m.clientY}px` }
    at(e); document.body.append(dot)
    const off = () => { dot.style.opacity = 0; setTimeout(() => dot.remove(), 300); removeEventListener('pointermove', at, true); removeEventListener('pointerup', off, true) }
    addEventListener('pointermove', at, true); addEventListener('pointerup', off, true)
  }, true))
  const errs = collectErrors(page), problems = []
  const check = (ok, msg) => { if (!ok) problems.push(msg) }
  const cdp = ENGINE === 'chromium' ? await context.newCDPSession(page) : null
  const board = page.locator('.cp-stage .cp-board'), cells = board.locator('button.cp-cell')
  const middle = async (i) => { const b = await cells.nth(i).boundingBox(); return [b.x + b.width / 2, b.y + b.height / 2] }
  const press = (at) => (view.hasTouch ? page.touchscreen.tap(...at) : page.mouse.click(...at))
  const hand = {
    board, cells, posts, server: server_,
    shot: tag => SHOTS && page.screenshot({ path: path.join(SHOTS, `${ENGINE === 'chromium' ? '' : `${ENGINE}-`}${width}-${theme}-${tag}.png`) }),
    mark: i => cells.nth(i).getAttribute('data-mark'),
    async tap(i) { await press(await middle(i)) },
    /** The cues since the last call. */
    cues: () => page.evaluate(() => window.cues.splice(0).join(' ')),
    /** Two quick taps. Where the browser itself took longer than the page's 320 ms between them they
     *  were two single taps, which undo each other: tap again. */
    async cat(i) {
      const at = await middle(i)
      for (let tries = 0; tries < 6; tries++) {
        await Promise.all([press(at), sleep(60).then(() => press(at))])
        await sleep(400)
        if (await page.evaluate(() => window.tapGap) < 320) return
      }
    },
    /** A finger along these cells on the phone (Chromium), the mouse elsewhere. */
    async swipe(path_, pause = 12) {
      const points = await Promise.all(path_.map(middle)), line = points.slice(1).flatMap(([x, y], k) => Array.from({ length: 8 }, (_, s) => [points[k][0] + (x - points[k][0]) * (s + 1) / 8, points[k][1] + (y - points[k][1]) * (s + 1) / 8]))
      if (view.hasTouch && cdp) {
        const send = (type, [x, y]) => cdp.send('Input.dispatchTouchEvent', { type, touchPoints: type === 'touchEnd' ? [] : [{ x, y }] })
        await send('touchStart', points[0])
        for (const p of line) { await send('touchMove', p); await sleep(pause) }
        await send('touchEnd', points[0])
      } else {
        await page.mouse.move(...points[0]); await page.mouse.down()
        for (const p of line) { await page.mouse.move(...p); await sleep(pause) }
        await page.mouse.up()
      }
      await sleep(200)
    },
    async solve(regions) { const a = answerOf(regions); for (let r = 0; r < a.length; r++) if (await hand.mark(r * a.length + a[r]) !== 'cat') await hand.cat(r * a.length + a[r]) },
    state: () => page.locator('.cp-play').getAttribute('data-state'),
    hearts: () => page.locator('.cp-top .cp-heart:not(.is-gone)').count(),
  }
  let detail = ''
  try {
    await page.goto(`${server.base}/fun/cat-puzzle${tab ? `?tab=${tab}` : ''}`, { waitUntil: 'networkidle' })
    detail = await fn({ page, check, ...hand }) || ''
    check(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), 'the page scrolls sideways')
    check(!errs.pageerrors.length, `pageerror: ${errs.pageerrors[0]}`)
    const logged = errs.consoleErrors.filter(e => !e.includes('interactive-widget'))          // WebKit does not know that viewport key
    check(!logged.length, `console: ${logged[0]}`)
  } catch (e) {
    problems.push(`threw: ${String(e.message || e).split('\n')[0]} ${errs.pageerrors[0] || ''}`)
    await hand.shot(`${name}-failure`)?.catch(() => {})
  }
  rows.push({ scenario: name, width, theme, result: problems.length ? 'FAIL' : 'PASS', detail: problems.join(' | ') || detail })
  await context.close()
  if (video) renameSync(await page.video().path(), path.join(SHOTS, `${width}.webm`))
}

const FIRST = FIVE[0], N = 5, RIGHT = answerOf(FIRST)
const WRONG = [0, 1, 2, 3, 4].filter(c => c !== RIGHT[0])

for (const width of [390, 1440]) for (const theme of ['light', 'dark']) {
  await scenario('a level', width, async ({ page, check, shot, tap, cat, swipe, solve, mark, state, hearts, posts, cells, board, cues }) => {
    const heard = async (want) => { const got = (await cues()).replace(/^(cross clear )+/, '') /* two taps that came too slowly */; check(got === want, `heard "${got}", not "${want}"`) }
    await board.waitFor()
    check(await page.locator('.cp-demo').count() === 1, 'no hand on a first visit')
    await page.waitForFunction(() => getComputedStyle([...document.querySelectorAll('.cp-demo__cross')].pop()).opacity > .9, null, { timeout: 12000 })
      .catch(() => check(false, 'the hand draws no crosses'))
    await shot('1-first-visit')
    await tap(WRONG[0])
    check(await mark(WRONG[0]) === 'cross', 'a tap is no cross')
    check(await page.locator('.cp-demo').count() === 0, 'the hand stays after a touch')
    await sleep(500); await tap(WRONG[0])
    check(await mark(WRONG[0]) === '', 'a second, later tap does not clear it')
    await heard('cross clear')
    await sleep(500)

    const before = await page.evaluate(() => [scrollY, visualViewport.scale])
    await swipe([0, 4, 24])
    const column = [0, 1, 2, 3, 4, 9, 14, 19, 24]
    check((await Promise.all(column.map(mark))).every(m => m === 'cross'), 'a drawn line left cells open')
    check(await mark(6) === '', 'it crossed a cell beside the line')
    await heard(Array(9).fill('cross').join(' '))
    check(String(await page.evaluate(() => [scrollY, visualViewport.scale])) === String(before), 'the page moved under the finger')
    await swipe([4, 0])
    check((await Promise.all([0, 1, 2, 3, 4].map(mark))).every(m => !m) && await mark(9) === 'cross', 'a line from a cross on does not clear')
    await heard(Array(5).fill('clear').join(' '))

    const wrong = N + [0, 1, 2, 3, 4].find(c => c !== RIGHT[1])
    await cat(wrong)
    await heard('cross miss')
    check(await mark(wrong) === 'miss' && await hearts() === 1, 'a wrong cat costs no heart')
    await cat(RIGHT[0])
    check(await mark(RIGHT[0]) === 'cat', 'two taps are no cat')
    await heard('cross cat')
    await cat(2 * N + RIGHT[2])
    await shot('2-half-way')
    const sound = page.locator('.cp-foot .btn').last()
    await sound.click()
    check(await sound.getAttribute('aria-pressed') === 'false', 'the sound stays on')
    await cues(); await cat(N + RIGHT[1]); await heard('')
    await sound.click()
    await solve(FIRST)
    check((await cues()).endsWith('done'), 'no cue for a cleared level')
    check(await state() === 'solved', 'five right cats do not solve it')
    await sleep(1500)
    check(JSON.stringify(posts.at(-1)) === JSON.stringify(['level/*', { cats: RIGHT }]), `sent ${JSON.stringify(posts.at(-1))}`)
    await shot('3-cleared')
    await page.locator('.cp-foot .btn').first().click()
    await page.waitForFunction(() => document.querySelectorAll('.cp-stage .cp-cat').length === 0)
    check(await page.locator('.cp-title').innerText() === '入门 2/5', 'the next level is not the second')
    check(await cells.count() === 25 && await hearts() === 2, 'the next level is not fresh')
    check(await page.evaluate(() => window.players) === 2, 'the music does not go on to the next level')
  }, { theme })

  await scenario('out of hearts', width, async ({ page, check, cat, shot, state, tap, mark }) => {
    await cat(WRONG[0]); await cat(WRONG[1])
    check(await state() === 'lost', 'two wrong cats do not end it')
    await tap(12)
    check(await mark(12) === '', 'the board still takes marks')
    await shot('4-out-of-hearts')
    await page.locator('.cp-foot .btn').first().click()
    check(await state() === 'playing' && await page.locator('.cp-stage .cp-cross').count() === 0, 'restart leaves marks')
  }, { theme })

  await scenario('trying out answers', width, async ({ page, check, cat, solve, shot, state, posts, board }) => {
    const restart = page.locator('.cp-foot .btn').first(), says = async () => (await restart.innerText()).trim()
    const regions = () => page.evaluate(() => JSON.parse(localStorage[Object.keys(localStorage).find(k => k.startsWith('cat-puzzle.game'))]).regions)
    const again = async () => { const was = await regions(); await restart.click(); check(await regions() !== was, 'the same board after a wrong cat') }
    const wrong = async () => cat((answerOf(await regions())[0] + 1) % N)
    await board.waitFor()
    await cat(RIGHT[0]); await restart.click()
    check(await regions() === FIRST, 'the board turns without a wrong cat')
    await wrong(); await shot('12-wrong-cat')
    const size = await restart.boundingBox()
    await again(); await shot('13-turned')
    for (let k = 0; k < 2; k++) { await wrong(); await again() }
    await wrong()
    check(await restart.isDisabled() && /^重来\s*[45]$/.test(await says()), `the fourth retry says "${await says()}"`)
    check(JSON.stringify(await restart.boundingBox()) === JSON.stringify(size), 'the button moves while it counts')
    const kept = await regions()
    await page.reload(); await board.waitFor()
    check(await restart.isDisabled() && await regions() === kept && await page.locator('.cp-stage .is-miss').count() === 1, 'a reload brings a new try')
    await shot('14-wait')
    await page.waitForFunction(() => !document.querySelector('.cp-foot .btn').disabled, null, { timeout: 7000 })
    check(await says() === '重来', 'the count stays on the button')
    await again()
    await solve(await regions())
    check(await state() === 'solved', 'a turned board is not solved')
    await sleep(300)
    check(JSON.stringify(posts.at(-1)) === JSON.stringify(['level/*', { cats: RIGHT }]), `a turned board sent ${JSON.stringify(posts.at(-1))}`)
  }, { theme })

  await scenario('a big level', width, async ({ check, cat, swipe, shot, cells }) => {
    check(await cells.count() === 81, 'not the level the server gave')
    const a = answerOf(LEVELS[BIG - 1])
    for (const r of [0, 2, 5]) await cat(r * 9 + a[r])
    await swipe(Array.from({ length: 9 }, (_, c) => 36 + c).filter(i => i !== 36 + a[4]).slice(0, 4))
    await shot('5-nine-by-nine')
  }, { theme, at: BIG })

  await scenario('twenty cleared', width, async ({ page, board, check, shot, solve, server: s }) => {
    await solve(LEVELS[24])
    await page.locator('.cp-foot .btn').first().click()
    const cover = page.locator('.cp-cover')
    await cover.waitFor()
    const says = (await cover.innerText()).trim()
    check(await board.count() === 0 && says === '这 20 关闯完了，18:00 再来', `it says ${says}`)
    await page.waitForFunction(() => window.players === 0, null, { timeout: 3000 }).catch(() => check(false, 'the music plays on without a board'))
    await shot('6-twenty-cleared')
    s.rest = null
    await board.waitFor({ timeout: 20_000 })                                       // the page asks again by itself
    check(await page.locator('.cp-title').innerText() === '第 21 关', 'the next level does not follow')
  }, { theme, at: 25, rest: 26 })

  await scenario('the daily puzzle', width, async ({ page, check, shot, solve, cat, mark, posts, server: s }) => {
    const begin = page.locator('.cp-cover .btn')
    await begin.waitFor()
    check(!posts.length, 'the clock started before Start')
    await shot('7-daily-cover')
    await begin.click()
    const clock = page.locator('.cp-clock')
    await clock.waitFor()
    await sleep(1300)
    check(/^1:0[67]$/.test(await clock.innerText()), `the clock shows ${await clock.innerText()}`)
    await shot('8-daily')
    const answer = answerOf(daily[0]), wrong = (answer[0] + 1) % answer.length
    for (let k = 0; k < 5; k++) {                                                  // here Restart neither turns nor waits
      await cat(wrong); check(await mark(wrong) === 'miss', 'the daily board turned')
      await page.locator('.cp-foot .btn').first().click({ timeout: 1000 })
    }
    s.down = true
    await solve(daily[0])
    await page.locator('.cp-foot .btn-primary').waitFor()
    s.down = false
    const tries = posts.length
    await page.locator('.cp-foot .btn-primary').click()                            // Try again
    await page.waitForFunction(() => document.querySelector('.cp-clock').textContent === '1:23')
    check(posts.length === tries + 1 && posts.at(-1)[1].day === '2027-01-01', 'the answer was not sent again')
    await page.locator('.app-toast').waitFor({ state: 'detached' })
    await shot('9-daily-cleared')
    await page.locator('.cp-foot .btn').first().click()
    await page.locator('.rank-list li').first().waitFor()
    check(await page.locator('.rank-list__score strong').first().innerText() === '1:11', 'the fastest time is not first')
    await sleep(400)
    await shot('10-daily-ranks')
    await page.locator('.cp-ranks .cat-chip').nth(1).click()
    await page.locator('.rank-list .is-me').waitFor()
    await shot('11-level-ranks')
    s.opened = false; s.ms = null                                                  // the next day
    const sent = posts.length
    await page.locator('.radio-inputs .radio').nth(1).click()
    await begin.waitFor()
    check(posts.length === sent, 'a new day started its clock without Start')
  }, { theme, tab: 'daily' })
}

// ── What fits on the screen without scrolling ──
const SCREENS = [[390, 844], [1440, 900], [390, 750], [390, 664], [1024, 768]]
for (const [at, width, height] of [...[3, BIG].flatMap(at => SCREENS.map(s => [at, ...s])), ...TIERS.flatMap(at => SCREENS.slice(0, 2).map(s => [at, ...s]))]) {
  await scenario(`level ${at} fits ${height}`, width, async ({ page, board, shot, check }) => {
    await board.waitFor()
    await frames(page, 600)
    const { bottom, foot, edge } = await page.evaluate(() => {
      const box = s => document.querySelector(s)?.getBoundingClientRect()
      const bar = [...document.querySelectorAll('nav, .dock, .glass-dock')].map(e => e.getBoundingClientRect()).filter(b => b.top > innerHeight / 2 && b.width > innerWidth / 2)
      return { bottom: box('.cp-stage').bottom, foot: box('.cp-foot').bottom, edge: Math.min(innerHeight, ...bar.map(b => b.top)) }
    })
    await shot(`fit-${at}-${height}`)
    check(Math.max(foot, width < 992 ? 0 : bottom) <= edge, 'the puzzle does not fit the screen')
    return `board ends ${Math.round(bottom)}, button ${Math.round(foot)}, free to ${Math.round(edge)}, board ${Math.round((await board.boundingBox()).width)} wide`
  }, { height, at })
}

await scenario('keyboard, in English', 1440, async ({ page, check, cells, mark, shot }) => {
  await cells.first().focus()
  await page.keyboard.press('ArrowDown'); await page.keyboard.press('ArrowRight'); await page.keyboard.press(' ')
  check(await mark(6) === 'cross', 'Space makes no cross')
  for (let c = 1; c < RIGHT[1]; c++) await page.keyboard.press('ArrowRight')
  if (!RIGHT[1]) await page.keyboard.press('ArrowLeft')
  await page.keyboard.press('Enter')
  check(await mark(5 + RIGHT[1]) === 'cat', 'Enter places no cat')
  await shot('english')
}, { lang: 'en' })


// ── For the eye ──
for (const width of SHOTS && ENGINE === 'chromium' ? [390, 1440] : []) {
  await scenario('recording', width, async ({ page, cat, swipe }) => {
    await sleep(6500)
    const n = N, at = r => r * n + RIGHT[r]
    for (let r = 0; r < n; r++) {
      await cat(at(r)); await sleep(500)
      const row = Array.from({ length: n }, (_, c) => r * n + c).filter(i => i !== at(r)), left = row.filter(i => i < at(r)).reverse(), right = row.filter(i => i > at(r))
      if (r < 2) for (const side of [left, right]) if (side.length > 1) { await swipe([side[0], side.at(-1)], 35); await sleep(300) }
      if (r === 1) { await cat(4 * n + [0, 1, 2, 3, 4].find(c => c !== RIGHT[4] && c !== RIGHT[0] && c !== RIGHT[1])); await sleep(700) }
    }
    await sleep(2600)
    await page.locator('.cp-foot .btn').first().click()
    await sleep(1500)
  }, { video: true })
}

printTable(rows, ['scenario', 'width', 'theme', 'result', 'detail'])
await browser.close()
await server.stop()
process.exit(rows.some(r => r.result === 'FAIL') ? 1 : 0)
