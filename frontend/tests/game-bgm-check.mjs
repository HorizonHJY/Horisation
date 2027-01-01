// The games' background music in a real browser (mocked API), at 390 and 1440:
// silent and not downloaded before a tap, a low level, mute, a page in the
// background, leaving, a file that fails, and the seam of the loop.
//
//   PLAYWRIGHT_MODULE=… [ENGINE=webkit] node tests/game-bgm-check.mjs
import { readFileSync } from 'node:fs'
import path from 'node:path'
import { REPO, ensureServer, collectErrors, launchBrowser, loadPlaywright, json, mockApi, printTable, quietInit, sleep } from './smoke-lib.mjs'

const [level, regions] = Object.entries(JSON.parse(readFileSync(path.join(REPO, 'Backend/data/cat_levels.json'), 'utf8')).start)[0]
const GAMES = [
  { name: 'gomoku', url: '/fun/gomoku-online?ai=easy', file: 'gomoku-bgm', key: 'gomoku.sound.v1', seconds: 84, field: '.gk-board__svg', mute: '.gk-head [aria-pressed]', leave: '[data-act="leave"]', go: '[data-act="confirm"]', drew: '.gk-piece' },
  { name: 'cats', url: '/fun/cat-puzzle', file: 'cat-bgm', seconds: 640 / 9, key: 'cat-puzzle.sound.v1', field: '.cp-stage .cp-cell', mute: '.cp-foot [aria-pressed]', leave: '[data-tab="ranks"]', left: '.cp-ranks .cp-cover', go: '.cp-stage .cp-cell >> nth=1', drew: '.cp-stage [data-mark="cross"] >> nth=1',
    mock: ['**/api/cat-puzzle/**', json({ ok: true, level: Number(level), regions, number: 1, of: 5, rows: [] })] },
]
const VIEWS = { 390: { viewport: { width: 390, height: 844 }, hasTouch: true, isMobile: true }, 1440: { viewport: { width: 1440, height: 900 } } }

const server = await ensureServer()
const browser = await launchBrowser((await loadPlaywright())[process.env.ENGINE || 'chromium'])
const rows = []

async function scenario(game, name, width, fn, { muted, broken } = {}) {
  const context = await browser.newContext({ ...VIEWS[width], serviceWorkers: 'block' })
  await mockApi(context)
  if (game.mock) await context.route(...game.mock)
  const page = await context.newPage(), files = [], problems = []
  page.setDefaultTimeout(10_000)
  page.on('request', r => r.url().includes('-bgm') && files.push(r.url()))
  if (broken) await context.route('**/*-bgm*.mp3', route => route.fulfill({ status: 200, contentType: 'text/html', body: '<html></html>' }))   // what Flask answers for a missing file
  await quietInit(page, 'zh')
  if (muted) await page.addInitScript(key => localStorage.setItem(key, 'off'), game.key)
  // Every context the page opens, and a meter on what each sends to the speaker.
  await page.addInitScript(() => {
    const Real = window.AudioContext, connect = AudioNode.prototype.connect
    window.heard = []
    window.AudioContext = class extends Real { constructor(...a) { super(...a); window.heard.push(this); this.meter = this.createAnalyser(); this.meter.fftSize = 32768 } }
    AudioNode.prototype.connect = function (to, ...rest) { if (to === this.context.destination && this.context.meter) connect.call(this, this.context.meter); return connect.call(this, to, ...rest) }
    window.level = (i) => { const c = window.heard[i]; if (!c) return 0; const d = new Float32Array(c.meter.fftSize); c.meter.getFloatTimeDomainData(d); return Math.sqrt(d.reduce((s, v) => s + v * v, 0) / d.length) }
  })
  const errs = collectErrors(page), check = (ok, msg) => { if (!ok) problems.push(msg) }
  const states = () => page.evaluate(() => window.heard.map(c => c.state))
  const until = async (what, msg, ms = 6000) => { const end = Date.now() + ms; while (!(await what())) { if (Date.now() > end) { problems.push(`${msg} (${await states()})`); return } await sleep(100) } }
  const tap = async () => { const b = await page.locator(game.field).first().boundingBox(), at = [b.x + b.width / 2, b.y + b.height / 2]; return width === 390 ? page.touchscreen.tap(...at) : page.mouse.click(...at) }
  const music = () => page.evaluate(() => window.level(1))
  let detail = ''
  try {
    await page.goto(server.base + game.url, { waitUntil: 'networkidle' })
    await page.locator(game.field).first().waitFor()
    detail = await fn({ page, check, until, tap, music, states, files }) || ''
    check(!errs.pageerrors.length, `pageerror: ${errs.pageerrors[0]}`)
  } catch (e) { problems.push(String(e).split('\n')[0]) }
  rows.push({ game: game.name, scenario: name, width, result: problems.length ? 'FAIL' : 'PASS', detail: problems.join('; ') || detail })
  await context.close()
}

for (const game of GAMES) {
  for (const width of [390, 1440]) {
    await scenario(game, 'plays', width, async ({ page, check, until, tap, music, states, files }) => {
      check(!files.length && !(await states()).length, 'something loaded before the tap')
      await tap()
      await until(async () => await music() > 0.001, 'no music after a tap')
      await sleep(800)
      const loud = await music()
      check(loud < 0.02, 'the music is too loud')
      await page.locator(game.go).click()
      await until(() => page.locator(game.drew).count(), 'the game does not go on')
      check(files.length === 1, `${files.length} downloads`)
      check((await states()).length === 2, 'more than the cues and one music')

      await page.locator(game.mute).click()
      await until(async () => (await states())[1] === 'suspended', 'mute does not stop it')
      await page.locator(game.mute).click()
      await until(async () => (await states())[1] === 'running', 'it does not come back after mute')

      const hide = hidden => page.evaluate((hidden) => { Object.defineProperty(document, 'hidden', { configurable: true, get: () => hidden }); document.dispatchEvent(new Event('visibilitychange')) }, hidden)
      await hide(true)
      await until(async () => (await states())[1] === 'suspended', 'it plays in the background', 1000)
      await hide(false)
      await until(async () => (await states())[1] === 'running' && await music() > 0.001, 'it does not come back from the background')
      check(files.length === 1, 'it was downloaded again')

      await page.locator(game.leave).click()
      if (game.left) await page.locator(game.left).waitFor()
      await until(async () => (await states()).every(s => s === 'closed'), 'it plays on after leaving', 3000)
      return `rms ${(20 * Math.log10(loud)).toFixed(1)} dBFS`
    })
  }
  await scenario(game, 'muted', 390, async ({ check, tap, states, files }) => {
    await tap(); await sleep(800)
    check(!files.length && !(await states()).length, 'a muted player downloaded it')
  }, { muted: true })
  await scenario(game, 'broken file', 390, async ({ page, until, tap, states, check }) => {
    await tap(); await sleep(500); await page.locator(game.go).click()
    await until(() => page.locator(game.drew).count(), 'the game stops without music')
    check((await states())[0] === 'running', 'the cues are gone')
  }, { broken: true })
  // The browser's own decoder and its own loop: the seconds round the seam are the same as the same seconds without one.
  await scenario(game, 'seam', 1440, async ({ page, check, tap, files, until }) => {
    await tap(); await until(() => files.length, 'no file')
    const { apart, signal, length } = await page.evaluate(async ({ url, seconds }) => {
      const file = await (await fetch(url)).arrayBuffer(), rate = 48000, pad = 0.1
      const buffer = await new Promise((ok, no) => new OfflineAudioContext(2, 1, rate).decodeAudioData(file, ok, no))
      const render = async (loop, from) => {
        const own = new OfflineAudioContext(2, rate * 0.16, rate), source = own.createBufferSource()
        Object.assign(source, { buffer, loop, loopStart: pad, loopEnd: pad + seconds })
        source.connect(own.destination); source.start(0, from)
        return (await own.startRendering()).getChannelData(0)
      }
      // 80 ms before the seam to 80 ms after it; the file carries the same music past its seam
      const looped = await render(true, pad + seconds - 0.08), straight = await render(false, pad + seconds - 0.08)
      const rms = f => Math.sqrt(looped.reduce((s, _, i) => s + f(i) ** 2, 0) / looped.length)
      return { apart: rms(i => looped[i] - straight[i]), signal: rms(i => straight[i]), length: buffer.duration }
    }, { url: files[0], seconds: game.seconds })
    const db = 20 * Math.log10(apart / signal)
    check(length >= game.seconds + 0.19, `the file is ${length} s`)
    check(db < -15, `the seam differs by ${db.toFixed(1)} dB`)
    return `${db.toFixed(1)} dB apart`
  })
}

printTable(rows, ['game', 'scenario', 'width', 'result', 'detail'])
await browser.close()
await server.stop()
process.exit(rows.some(r => r.result === 'FAIL') ? 1 : 0)
