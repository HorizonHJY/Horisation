// Cheese Thief, one whole round with real accounts in real browsers.
//
// Unlike the other checks in this folder nothing is mocked: it needs a running
// instance (Flask serving the built app, or Vite proxying to Flask) and N test
// accounts on it. Each account gets its own browser context at 390 × 844; the
// script follows the server's clock, taps for everybody every hour, and takes
// a screenshot of every phase.
//
//   TEST_URL            the instance, e.g. http://127.0.0.1:5311
//   CT_ACCOUNTS         path to a JSON file {"username": "password", ...}
//                       (test accounts of a LOCAL instance only)
//   CT_PLAYERS          how many of them play, 4–8 (default 5)
//   CT_LANG             zh | en (default zh)
//   SHOT_DIR            where the images go
//   PLAYWRIGHT_MODULE, CHROME_PATH   as in tests/README.md
//
// What it asserts
//   • a signed-out visitor who opens the room link logs in and lands in the room
//   • every player sees every phase, in order, without a page error
//   • asleep and awake night boards have the same tiles in the same places,
//     the same background, and differ in only a small share of pixels
//   • the result on screen is the result the API reports
// It also writes night-pair.png: one asleep and one awake phone side by side.
import assert from 'node:assert/strict'
import fs from 'node:fs/promises'
import path from 'node:path'
import { fileURLToPath } from 'node:url'
import { launchBrowser, loadPlaywright, sleep } from './smoke-lib.mjs'

const base = (process.env.TEST_URL || '').replace(/\/$/, '')
if (!base) throw new Error('Set TEST_URL to a running instance')
if (!/^https?:\/\/(localhost|127\.0\.0\.1|\[::1\])(:\d+)?$/.test(base)) throw new Error('TEST_URL must be a local instance')
if (!process.env.CT_ACCOUNTS) throw new Error('Set CT_ACCOUNTS to a JSON file of test accounts')
const accounts = Object.entries(JSON.parse(await fs.readFile(process.env.CT_ACCOUNTS, 'utf8')))
const N = Number(process.env.CT_PLAYERS || 5)
assert.ok(N >= 4 && N <= 8 && accounts.length >= N, `need ${N} accounts`)
const lang = process.env.CT_LANG === 'en' ? 'en' : 'zh'
const out = process.env.SHOT_DIR || fileURLToPath(new URL('../../Doc/fix-shots/20261224-cheese-thief/', import.meta.url))
await fs.mkdir(out, { recursive: true })

const { chromium } = await loadPlaywright()
const browser = await launchBrowser(chromium)
const problems = []
const PHONE = { viewport: { width: 390, height: 844 }, deviceScaleFactor: 2, isMobile: true, hasTouch: true }
const quiet = (l) => {
  try {
    localStorage.setItem('archbay.lang', l)
    localStorage.setItem('archbay.push_prompt.snoozed_until', String(Date.now() + 864e5))
  } catch { /* private mode */ }
}

async function open(i, { viaLoginForm = false } = {}) {
  const [username, password] = accounts[i]
  const context = await browser.newContext(PHONE)
  await context.addInitScript(quiet, lang)
  const page = await context.newPage()
  page.on('pageerror', e => problems.push(`${username}: ${e.message}`))
  page.on('console', m => { if (m.type() === 'error' && !/Failed to load resource/.test(m.text())) problems.push(`${username}: ${m.text().slice(0, 160)}`) })
  if (!viaLoginForm) {
    const r = await context.request.post(`${base}/api/auth/login`, { data: { username, password } })
    assert.equal(r.status(), 200, `login ${username}`)
  }
  return { i, username, password, context, page }
}
const api = (p, method, url, body) => p.page.evaluate(async ([m, u, b]) => {
  const r = await fetch(u, { method: m, credentials: 'include', headers: { 'Content-Type': 'application/json' }, body: b ? JSON.stringify(b) : undefined })
  return r.json()
}, [method, url, body])
const shot = (p, name, fullPage = false) => p.page.screenshot({ path: path.join(out, `${name}.png`), fullPage })
const stageShot = async (p, name) => {
  await p.page.locator('.ct-stage').scrollIntoViewIfNeeded()
  await p.page.evaluate(() => window.scrollTo(0, document.querySelector('.ct-stage').getBoundingClientRect().top + window.scrollY - 8))
  await sleep(120)
  return shot(p, name)
}

// ── waiting room ─────────────────────────────────────────────────────────────
const players = []
players.push(await open(0))
const host = players[0]
await host.page.goto(`${base}/fun/cheese-thief`, { waitUntil: 'networkidle' })
await shot(host, '01-entry-390', true)
await host.page.locator('.ct-btn--primary').click()
await host.page.locator('.ct-code__value').waitFor()
const code = (await host.page.locator('.ct-code__value').innerText()).trim()
assert.match(code, /^[A-Z2-9]{6}$/)
assert.ok(host.page.url().includes(`room=${code}`), 'the room is in the address bar')
const link = `${base}/fun/cheese-thief?room=${code}`

// The second player arrives signed out, through the shared link.
const second = await open(1, { viaLoginForm: true })
players.push(second)
await second.page.goto(link, { waitUntil: 'networkidle' })
assert.ok(second.page.url().includes('/login'), 'a signed-out visitor is sent to log in')
await second.page.locator('input[autocomplete="username"]').fill(second.username)
await second.page.locator('input[autocomplete="current-password"]').fill(second.password)
await second.page.locator('form button[type="submit"]').click()
await second.page.locator('.ct-code__value').waitFor({ timeout: 15000 })
assert.equal((await second.page.locator('.ct-code__value').innerText()).trim(), code, 'login returns to the same room')

for (let i = 2; i < N; i++) {
  const p = await open(i)
  players.push(p)
  await p.page.goto(link, { waitUntil: 'networkidle' })
  await p.page.locator('.ct-code__value').waitFor()
}
await host.page.locator(`.ct-roster .ct-seat:not(.ct-seat--empty) >> nth=${N - 1}`).waitFor({ timeout: 8000 })
await shot(host, '02-lobby-host-390', true)
await shot(players[2], '02-lobby-guest-390', true)
await host.page.setViewportSize({ width: 1440, height: 900 })
await sleep(300)
await shot(host, '02-lobby-host-1440', true)
await host.page.setViewportSize(PHONE.viewport)

// ── follow the server's clock ────────────────────────────────────────────────
const stateOf = async (p) => (await api(p, 'GET', `/api/cheese-thief/rooms/${code}`)).room
const seen = []
async function waitPhase(name, hour = null, timeout = 240000) {
  const until = Date.now() + timeout
  while (Date.now() < until) {
    const st = await stateOf(host)
    if (st.phase.name === name && (hour == null || st.phase.hour === hour)) { seen.push(hour ? `${name}${hour}` : name); return st }
    await sleep(150)
  }
  throw new Error(`timed out waiting for ${name} ${hour ?? ''}`)
}
const everyone = (fn) => Promise.all(players.map(fn))
const settle = (p, selector) => p.page.locator(selector).first().waitFor({ timeout: 6000 })
async function hold(p, name) {
  const box = await p.page.locator('.ct-hold').boundingBox()
  await p.page.mouse.move(box.x + box.width / 2, box.y + box.height / 2)
  await p.page.mouse.down()
  await p.page.locator('.ct-hold__face').waitFor({ timeout: 3000 })
  await sleep(250)
  await stageShot(p, name)
  await p.page.mouse.up()
  await p.page.locator('.ct-hold__back').waitFor({ timeout: 3000 })
}

await host.page.locator('.ct-hostbox .ct-btn--primary').click()
await waitPhase('prep')
await settle(players[1], '.ct-prep')
await stageShot(players[1], '03-prep-390')

await waitPhase('role')
await everyone(p => settle(p, '.ct-hold'))
await sleep(900)
await stageShot(players[1], '04-role-covered-390')
const roles = await everyone(async p => (await stateOf(p)).me)
const thiefAt = roles.findIndex(r => r.role === 'thief')
assert.ok(thiefAt >= 0 && roles.filter(r => r.role === 'thief').length === 1, 'exactly one thief')
const thief = players[thiefAt]
const aSleepy = players[roles.findIndex(r => r.role === 'sleepy')]
await hold(thief, '04-role-thief-held-390')
await hold(aSleepy, '04-role-sleepy-held-390')
assert.equal(await aSleepy.page.locator('.ct-hold__face').count(), 0, 'nothing secret stays in the page after letting go')

// ── six hours ────────────────────────────────────────────────────────────────
let pair = null
const nightFacts = []
for (let hour = 1; hour <= 6; hour++) {
  await waitPhase('night', hour)
  await everyone(p => settle(p, '.ct-tiles .ct-tile'))
  await sleep(700)                                      // let every phone poll into this hour
  const views = await everyone(async p => (await stateOf(p)).me)
  const awake = players.filter((_, k) => views[k]?.awake)
  const asleep = players.filter((_, k) => views[k] && !views[k].awake)
  if (asleep.length) await stageShot(asleep[0], `05-night-${hour}-asleep-390`)
  if (awake.length) await stageShot(awake[0], `05-night-${hour}-awake-390`)
  if (!pair && awake.length && asleep.length) {
    const measure = (p) => p.page.evaluate(() => ({
      tiles: [...document.querySelectorAll('.ct-tile')].map(t => { const r = t.getBoundingClientRect(); return [Math.round(r.x), Math.round(r.y - document.querySelector('.ct-stage').getBoundingClientRect().y), Math.round(r.width), Math.round(r.height)] }),
      tileBg: getComputedStyle(document.querySelector('.ct-tile')).backgroundColor,
      stageBg: getComputedStyle(document.querySelector('.ct-stage')).backgroundColor,
      noteBox: (() => { const r = document.querySelector('.ct-board__note').getBoundingClientRect(); return [Math.round(r.width), Math.round(r.height)] })(),
      buttons: document.querySelectorAll('.ct-stage__panel button').length,
    }))
    const [a, b] = [await measure(asleep[0]), await measure(awake[0])]
    assert.deepEqual(a.tiles, b.tiles, 'asleep and awake tiles sit in the same places')
    assert.equal(a.tileBg, b.tileBg); assert.equal(a.stageBg, b.stageBg)
    assert.deepEqual(a.noteBox, b.noteBox, 'the note above the tiles is the same size')
    assert.equal(a.buttons, b.buttons, 'the same number of things to tap')
    pair = { hour, asleep: `05-night-${hour}-asleep-390`, awake: `05-night-${hour}-awake-390`, layout: a }
  }
  // Everybody taps one tile, whoever they are.
  await everyone(async (p, k) => {
    const tile = p.page.locator('.ct-tile').nth((hour + k) % (N - 1))
    await tile.click()
    await p.page.locator('.ct-tile.is-picked').waitFor({ timeout: 3000 })
  })
  const peeker = players.find((_, k) => views[k]?.can_peek)
  if (peeker) { await sleep(500); await stageShot(peeker, `05-night-${hour}-peeked-390`) }
  nightFacts.push({ hour, awake: awake.map(p => p.username), peek: Boolean(peeker) })
}

// ── accomplice step (5+ players) ─────────────────────────────────────────────
if (N > 4) {
  await waitPhase('pick')
  await everyone(p => settle(p, '.ct-tiles .ct-tile'))
  await sleep(700)
  const mine = (await stateOf(thief)).me
  await stageShot(thief, '06-pick-thief-390')
  await stageShot(aSleepy, '06-pick-other-390')
  const taps = Math.max(1, (await stateOf(host)).config.accomplice_count)
  await everyone(async (p) => {
    const names = await p.page.locator('.ct-tile .ct-tile__name').allInnerTexts()
    let order = names.map((_, k) => k)
    if (p === thief && mine.choose > 0) {
      const st = await stateOf(p)
      const wanted = mine.candidates.map(u => st.players.find(x => x.username === u).display_name)
      order = order.filter(k => wanted.includes(names[k]))
    }
    for (const k of order.slice(0, taps)) await p.page.locator('.ct-tile').nth(k).click()
  })
  await sleep(500)
  await stageShot(thief, '06-pick-thief-done-390')
}

await waitPhase('recheck')
await everyone(p => settle(p, '.ct-hold'))
await sleep(900)
const finals = await everyone(async p => (await stateOf(p)).me)
await hold(thief, '07-recheck-thief-held-390')
const accompliceAt = finals.findIndex(r => r.role === 'accomplice')
if (accompliceAt >= 0) await hold(players[accompliceAt], '07-recheck-accomplice-held-390')

// ── morning ──────────────────────────────────────────────────────────────────
await waitPhase('discuss')
await everyone(p => settle(p, '.ct-talk'))
await sleep(3200)                                      // the lid lifts, the sun comes up
await stageShot(players[1], '08-discuss-390')
await shot(host, '08-discuss-host-390', true)
await hold(aSleepy, '08-discuss-memo-held-390')
await host.page.locator('.ct-talk .ct-btn--primary').click()

await waitPhase('vote')
await everyone(p => settle(p, '.ct-tiles--vote .ct-tile'))
const roster = (await stateOf(host)).players
const thiefName = roster.find(x => x.username === thief.username).display_name
await players[thief === players[1] ? 2 : 1].page.locator('.ct-tile', { hasText: thiefName }).click()
await stageShot(players[thief === players[1] ? 2 : 1], '09-vote-390')
await everyone(async (p) => {
  const target = p === thief ? p.page.locator('.ct-tile').first() : p.page.locator('.ct-tile', { hasText: thiefName })
  await target.click()
  await p.page.locator('.ct-votepanel .ct-btn--primary').click()
})

// ── result ───────────────────────────────────────────────────────────────────
const final = await waitPhase('result')
await everyone(p => settle(p, '.ct-verdict'))
assert.equal(final.result.winner, 'sleepy')
assert.deepEqual(final.result.flipped, [thief.username])
assert.equal(await aSleepy.page.locator('.ct-verdict--sleepy').count(), 1)
assert.equal(await host.page.locator('.ct-flip').count(), 1)
assert.equal(await host.page.locator('.ct-nightlog li').count(), 6)
assert.equal(await host.page.locator('.ct-nightlog li.is-theft').count(), 1)
await sleep(3600)                                      // card turned, cheese carried off
await shot(aSleepy, '10-result-390', true)
await shot(thief, '10-result-thief-390', true)
await host.page.setViewportSize({ width: 1440, height: 900 })
await sleep(400)
await shot(host, '10-result-1440', true)
await host.page.setViewportSize(PHONE.viewport)

// Same table again, no rejoining.
await host.page.locator('.ct-result .ct-btn--primary').click()
await host.page.locator('.ct-code__value').waitFor({ timeout: 6000 })
await players[3].page.locator('.ct-code__value').waitFor({ timeout: 8000 })
assert.equal(await players[3].page.locator('.ct-roster .ct-seat:not(.ct-seat--empty)').count(), N)

// ── asleep next to awake ─────────────────────────────────────────────────────
assert.ok(pair, 'no hour had both an asleep and an awake player to compare')
const b64 = async (name) => (await fs.readFile(path.join(out, `${name}.png`))).toString('base64')
const sheet = await browser.newPage({ viewport: { width: 860, height: 960 }, deviceScaleFactor: 1 })
await sheet.setContent(`<body style="margin:0;background:#f1ede4;font:15px system-ui;color:#333">
  <div style="display:flex;gap:28px;padding:24px;justify-content:center">
    <figure style="margin:0"><img id="a" width="390" src="data:image/png;base64,${await b64(pair.asleep)}"><figcaption style="padding-top:8px;text-align:center">A</figcaption></figure>
    <figure style="margin:0"><img id="b" width="390" src="data:image/png;base64,${await b64(pair.awake)}"><figcaption style="padding-top:8px;text-align:center">B</figcaption></figure>
  </div></body>`)
await sheet.waitForFunction(() => [...document.images].every(i => i.complete && i.naturalWidth))
const diff = await sheet.evaluate(() => {
  const px = (img) => { const c = document.createElement('canvas'); c.width = img.naturalWidth; c.height = img.naturalHeight; const g = c.getContext('2d'); g.drawImage(img, 0, 0); return g.getImageData(0, 0, c.width, c.height) }
  const [a, b] = [px(document.getElementById('a')), px(document.getElementById('b'))]
  let changed = 0, sumA = 0, sumB = 0
  for (let i = 0; i < a.data.length; i += 4) {
    const d = Math.abs(a.data[i] - b.data[i]) + Math.abs(a.data[i + 1] - b.data[i + 1]) + Math.abs(a.data[i + 2] - b.data[i + 2])
    if (d > 48) changed++
    sumA += a.data[i] + a.data[i + 1] + a.data[i + 2]; sumB += b.data[i] + b.data[i + 1] + b.data[i + 2]
  }
  const n = a.data.length / 4
  return { changedShare: changed / n, brightnessA: sumA / n / 3, brightnessB: sumB / n / 3 }
})
await sheet.screenshot({ path: path.join(out, 'night-pair.png'), fullPage: true })
assert.ok(diff.changedShare < 0.04, `asleep and awake differ in ${(diff.changedShare * 100).toFixed(2)}% of pixels`)
assert.ok(Math.abs(diff.brightnessA - diff.brightnessB) < 2, 'the two screens are equally bright')

const expected = ['prep', 'role', 'night1', 'night2', 'night3', 'night4', 'night5', 'night6', ...(N > 4 ? ['pick'] : []), 'recheck', 'discuss', 'vote', 'result']
assert.deepEqual(seen, expected, 'every phase, in order')
assert.deepEqual(problems, [], 'no page or console errors')

await fs.writeFile(path.join(out, 'live-run.json'), JSON.stringify({
  players: N, lang, phases: seen, night: nightFacts.map(n => ({ hour: n.hour, awake: n.awake.length, peek: n.peek })),
  pair: { hour: pair.hour, tiles: pair.layout.tiles.length, changedPixelShare: Number(diff.changedShare.toFixed(4)), brightness: [Math.round(diff.brightnessA), Math.round(diff.brightnessB)] },
  winner: final.result.winner, accomplices: final.result.accomplices.length, accomplice_how: final.result.accomplice_how,
}, null, 2))
console.log(`OK ${N} players, phases: ${seen.join(' ')}`)
console.log(`night pair (hour ${pair.hour}): ${(diff.changedShare * 100).toFixed(2)}% of pixels differ, brightness ${diff.brightnessA.toFixed(1)} vs ${diff.brightnessB.toFixed(1)}`)
await browser.close()
