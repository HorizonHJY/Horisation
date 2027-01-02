// Cheese Thief, one whole round with real accounts in real browsers.
//
// Unlike the other checks in this folder nothing is mocked: it needs a running
// instance (Flask serving the built app, or Vite proxying to Flask) and N test
// accounts on it. Each account gets its own browser context at 390 × 844; the
// script follows the server's clock, taps only where the game allows a tap
// (the peek, the thief's choice), and takes a screenshot of every phase.
//
//   TEST_URL            the instance, e.g. http://127.0.0.1:5311
//   CT_ACCOUNTS         path to a JSON file {"username": "password", ...}
//                       (test accounts of a LOCAL instance only)
//   CT_PLAYERS          how many of them play, 4–8 (default 5)
//   CT_LANG             zh | en (default zh)
//   CT_ADVANCED         1 = the host picks an advanced round (6–8 players) and
//                       the table votes for the scapegoat
//   SHOT_DIR            where the images go (default: a folder in the OS temp
//                       directory; screenshots are not kept in the repo)
//   PLAYWRIGHT_MODULE, CHROME_PATH   as in tests/README.md
//
// What it asserts
//   • a signed-out visitor who opens the room link logs in and lands in the room
//   • a guest changes seat and look, the host sends a player out and the
//     player comes back with the link
//   • the host's pace settings reach every phone and the round keeps to them
//   • below six players the advanced game cannot be chosen, and the choice comes
//     back when the sixth does
//   • every player sees every phase, in order, without a page error
//   • only the host's phone speaks, and it speaks the sixteen calls in order
//     (fourteen with four players); a phone that is asleep cannot press a tile
//   • asleep and awake night boards have the same tiles in the same places,
//     the same background, and differ in only a small share of pixels
//   • the phone's bottom bar is away from the deal to the last vote, back
//     in the lobby and on the result, and a toast rides above it
//   • the result on screen is the result the API reports
// It also writes night-pair.png: one asleep and one awake phone side by side.
import assert from 'node:assert/strict'
import fs from 'node:fs/promises'
import os from 'node:os'
import path from 'node:path'
import { launchBrowser, loadPlaywright, sleep } from './smoke-lib.mjs'

const base = (process.env.TEST_URL || '').replace(/\/$/, '')
if (!base) throw new Error('Set TEST_URL to a running instance')
if (!/^https?:\/\/(localhost|127\.0\.0\.1|\[::1\])(:\d+)?$/.test(base)) throw new Error('TEST_URL must be a local instance')
if (!process.env.CT_ACCOUNTS) throw new Error('Set CT_ACCOUNTS to a JSON file of test accounts')
const accounts = Object.entries(JSON.parse(await fs.readFile(process.env.CT_ACCOUNTS, 'utf8')))
const N = Number(process.env.CT_PLAYERS || 5)
assert.ok(N >= 4 && N <= 8 && accounts.length >= N, `need ${N} accounts`)
const advanced = process.env.CT_ADVANCED === '1'
assert.ok(!advanced || N >= 6, 'an advanced round needs 6 players')
const lang = process.env.CT_LANG === 'en' ? 'en' : 'zh'
const out = process.env.SHOT_DIR || path.join(os.tmpdir(), 'cheese-thief-shots')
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
  // Record what this phone says aloud; the calls themselves are not played.
  await context.addInitScript(() => {
    window.__ctSpoken = []
    if (!window.speechSynthesis) return
    const speak = window.speechSynthesis.speak.bind(window.speechSynthesis)
    window.speechSynthesis.speak = (u) => { if (u.text.trim()) window.__ctSpoken.push(u.text); else speak(u) }
  })
  const page = await context.newPage()
  page.on('pageerror', e => problems.push(`${username}: ${e.message}`))
  page.on('console', m => { if (m.type() === 'error' && !/Failed to load resource/.test(m.text())) problems.push(`${username}: ${m.text().slice(0, 160)}`) })
  // The account's saved language wins over the browser's, so set it first
  // (through a throwaway session for the player who arrives signed out).
  const setup = viaLoginForm ? await browser.newContext() : context
  const r = await setup.request.post(`${base}/api/auth/login`, { data: { username, password } })
  assert.equal(r.status(), 200, `login ${username}`)
  await setup.request.put(`${base}/api/auth/accept-terms`)   // the consent gate
  await setup.request.patch(`${base}/api/auth/me/settings`, { data: { lang } })
  if (viaLoginForm) await setup.close()
  return { i, username, password, context, page }
}
const api = (p, method, url, body) => p.page.evaluate(async ([m, u, b]) => {
  const r = await fetch(u, { method: m, credentials: 'include', headers: { 'Content-Type': 'application/json' }, body: b ? JSON.stringify(b) : undefined })
  return r.json()
}, [method, url, body])
const shot = (p, name, fullPage = false) => p.page.screenshot({ path: path.join(out, `${name}.png`), fullPage })
const stageShot = async (p, name) => {
  await p.page.locator('.pt-stage').scrollIntoViewIfNeeded()
  // Bootstrap makes the page scroll smoothly: without 'instant' the picture can catch it halfway.
  await p.page.evaluate(() => window.scrollTo({ top: document.querySelector('.pt-stage').getBoundingClientRect().top + window.scrollY - 8, behavior: 'instant' }))
  await sleep(120)
  // At rest, not halfway through the evening's 2 s fade: two phones are photographed one after the other.
  await p.page.evaluate(() => document.getAnimations().forEach(a => { if (a instanceof CSSTransition) a.finish() }))
  return shot(p, name)
}

// ── waiting room ─────────────────────────────────────────────────────────────
const players = []
players.push(await open(0))
const host = players[0]
await host.page.goto(`${base}/fun/cheese-thief`, { waitUntil: 'networkidle' })
await shot(host, '01-entry-390', true)
await host.page.locator('.pt-btn--primary').click()
await host.page.locator('.pt-code__value').waitFor()
const code = (await host.page.locator('.pt-code__value').innerText()).trim()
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
await second.page.locator('.pt-code__value').waitFor({ timeout: 15000 })
assert.equal((await second.page.locator('.pt-code__value').innerText()).trim(), code, 'login returns to the same room')

for (let i = 2; i < N; i++) {
  const p = await open(i)
  players.push(p)
  await p.page.goto(link, { waitUntil: 'networkidle' })
  await p.page.locator('.pt-code__value').waitFor()
}
const stateOf = async (p) => (await api(p, 'GET', `/api/cheese-thief/rooms/${code}`)).room
await host.page.locator(`.pt-roster .pt-seat:not(.pt-seat--empty) >> nth=${N - 1}`).waitFor({ timeout: 8000 })
// The bottom bar: there in the lobby, and the page's toast clears it.
const dockIs = (p, want) => p.page.waitForFunction((up) => {
  const bar = document.querySelector('.glass-dock')
  return bar && bar.classList.contains('is-away') === !up && bar.hasAttribute('inert') === !up
}, want === 'up', { timeout: 4000 }).catch(() => { throw new Error(`${p.username}: the bottom bar should be ${want}`) })
await Promise.all(players.map(p => dockIs(p, 'up')))
await players[2].page.locator('.pt-code__actions .pt-chip').last().click()
await players[2].page.locator('.pt-toast').waitFor({ timeout: 3000 })
const [toastEnd, dockTop] = await players[2].page.evaluate(() => [document.querySelector('.pt-toast').getBoundingClientRect().bottom, document.querySelector('.glass-dock').getBoundingClientRect().top])
assert.ok(toastEnd <= dockTop, `the toast (${toastEnd}) ends above the bar (${dockTop})`)
// The host lengthens the hour one step; a guest sees it and cannot change it.
assert.equal(await players[2].page.locator('.pt-step').count(), 0, 'guests have no controls')
assert.equal(await host.page.locator('.pt-step').count(), 3)
const before = (await api(host, 'GET', `/api/cheese-thief/rooms/${code}`)).room
await host.page.locator('.pt-step').first().locator('button').last().click()
const hourWanted = before.settings.hour + before.limits.hour.step
await host.page.waitForFunction(async ([c, want]) => {
  const r = await fetch(`/api/cheese-thief/rooms/${c}`, { credentials: 'include' }).then(x => x.json())
  return r.room.settings.hour === want
}, [code, hourWanted], { timeout: 6000 })
await players[2].page.locator('.pt-field__value', { hasText: String(hourWanted) }).first().waitFor({ timeout: 8000 })
// Plain or advanced: a switch for the host, a word for the guests.
const modes = host.page.locator('.pt-field [role="radiogroup"] .radio')
const modeIs = async (k) => {
  const word = (await modes.nth(k).innerText()).trim()
  await players[2].page.locator('.pt-field__value').first().filter({ hasText: word }).waitFor({ timeout: 8000 })
  await modes.nth(k).locator('input:checked').waitFor({ state: 'attached', timeout: 8000 })
}
assert.equal(await modes.count(), 2)
await modeIs(0)
assert.equal(await modes.nth(1).locator('input').isDisabled(), N < 6)
if (advanced) { await modes.nth(1).click(); await modeIs(1) }
// Seats and looks: a guest moves to the last seat and changes its mouse.
const mover = players[2]
const rowOf = async (p, username) => (await stateOf(p)).players.find(x => x.username === username)
const was = await rowOf(mover, mover.username)
if (N < 8) {
  await mover.page.locator('button.pt-seat').last().click()
  await host.page.locator('.pt-roster > li').nth(7).locator('.pt-seat__kick').waitFor({ timeout: 8000 })
  assert.equal((await rowOf(host, mover.username)).seat, 8, 'the guest sits in seat 8')
}
await mover.page.locator('.pt-roster__foot .pt-chip').click()
await mover.page.waitForFunction(async ([c, u, look]) => {
  const r = await fetch(`/api/cheese-thief/rooms/${c}`, { credentials: 'include' }).then(x => x.json())
  return r.room.players.find(x => x.username === u).look !== look
}, [code, mover.username, was.look], { timeout: 6000 })
// The host sends the last player out; that phone is back at the entry and can return.
const out1 = players[N - 1]
assert.equal(await mover.page.locator('.pt-seat__kick').count(), 0, 'guests cannot send anyone out')
const outName = (await rowOf(host, out1.username)).display_name
await host.page.locator('.pt-seat', { hasText: outName }).locator('.pt-seat__kick').click()
await host.page.locator('[role="dialog"] button').last().click()
await out1.page.locator('.pt-entry__cards').waitFor({ timeout: 8000 })
assert.ok(!out1.page.url().includes('room='), 'the room has left the address bar')
if (advanced && N === 6) {
  await modeIs(0)
  assert.equal(await modes.nth(1).locator('input').isDisabled(), true, 'five cannot play the advanced game')
  await shot(host, '02-lobby-five-390', true)
}
await out1.page.goto(link, { waitUntil: 'networkidle' })
await out1.page.locator('.pt-code__value').waitFor()
await modeIs(advanced ? 1 : 0)
await shot(host, '02-lobby-host-390', true)
await shot(players[2], '02-lobby-guest-390', true)
await host.page.setViewportSize({ width: 1440, height: 900 })
await sleep(300)
await shot(host, '02-lobby-host-1440', true)
await host.page.evaluate(() => { document.documentElement.dataset.theme = 'dark' })
await sleep(300)
await shot(host, '02-lobby-host-dark-1440', true)
await host.page.evaluate(() => { document.documentElement.dataset.theme = 'light' })
await host.page.setViewportSize(PHONE.viewport)

// ── follow the server's clock ────────────────────────────────────────────────
const seen = []
async function waitPhase(name, hour = null, timeout = 240000) {
  const until = Date.now() + timeout
  while (Date.now() < until) {
    const st = await stateOf(host)
    if (st.phase.name === name && (hour == null || st.phase.hour === hour)) {
      seen.push(hour ? `${name}${hour}` : name)
      await Promise.all(players.map(p => dockIs(p, name === 'result' ? 'up' : 'away')))
      return st
    }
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

await host.page.locator('.pt-hostbox .pt-btn--primary').click()
await waitPhase('prep')
await settle(players[1], '.ct-prep')
await stageShot(players[1], '03-prep-390')

const begun = await waitPhase('role')
assert.equal(begun.config.durations.hour, hourWanted, 'the round keeps the pace the host set')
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
assert.equal(roles.filter(r => r.role === 'scapegoat').length, advanced ? 1 : 0)
const goat = players[roles.findIndex(r => r.role === 'scapegoat')]
if (goat) await hold(goat, '04-role-scapegoat-held-390')
assert.equal(await aSleepy.page.locator('.ct-hold__face').count(), 0, 'nothing secret stays in the page after letting go')

// ── nightfall, then six hours ────────────────────────────────────────────────
await waitPhase('dusk')
await everyone(p => settle(p, '.ct-cue--big'))
await sleep(1500)
await stageShot(players[1], '05-dusk-390')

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
      tiles: [...document.querySelectorAll('.ct-tile')].map(t => { const r = t.getBoundingClientRect(); return [Math.round(r.x), Math.round(r.y - document.querySelector('.pt-stage').getBoundingClientRect().y), Math.round(r.width), Math.round(r.height)] }),
      tileBg: getComputedStyle(document.querySelector('.ct-tile')).backgroundColor,
      stageBg: getComputedStyle(document.querySelector('.pt-stage')).backgroundColor,
      noteBox: (() => { const r = document.querySelector('.ct-board__note').getBoundingClientRect(); return [Math.round(r.width), Math.round(r.height)] })(),
      buttons: document.querySelectorAll('.pt-stage__panel button').length,
    }))
    const [a, b] = [await measure(asleep[0]), await measure(awake[0])]
    assert.deepEqual(a.tiles, b.tiles, 'asleep and awake tiles sit in the same places')
    assert.equal(a.tileBg, b.tileBg); assert.equal(a.stageBg, b.stageBg)
    assert.deepEqual(a.noteBox, b.noteBox, 'the note above the tiles is the same size')
    assert.equal(a.buttons, b.buttons, 'the same number of things to tap')
    pair = { hour, asleep: `05-night-${hour}-asleep-390`, awake: `05-night-${hour}-awake-390`, layout: a }
  }
  // The same line is on every phone, and it is the hour's call.
  const cues = new Set(await everyone(p => p.page.locator('.ct-cue').innerText()))
  assert.equal(cues.size, 1, 'every phone shows the same call')
  // A phone that is asleep, or awake in company, cannot press anything.
  const idle = players.find((_, k) => views[k] && !views[k].can_peek)
  await idle.page.locator('.ct-tile').first().click({ force: true })
  await sleep(300)
  assert.equal(await idle.page.locator('.ct-tile.is-picked').count(), 0, 'no tap without a peek')
  const peeker = players.find((_, k) => views[k]?.can_peek)
  if (peeker) {
    await peeker.page.locator('.ct-tile').nth(hour % (N - 1)).click()
    await peeker.page.locator('.ct-tile.is-picked').waitFor({ timeout: 3000 })
    await sleep(500); await stageShot(peeker, `05-night-${hour}-peeked-390`)
  }
  nightFacts.push({ hour, awake: awake.map(p => p.username), peek: Boolean(peeker) })
}

// ── accomplice step (5+ players) ─────────────────────────────────────────────
if (N > 4) {
  await waitPhase('pick')
  await everyone(p => settle(p, '.ct-tiles .ct-tile'))
  await sleep(700)
  const mine = (await stateOf(thief)).me
  // The button is on every phone and looks the same on each, before, during
  // and after the choice: nothing about it says whose phone is the thief's.
  const confirmOf = (p) => p.page.locator('.ct-board__confirm').evaluate(b => {
    const r = b.getBoundingClientRect(), s = document.querySelector('.pt-stage').getBoundingClientRect(), c = getComputedStyle(b)
    return [b.innerText, Math.round(r.x - s.x), Math.round(r.y - s.y), Math.round(r.width), Math.round(r.height), c.backgroundImage, c.color, c.opacity, c.boxShadow, c.filter].join('|')
  })
  const sameButton = async (when) => {
    const looks = await everyone(confirmOf)
    assert.equal(new Set(looks).size, 1, `the button gives the thief away ${when}: ${[...new Set(looks)].join(' <> ')}`)
  }
  await sameButton('before the choice')
  const reach = await thief.page.evaluate(() => Math.round(document.querySelector('.ct-board__confirm').getBoundingClientRect().bottom - document.querySelector('.pt-stage').getBoundingClientRect().top))
  console.log(`confirm button ends ${reach}px into the stage`)
  assert.ok(reach <= 700, 'the button is in reach without scrolling past the tiles')
  await Promise.all([stageShot(thief, '06-pick-thief-390'), stageShot(aSleepy, '06-pick-other-390')])
  await aSleepy.page.locator('.ct-tile').first().click({ force: true })
  await aSleepy.page.locator('.ct-board__confirm').click({ force: true })
  await sleep(300)
  assert.equal(await aSleepy.page.locator('.ct-tile.is-picked').count(), 0, 'only the thief chooses')
  if (mine.choose > 0) {
    const st = await stateOf(thief)
    const names = await thief.page.locator('.ct-tile .ct-tile__name').allInnerTexts()
    const wanted = mine.candidates.map(u => st.players.find(x => x.username === u).display_name)
    const order = names.map((_, k) => k).filter(k => wanted.includes(names[k]))
    // at a table of eight the thief happens to pick the scapegoat
    const goatName = N === 8 && goat && st.players.find(x => x.username === goat.username).display_name
    order.sort((a, b) => (names[b] === goatName) - (names[a] === goatName))
    const tile = (k) => thief.page.locator('.ct-tile').nth(k)
    const pickedNames = () => thief.page.locator('.ct-tile.is-picked .ct-tile__name').allInnerTexts()
    const final = order.slice(0, mine.choose)
    const first = order.length > mine.choose ? order.slice(-mine.choose) : final
    for (const k of first) await tile(k).click()
    await thief.page.locator('.ct-tile.is-picked').nth(mine.choose - 1).waitFor({ timeout: 3000 })
    assert.equal((await stateOf(thief)).me.picked, null, 'choosing sends nothing')
    await stageShot(thief, '06-pick-thief-chosen-390')
    // change of mind: let go of the first choice, then take the others
    for (const k of first) await tile(k).click()
    assert.equal((await pickedNames()).length, 0, 'a second tap lets a tile go')
    for (const k of final) await tile(k).click()
    assert.deepEqual((await pickedNames()).sort(), final.map(k => names[k]).sort(), 'the new choice shows')
    await sameButton('with a full choice')
    await stageShot(thief, '06-pick-thief-changed-390')
    // at a table of six it is never confirmed: a full choice still counts when the call to close comes
    if (N !== 6) await thief.page.locator('.ct-board__confirm').click()
    // Polled from here: waitForFunction does not wait for an async function's answer.
    let sent = null
    for (const until = Date.now() + 20000; !sent && Date.now() < until; await sleep(150)) {
      const now = await stateOf(thief)
      sent = now.me.picked || (now.phase.name !== 'pick' && [])
    }
    assert.deepEqual(sent.map(u => st.players.find(x => x.username === u).display_name).sort(), final.map(k => names[k]).sort(), 'the last choice is the one that counts')
    if (N !== 6) await sameButton('once confirmed')      // at six the step is about to end
  }
  await stageShot(thief, '06-pick-thief-done-390')
  await thief.page.setViewportSize({ width: 1440, height: 900 })
  await stageShot(thief, '06-pick-thief-done-1440')
  await thief.page.setViewportSize(PHONE.viewport)
}

await waitPhase('dawn')
await everyone(p => settle(p, '.ct-cue--big'))
await sleep(2500)                                      // the sun comes up
await stageShot(players[1], '07-dawn-390')

await waitPhase('recheck')
await everyone(p => settle(p, '.ct-hold'))
await sleep(900)
const finals = await everyone(async p => (await stateOf(p)).me)
if (goat) assert.equal(finals[players.indexOf(goat)].role, 'scapegoat', 'picked or not, still the scapegoat')
// one phone per role, all at once: this phase is eight seconds
await Promise.all(['thief', 'accomplice', 'scapegoat'].map(role => {
  const at = finals.findIndex(r => r.role === role)
  return at >= 0 && hold(players[at], `07-recheck-${role}-held-390`)
}))

// ── morning ──────────────────────────────────────────────────────────────────
await waitPhase('discuss')
await everyone(p => settle(p, '.ct-talk'))
await sleep(1200)
await stageShot(players[1], '08-discuss-390')
await shot(host, '08-discuss-host-390', true)
await hold(aSleepy, '08-discuss-memo-held-390')
// One more minute, once, then the host calls the vote.
const talkEnd = (await stateOf(host)).phase.ends_at
await host.page.locator('.ct-talk__host .pt-btn').first().click()
await host.page.waitForFunction(async (c) => {
  const r = await fetch(`/api/cheese-thief/rooms/${c}`, { credentials: 'include' }).then(x => x.json())
  return r.room.extend.used === 60
}, code, { timeout: 6000 })
assert.equal((await stateOf(players[1])).phase.ends_at, talkEnd + 60, 'a minute was added for everyone')
await host.page.locator('.ct-talk__host .pt-btn--primary').click()

await waitPhase('vote')
await everyone(p => settle(p, '.ct-tiles--vote .ct-tile'))
const roster = (await stateOf(host)).players
const accused = goat || thief                          // everybody votes for this one
const accusedName = roster.find(x => x.username === accused.username).display_name
await players[accused === players[1] ? 2 : 1].page.locator('.ct-tile', { hasText: accusedName }).click()
await stageShot(players[accused === players[1] ? 2 : 1], '09-vote-390')
await everyone(async (p) => {
  const target = p === accused ? p.page.locator('.ct-tile').first() : p.page.locator('.ct-tile', { hasText: accusedName })
  await target.click()
  await p.page.locator('.ct-votepanel .pt-btn--primary').click()
})

// ── result ───────────────────────────────────────────────────────────────────
const final = await waitPhase('result')
await everyone(p => settle(p, '.ct-verdict'))
const winner = goat ? 'scapegoat' : 'sleepy'
assert.equal(final.result.winner, winner)
assert.deepEqual(final.result.flipped, [accused.username])
assert.equal(await aSleepy.page.locator(`.ct-verdict--${winner}`).count(), 1)
assert.equal(await host.page.locator('.ct-flip').count(), 1)
assert.equal(await host.page.locator('.ct-nightlog li').count(), 6)
assert.equal(await host.page.locator('.ct-nightlog li.is-theft').count(), 1)
const spilled = await host.page.evaluate(() => [...document.querySelectorAll('.ct-role, .ct-table li, .ct-verdict h2')].filter(e => e.scrollWidth > e.clientWidth + 1).map(e => e.innerText))
assert.deepEqual(spilled, [], 'the role names fit at phone width')
await sleep(3600)                                      // card turned, cheese carried off
await shot(aSleepy, '10-result-390', true)
await shot(thief, '10-result-thief-390', true)
if (goat) await shot(goat, '10-result-scapegoat-390', true)
await host.page.setViewportSize({ width: 1440, height: 900 })
await sleep(400)
await shot(host, '10-result-1440', true)
await host.page.setViewportSize(PHONE.viewport)

// Same table again, no rejoining.
await host.page.locator('.ct-result .pt-btn--primary').click()
await host.page.locator('.pt-code__value').waitFor({ timeout: 6000 })
await players[3].page.locator('.pt-code__value').waitFor({ timeout: 8000 })
assert.equal(await players[3].page.locator('.pt-roster .pt-seat:not(.pt-seat--empty)').count(), N)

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

// Only the host's phone spoke, and it made every call of the night in order.
const said = await everyone(p => p.page.evaluate(() => window.__ctSpoken))
assert.ok(said.every((list, k) => players[k] === host || list.length === 0), 'guests stay silent')
const calls = N > 4 ? 16 : 14
assert.equal(said[0].length, calls, `the host made ${said[0].length} calls, expected ${calls}: ${said[0].join(' | ')}`)
assert.equal(new Set(said[0]).size, calls, 'every call is a different line')

const expected = ['prep', 'role', 'dusk', 'night1', 'night2', 'night3', 'night4', 'night5', 'night6', ...(N > 4 ? ['pick'] : []), 'dawn', 'recheck', 'discuss', 'vote', 'result']
assert.deepEqual(seen, expected, 'every phase, in order')
assert.deepEqual(problems, [], 'no page or console errors')

await fs.writeFile(path.join(out, 'live-run.json'), JSON.stringify({
  players: N, lang, phases: seen, calls: said[0], night: nightFacts.map(n => ({ hour: n.hour, awake: n.awake.length, peek: n.peek })),
  pair: { hour: pair.hour, tiles: pair.layout.tiles.length, changedPixelShare: Number(diff.changedShare.toFixed(4)), brightness: [Math.round(diff.brightnessA), Math.round(diff.brightnessB)] },
  winner: final.result.winner, accomplices: final.result.accomplices.length, accomplice_how: final.result.accomplice_how,
}, null, 2))
console.log(`OK ${N} players, phases: ${seen.join(' ')}`)
console.log(`night pair (hour ${pair.hour}): ${(diff.changedShare * 100).toFixed(2)}% of pixels differ, brightness ${diff.brightnessA.toFixed(1)} vs ${diff.brightnessB.toFixed(1)}`)
await browser.close()
