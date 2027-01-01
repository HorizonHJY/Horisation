// Who's the Cat King, a whole match with real accounts in real browsers.
//
// Nothing is mocked: it needs a running LOCAL instance and N test accounts on
// it (tests/live-server.py makes both). Every account gets its own browser
// context on a 390 px phone and plays through the page: tap a card, tap the
// button, tap a row when the table asks for one.
//
//   TEST_URL            the instance, e.g. http://127.0.0.1:5411
//   CK_ACCOUNTS         JSON file {"username": "password", ...}
//   CK_PLAYERS          2 to 10 (default 6)
//   CK_LANG             zh | en (default zh)
//   SHOT_DIR            where images and the recording go (default: OS temp)
//   PLAYWRIGHT_MODULE, CHROME_PATH   as in tests/README.md
//
// What it asserts
//   • everyone arrives by the room link; the host's settings reach them
//   • while choosing, the four rows, the whole hand and the button are on one
//     screen of an iPhone with Safari's bars showing, every card is at least
//     44 px wide and tall, and nothing scrolls sideways
//   • a phone that goes offline for two turns does not stop the table for
//     long; back online it says "I'm back" and plays on
//   • a page that is closed and opened again by the link has its hand back
//   • whoever is asked to take a row can do it, and only they
//   • the score on screen is the score the API reports, and "once more" puts
//     everyone back in the waiting room
import assert from 'node:assert/strict'
import fs from 'node:fs/promises'
import os from 'node:os'
import path from 'node:path'
import { launchBrowser, loadPlaywright, sleep } from './smoke-lib.mjs'

const base = (process.env.TEST_URL || '').replace(/\/$/, '')
if (!/^https?:\/\/(localhost|127\.0\.0\.1|\[::1\])(:\d+)?$/.test(base)) throw new Error('TEST_URL must be a local instance')
const N = Number(process.env.CK_PLAYERS || 6)
const accounts = Object.entries(JSON.parse(await fs.readFile(process.env.CK_ACCOUNTS, 'utf8')))
assert.ok(N >= 2 && N <= 10 && accounts.length >= N, `need ${N} accounts`)
const lang = process.env.CK_LANG === 'en' ? 'en' : 'zh'
const out = process.env.SHOT_DIR || path.join(os.tmpdir(), 'cat-king-shots')
await fs.mkdir(out, { recursive: true })

const PHONE = { width: 390, height: 844 }, SAFARI = { width: 390, height: 664 }, DESK = { width: 1440, height: 900 }
const { chromium } = await loadPlaywright()
const browser = await launchBrowser(chromium)
const problems = []
const facts = { players: N, lang }

async function open(i) {
  const [username, password] = accounts[i]
  const theme = i % 2 ? 'dark' : 'light'
  const context = await browser.newContext({
    viewport: PHONE, deviceScaleFactor: 2, isMobile: true, hasTouch: true, serviceWorkers: 'block',
    ...(i === 0 ? { recordVideo: { dir: path.join(out, 'video'), size: PHONE } } : {}),
  })
  await context.addInitScript(([l, th]) => {
    if (!location.href.startsWith('http')) return
    localStorage.setItem('archbay.lang', l); localStorage.setItem('archbay.theme', th)
    localStorage.setItem('archbay.push_prompt.snoozed_until', String(Date.now() + 864e5))
  }, [lang, theme])
  const login = await context.request.post(`${base}/api/auth/login`, { data: { username, password } })
  assert.equal(login.status(), 200, `login ${username}`)
  await context.request.put(`${base}/api/auth/accept-terms`)
  await context.request.patch(`${base}/api/auth/me/settings`, { data: { lang, theme } })
  const p = { i, username, theme, context, offline: false }
  p.page = await newPage(p)
  p.state = async () => (await (await context.request.get(`${base}/api/cat-king/rooms/${code}`)).json()).room
  return p
}
async function newPage(p) {
  const page = await p.context.newPage()
  page.on('pageerror', e => problems.push(`${p.username}: ${e.message}`))
  page.on('console', m => { if (m.type() === 'error' && !/Failed to load resource|WebSocket|ERR_INTERNET/.test(m.text())) problems.push(`${p.username}: ${m.text().slice(0, 200)}`) })
  return page
}
const shots = new Set()
async function shot(p, name, { wide = true, full = false } = {}) {
  const key = `${name}-${p.theme}`
  if (shots.has(key)) return
  shots.add(key)
  await p.page.screenshot({ path: path.join(out, `${key}-390.png`), fullPage: full })
  if (!wide) return
  await p.page.setViewportSize(DESK); await sleep(250)
  await p.page.screenshot({ path: path.join(out, `${key}-1440.png`), fullPage: full })
  await p.page.setViewportSize(PHONE); await sleep(150)
}
const fits = async (p, where) => assert.ok(await p.page.evaluate(() => document.documentElement.scrollWidth <= innerWidth + 1), `${where}: the page scrolls sideways`)

// ── the waiting room ─────────────────────────────────────────────────────────
let code
const host = await open(0)
await host.page.goto(`${base}/fun/cat-king`, { waitUntil: 'networkidle' })
await fits(host, 'entry')
await shot(host, '01-entry', { full: true })
await host.page.locator('.pt-entry .pt-btn--primary').click()
code = (await host.page.locator('.pt-code__value').innerText()).trim()
assert.match(code, /^[A-Z2-9]{6}$/)
const link = `${base}/fun/cat-king?room=${code}`
const players = [host, ...await Promise.all(accounts.slice(1, N).map((_, k) => open(k + 1)))]
for (const p of players.slice(1)) {                        // one by one: the order is the seating
  await p.page.goto(link, { waitUntil: 'networkidle' })
  await p.page.locator('.pt-code__value').waitFor()
}
await host.page.locator(`.pt-roster .pt-seat:not(.pt-seat--empty) >> nth=${N - 1}`).waitFor({ timeout: 8000 })
const step = (row, way) => host.page.locator('.pt-step').nth(row).locator('button')[way]().click()
await step(0, 'first')                                      // 30 -> 15 seconds a turn
await sleep(400)
await step(1, 'first')                                      // 66 -> 33 cat heads
await sleep(400)
assert.deepEqual((await host.state()).settings, { turn: 15, goal: 33 })
assert.equal(await players[1].page.locator('.pt-step').count(), 0, 'guests have no controls')
await players[1].page.locator('.pt-field__value', { hasText: '33' }).waitFor({ timeout: 8000 })
await Promise.all([fits(host, 'lobby'), shot(host, '02-lobby', { full: true }), shot(players[1], '02-lobby', { full: true })])
await host.page.locator('.pt-hostbox .pt-btn--primary').click()
await host.page.locator('.ck-hand').waitFor()

// ── the match ────────────────────────────────────────────────────────────────
const quitter = players[N > 2 ? 2 : 1]                     // goes offline for turns 2 and 3 of the first round
const reloader = players[N > 3 ? 3 : 1]                    // closes the page in turn 6
const online = () => players.filter(p => !p.offline)

async function measure(p) {
  await p.page.setViewportSize(SAFARI); await sleep(200)
  await p.page.locator('.pt-stage').evaluate(e => e.scrollIntoView({ block: 'start' }))
  await sleep(350)
  const m = await p.page.evaluate(() => {
    const box = s => [...document.querySelectorAll(s)].map(e => e.getBoundingClientRect())
    const hand = box('.ck-hand .ck-card')
    return {
      table: box('.ck-table')[0].top, bar: box('.topbar')[0]?.bottom ?? 0, button: box('.pt-stage__panel .pt-btn--big')[0].bottom,
      cards: hand.length, w: Math.min(...hand.map(r => r.width)), h: Math.min(...hand.map(r => r.height)), view: innerHeight,
      dock: document.querySelector('.glass-dock')?.classList.contains('is-away') ?? true,
    }
  })
  await p.page.screenshot({ path: path.join(out, `03-choose-${p.theme}-390x664.png`) })
  await p.page.setViewportSize(PHONE)
  facts.fit = m
  assert.equal(m.cards, 10)
  assert.ok(m.w >= 44 && m.h >= 44, `hand cards are ${m.w} × ${m.h}`)
  assert.ok(m.table >= m.bar - 1 && m.button <= m.view, `table from ${m.table} (bar ends ${m.bar}), button ends ${m.button} of ${m.view}`)
  assert.ok(m.dock, 'the bottom bar steps aside')
  await fits(p, 'choose')
}

async function choose(p, n) {
  const cards = p.page.locator('.ck-hand .ck-card'), button = p.page.locator('.pt-stage__panel .pt-btn--big')
  await cards.nth(n % await cards.count()).click()
  await button.click()
  await p.page.locator('.ck-hand .ck-card.is-picked').waitFor({ timeout: 4000 }).catch(async () => {
    assert.notEqual((await p.state()).phase.name, 'choose', `${p.username}: the card did not go down`)      // the last pick turns the cards at once
  })
}

let st, last = '', taking = null, took = 0
const until = Date.now() + 11 * 60_000
for (;;) {
  assert.ok(Date.now() < until, 'the match takes too long')
  st = await host.state()
  const { round, turn } = st.match, name = st.phase.name, key = `${round}:${turn}:${name}:${st.match.taker}`
  if (name === 'over') break
  if (key === last) { await sleep(120); continue }
  last = key
  if (name === 'choose') {
    const here = online()
    await Promise.all(here.map(p => p.page.locator('.ck-hand').waitFor({ timeout: 6000 })))
    await Promise.all(here.map(p => p.page.waitForFunction(n => document.querySelectorAll('.ck-hand .ck-card').length === n, 11 - turn, { timeout: 6000 })))
    if (round === 1 && turn === 1) await Promise.all([measure(host), measure(players[1])])
    if (round === 1 && turn === 2) { quitter.offline = true; await quitter.context.setOffline(true) }
    if (round === 1 && turn === 4) {                         // missed turns 2 and 3: now nobody waits
      assert.equal(st.match.seats[quitter.username].away, true)
      if (N > 2) await host.page.locator('.ck-strip .is-away').waitFor({ timeout: 4000 })
      await shot(host, '04-someone-away', { wide: false })
      await quitter.context.setOffline(false)
      const back = quitter.page.locator('.pt-stage__panel .pt-btn:not(.pt-btn--big)')
      await back.waitFor({ timeout: 8000 })
      await quitter.page.screenshot({ path: path.join(out, '04-im-back-390.png') })
      await back.click()
      await back.waitFor({ state: 'detached', timeout: 5000 })
      quitter.offline = false
      facts.cameBack = true
    }
    if (round === 1 && turn === 6) {
      await reloader.page.close()
      reloader.page = await newPage(reloader)
      await reloader.page.goto(link, { waitUntil: 'networkidle' })
      await reloader.page.locator('.ck-hand .ck-card').nth(4).waitFor({ timeout: 8000 })
      facts.reopened = true
    }
    const who = online()
    const first = who.slice(0, 2)
    await Promise.all(who.slice(2).map(p => choose(p, round * 7 + turn * 3 + p.i * 5)))
    if (turn === 3 || N === 2) {
      await first[0].page.locator('.ck-hand .ck-card').nth(2).click()                  // lifted, not sent
      await Promise.all(first.map(p => shot(p, '05-choose')))
      await first[0].page.locator('.ck-hand .ck-card').nth(2).click()                  // and put back
    }
    await Promise.all(first.map(p => choose(p, round * 7 + turn * 3 + p.i * 5)))
  } else if (name === 'reveal') {
    if (turn > 2) await Promise.all(online().slice(0, 2).map(async p => {
      await p.page.locator('.ck-plays .is-turned').first().waitFor({ timeout: 6000 }).catch(() => {})
      await shot(p, '06-reveal', { wide: false })
    }))
    if (!taking && st.match.steps.some(s => s.took.length === 5)) {
      taking = Promise.all(online().slice(0, 2).map(async p => {
        await p.page.locator('.ck-row.is-taking').waitFor({ timeout: 20_000 }); await sleep(200)
        await shot(p, '07-taking-a-row', { wide: false })
      })).catch(() => { taking = null })
    }
  } else if (name === 'take') {
    const p = players.find(x => x.username === st.match.taker)
    if (p.offline) continue
    await p.page.locator('button.ck-row').first().waitFor({ timeout: 5000 })
    const other = online().find(x => x !== p)
    if (other) assert.equal(await other.page.locator('button.ck-row').count(), 0, 'only the taker can take')
    await p.page.locator('button.ck-row').nth((turn + p.i) % 4).click()
    await p.page.locator('.ck-row.is-lifted').waitFor()
    await shot(p, '08-choose-a-row', { wide: false })
    await p.page.locator('.pt-stage__panel .pt-btn--big').click()
    took++
  } else if (name === 'round') {
    await Promise.all(players.slice(0, 2).map(async p => { await p.page.locator('.ck-scores').waitFor({ timeout: 5000 }); await shot(p, '09-round') }))
    await host.page.locator('.pt-stage__panel .pt-btn--big').click().catch(() => {})
  }
}
await taking

// ── the end ──────────────────────────────────────────────────────────────────
await Promise.all(players.map(p => p.page.locator('.ck-verdict').waitFor({ timeout: 8000 })))
await sleep(1200)
const totals = await host.page.locator('.ck-scores .ck-sum').allInnerTexts()
assert.deepEqual(totals.map(Number), Object.values(st.match.seats).map(s => s.total).sort((a, b) => a - b), 'the score on screen')
assert.equal(await host.page.locator('.ck-throne__cat').count(), st.match.winners.length)
await Promise.all(players.slice(0, 2).map(p => shot(p, '10-cat-king', { full: true })))
await host.page.setViewportSize(DESK); await sleep(250)
const [scene, stage] = await host.page.evaluate(() => ['.ck-throne', '.pt-stage'].map(s => document.querySelector(s).getBoundingClientRect().height))
assert.ok(stage - scene < 8, `on a desktop the throne (${scene}) is as tall as the stage (${stage})`)
await host.page.setViewportSize(PHONE)
await fits(host, 'over')
await host.page.locator('.pt-stage__panel .pt-btn--big').click()
await Promise.all(players.map(p => p.page.locator('.pt-code__value').waitFor({ timeout: 10_000 })))
assert.equal(await players[1].page.locator('.pt-roster .pt-seat:not(.pt-seat--empty)').count(), N)
assert.deepEqual(problems, [], 'no page or console errors')

Object.assign(facts, { rounds: st.match.round, totals, rowsTaken: took, shots: shots.size })
await fs.writeFile(path.join(out, 'live-run.json'), JSON.stringify(facts, null, 2))
await host.context.close()                                  // writes the recording
await browser.close()
console.log(`OK ${JSON.stringify(facts)}`)
