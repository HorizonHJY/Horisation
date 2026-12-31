// Online Gomoku with two players and a watcher, three real browser sessions.
//
// Nothing is mocked: it needs a running LOCAL instance (Flask serving the
// built app, or Vite proxying to it) and three test accounts on it.
//
//   TEST_URL            the instance, e.g. http://127.0.0.1:5411
//   GK_ACCOUNTS         JSON file {"username": "password", ...}, three accounts
//                       of any role (the page is open to every member)
//   GK_PART             'game' (default), 'link' or 'timeout'. The last one waits
//                       for the absence deadline, so run it against an instance
//                       started with a short gomoku.GRACE_MS
//   GK_INVITE           a valid invite code; 'link' then also signs up a member
//   GK_WIDTH, GK_LANG, GK_THEME   390 | 1440, zh | en, light | dark
//   SHOT_DIR            where images go (default: the OS temp directory;
//                       screenshots are not kept in the repo)
//   PLAYWRIGHT_MODULE, CHROME_PATH   as in tests/README.md
import assert from 'node:assert/strict'
import fs from 'node:fs/promises'
import os from 'node:os'
import path from 'node:path'
import { launchBrowser, loadPlaywright, sleep } from './smoke-lib.mjs'

const base = (process.env.TEST_URL || '').replace(/\/$/, '')
if (!/^https?:\/\/(localhost|127\.0\.0\.1|\[::1\])(:\d+)?$/.test(base)) throw new Error('TEST_URL must be a local instance')
const accounts = Object.entries(JSON.parse(await fs.readFile(process.env.GK_ACCOUNTS, 'utf8')))
assert.ok(accounts.length >= 3, 'need three accounts')
const width = Number(process.env.GK_WIDTH || 390), phone = width < 768
const lang = process.env.GK_LANG === 'en' ? 'en' : 'zh', theme = process.env.GK_THEME === 'dark' ? 'dark' : 'light'
const out = process.env.SHOT_DIR || path.join(os.tmpdir(), 'gomoku-shots')
await fs.mkdir(out, { recursive: true })
const tag = `${width}-${lang}-${theme}`
const { chromium } = await loadPlaywright()
const browser = await launchBrowser(chromium)
const problems = [], passed = []
const ok = (label) => { passed.push(label); console.log('  ok', label) }

async function open(i, signedIn = true) {
  const [username, password] = accounts[i] || [`new${Date.now()}`, 'Test-1234']
  const context = await browser.newContext({ viewport: { width, height: phone ? 844 : 900 }, deviceScaleFactor: 2, isMobile: phone, hasTouch: phone })
  await context.addInitScript(([l, th]) => {
    if (!location.href.startsWith('http')) return
    localStorage.setItem('archbay.lang', l); localStorage.setItem('theme', th); localStorage.setItem('archbay.nav', 'closed')
    localStorage.setItem('archbay.push_prompt.snoozed_until', String(Date.now() + 864e5))
  }, [lang, theme])
  if (signedIn) {
    const login = await context.request.post(`${base}/api/auth/login`, { data: { username, password } })
    assert.equal(login.status(), 200, `login ${username}`)
    await context.request.put(`${base}/api/auth/accept-terms`)   // the consent gate
    await context.request.patch(`${base}/api/auth/me/settings`, { data: { lang } })
  }
  const p = { username, password, context, page: null, sockets: [] }
  p.newPage = async () => {
    p.page = await context.newPage()
    // Straight through to the server, but the check can cut the line.
    await p.page.routeWebSocket(/\/socket\.io\//, (ws) => { ws.connectToServer(); p.sockets.push(ws) })
    p.page.on('pageerror', e => problems.push(`${username}: ${e.message}`))
    p.page.on('console', m => { if (m.type() === 'error' && !/Failed to load resource|WebSocket|ERR_INTERNET_DISCONNECTED/.test(m.text())) problems.push(`${username}: ${m.text().slice(0, 200)}`) })
  }
  await p.newPage()
  return p
}
const shot = (p, name) => p.page.screenshot({ path: path.join(out, `${tag}-${name}.png`) })
const lobby = p => p.page.goto(`${base}/fun/gomoku-online`)
const act = (p, name) => p.page.locator(`[data-act="${name}"]`).click()
const board = p => p.page.locator('.gk-board__svg')
const stones = p => p.page.locator('.gk-piece:not(.is-lifting)').count()
const tone = (p, place) => p.page.locator(`[data-place="${place}"]`).getAttribute('data-tone')
const color = (p, place) => p.page.locator(`[data-place="${place}"]`).getAttribute('data-color')
async function until(check, label, ms = 8000) {
  const end = Date.now() + ms
  while (Date.now() < end) { if (await check()) return; await sleep(60) }
  throw new Error(`timed out: ${label}`)
}
async function tap(p, index) {
  const box = await board(p).boundingBox(), unit = box.width / 620
  await board(p).click({ position: { x: (30 + (index % 15) * 40) * unit, y: (30 + Math.floor(index / 15) * 40) * unit } })
}
async function play(p, index) {
  await until(async () => await p.page.locator('.gk-board.is-active').count() === 1, `${p.username} may play`)
  await tap(p, index)
  const n = await stones(p)
  await act(p, 'confirm')
  await until(async () => await stones(p) === n + 1, `stone ${index}`)
}
async function start(a, b) {
  for (const p of [a, b]) await act(p, 'ready')
  for (const p of [a, b]) await p.page.locator('[data-status="playing"]').waitFor()
}
async function emptyRoom(a) {
  await lobby(a)
  await a.page.locator('.page-head__actions .btn-primary').click()
  await a.page.locator('.gk-create [data-tab="casual"]').click()
  await a.page.locator('.gk-create [data-tab="ranked"]').click()
  await shot(a, '0-create')
  await a.page.locator('.gk-create button[type=submit]').click()
  await a.page.locator('[data-testid="prepare"]').waitFor()
  return new URL(a.page.url()).searchParams.get('room')
}
async function newRoom(a, b) {
  await lobby(b)
  const id = await emptyRoom(a)
  await b.page.locator(`[data-room="${id}"] .btn-primary`).click()
  await b.page.locator('[data-act="ready"]').waitFor()
  await a.page.locator('[data-act="ready"]').waitFor()
  return id
}
async function myPoints(p) {
  const got = await p.context.request.get(`${base}/api/game/leaderboard`)
  return (await got.json()).me.points
}
const gains = p => p.page.locator('.gk-gain').allInnerTexts()   // black, white
const inRoom = (p, id) => p.page.goto(`${base}/fun/gomoku-online?room=${id}`)

// A run that stopped half way leaves its players seated for two minutes.
async function giveUpOldSeat(p) {
  await lobby(p)
  await p.page.locator('.gk-rooms > *, .gk-empty, [data-testid="mine"]').first().waitFor()
  if (!await p.page.locator('[data-testid="mine"]').count()) return
  await p.page.locator('[data-testid="mine"] .btn-primary').click()
  await p.page.locator('[data-status]').waitFor()
  await sleep(1000)
  if (await p.page.locator('[role="dialog"]').count()) await p.page.keyboard.press('Escape')
  await act(p, 'leave').catch(() => {})
  await sleep(4000)
}

const [a, b, w] = await Promise.all([0, 1, 2].map(i => open(i)))
const [had, bHad] = [await myPoints(a), await myPoints(b)]   // up to 10 games a day count for these two
const loss = Math.min(15, bHad)
try {
  for (const p of [a, b]) await giveUpOldSeat(p)
  if (process.env.GK_PART === 'timeout') {
    // ── dropping for good ──
    const id = await newRoom(a, b)
    await lobby(w)
    await start(a, b)
    await play(a, 112)
    await a.page.close()
    await b.page.locator('[data-testid="away"]').waitFor()
    ok('closing the page freezes the game')
    await b.page.locator('[data-result="win"][data-reason="timeout"]').waitFor({ timeout: 25000 })
    ok('not coming back in time loses')
    assert.equal(await w.page.locator(`[data-room="${id}"] .btn-primary`).count(), 1)
    ok('the room is still in the lobby, open to a new opponent')
    await a.newPage(); await inRoom(a, id)
    await a.page.locator('[data-result="lose"][data-reason="timeout"]').waitFor()
    ok('the one who dropped sees the loss')
  } else if (process.env.GK_PART === 'link') {
    // ── the share button: the room's address, to anyone with an account ──
    await a.context.grantPermissions(['clipboard-read', 'clipboard-write'])
    await a.page.addInitScript(() => { navigator.share = undefined })
    const id = await emptyRoom(a)
    await act(a, 'share')
    await a.page.locator('.app-toast').waitFor()
    await sleep(300); await shot(a, '12-share')
    const link = await a.page.evaluate(() => navigator.clipboard.readText())
    assert.equal(link, `${base}/fun/gomoku-online?room=${id}`)
    ok('Share copies the address of the room')

    // ── signed out: login, over to sign-up and back, then the room ──
    const at = p => { const u = new URL(p.page.url()); return u.pathname + (u.searchParams.get('next') || u.search) }
    const out1 = await open(1, false)
    await out1.page.goto(link)
    await out1.page.locator('a[href^="/register"]').click()
    await out1.page.locator('#reg-username').waitFor()
    assert.equal(at(out1), `/register/fun/gomoku-online?room=${id}`)
    await out1.page.locator('a[href^="/login"]').click()
    await out1.page.locator('input[autocomplete="username"]').fill(out1.username)
    assert.equal(at(out1), `/login/fun/gomoku-online?room=${id}`)
    await out1.page.locator('input[type="password"]').fill(out1.password)
    await out1.page.locator('form button[type="submit"]').click()
    await out1.page.locator('[data-act="join"]').waitFor()
    assert.equal(out1.page.url(), link)
    await sleep(300); await shot(out1, '13-by-link')
    ok('a member who was signed out lands in the room, also by way of the sign-up page')
    await act(out1, 'join')
    await start(a, out1)
    ok('Join takes the free seat and the game starts')

    // ── a full room, during a game and after it ──
    await w.page.goto(link)
    await w.page.locator('[data-status="playing"]').waitFor()
    assert.equal(await w.page.locator('[data-act="join"], [data-act="confirm"]').count(), 0)
    ok('a full room: the link shows the game')
    await act(out1, 'resign'); await out1.page.locator('.modal-footer .btn-danger').click()
    await w.page.locator('[data-status="finished"]').waitFor()
    assert.equal(await w.page.locator('[data-act="join"]').count(), 0)
    await out1.page.locator('[data-result]').waitFor()
    await out1.page.keyboard.press('Escape')
    await act(out1, 'leave')
    await w.page.keyboard.press('Escape')   // the result it was watching
    await w.page.locator('[data-act="join"]').waitFor()
    ok('Join appears once a seat is free')

    if (process.env.GK_INVITE) {
      const fresh = await open(-1, false)
      await fresh.page.goto(link)
      await fresh.page.locator('a[href^="/register"]').click()
      for (const [key, value] of [['invite_code', process.env.GK_INVITE], ['username', fresh.username], ['password', fresh.password], ['confirm', fresh.password]]) await fresh.page.locator(`#reg-${key}`).fill(value)
      await fresh.page.locator('#reg-agree').check()
      await fresh.page.locator('form button[type="submit"]').click()
      await fresh.page.locator('[data-act="join"]').waitFor()
      assert.equal(fresh.page.url(), link)
      ok('a new member lands in the room after signing up')
    }
    await act(w, 'join')
    await a.page.locator('[data-result]').waitFor({ state: 'detached' })
    await a.page.locator('[data-act="ready"]').waitFor()
    ok('someone already signed in joins from the link')

    // ── the room is gone ──
    await act(w, 'leave'); await w.page.locator('.gk-lobby').waitFor()
    await a.page.locator('[data-act="share"]').waitFor()
    await act(a, 'leave'); await a.page.locator('.gk-lobby').waitFor()
    await w.page.goto(link)
    await w.page.locator('.gk-lobby').waitFor(); await w.page.locator('.app-toast').waitFor()
    await shot(w, '14-gone')
    ok('a room that is gone: a message and the lobby')
  } else {
    // ── create, join, get ready ──
    const id = await newRoom(a, b)
    ok('create and join')
    assert.equal(await a.page.locator('.gk-mode').getAttribute('data-mode'), 'ranked')
    assert.equal(await a.page.locator('.gk-player .gk-rank').count(), 2)
    ok('a ranked room, a rank beside each player')
    assert.equal(await stones(a), 0); assert.equal(await a.page.locator('[data-status]').getAttribute('data-status'), 'waiting')
    await inRoom(w, id)
    await w.page.locator('[data-testid="prepare"]').waitFor()
    assert.equal(await w.page.locator('[data-act="ready"], [data-act="confirm"]').count(), 0)
    // A drop before the game costs nothing.
    await b.page.reload(); await b.page.locator('[data-act="ready"]').waitFor()
    ok('refresh while getting ready keeps the seat')
    await act(a, 'ready')
    await until(async () => await tone(b, 'top') === 'ready' && await tone(b, 'bottom') === 'idle', 'one ready')
    await sleep(300); await shot(b, '1-prepare')
    assert.equal(await a.page.locator('[data-status]').getAttribute('data-status'), 'waiting')
    ok('one ready is not enough')
    await act(b, 'ready')
    await Promise.all([a, b, w].map(p => p.page.locator('[data-testid="start"]').waitFor()))
    await sleep(850); await shot(b, '2-start')
    ok('both ready: the start banner, for the watcher too')
    assert.deepEqual([await color(a, 'bottom'), await color(b, 'bottom'), await color(w, 'bottom'), await color(b, 'top')], ['black', 'white', 'black', 'black'])
    assert.deepEqual([await tone(a, 'bottom'), await tone(b, 'top')], ['turn', 'turn'])
    ok('each player at the bottom, black below for the watcher, the turn is lit')
    await a.page.locator('[data-testid="start"]').waitFor({ state: 'detached' })

    // ── the layout holds the whole board ──
    const box = await board(a).boundingBox(), button = await a.page.locator('[data-act="confirm"]').boundingBox()
    assert.ok(box.x >= 0 && box.x + box.width <= width && box.y + box.height <= (phone ? 844 : 900), 'board on screen')
    assert.ok(button.y >= box.y + box.height || button.x >= box.x + box.width, 'confirm does not cover the board')
    assert.ok(button.y + button.height <= (phone ? 844 : 900), 'confirm on screen')
    assert.ok(await a.page.evaluate(() => document.documentElement.scrollWidth) <= width, 'no sideways scroll')
    const allOnScreen = async (h) => {
      for (const el of ['.gk-board__svg', '[data-place="bottom"]', '[data-act="confirm"]', '[data-act="undo"]', '[data-act="resign"]']) {
        const r = await a.page.locator(el).boundingBox()
        assert.ok(r.y >= 0 && r.y + r.height <= h && r.x >= 0 && r.x + r.width <= width, `${el} off screen at ${h}px: ends at ${Math.round(r.y + r.height)}`)
      }
    }
    await allOnScreen(phone ? 844 : 900)
    if (phone) {   // Safari with both its bars showing leaves about this much
      await a.page.setViewportSize({ width, height: 664 }); await sleep(200)
      await allOnScreen(664); await shot(a, '2b-short-screen')
      await a.page.setViewportSize({ width, height: 844 })
    }
    ok(`the whole board and Confirm fit (${Math.round(box.width)}px board, ${(box.width / 15.5).toFixed(1)}px a square)`)

    // ── pick, then confirm ──
    await tap(a, 112); await sleep(250)
    assert.equal(await stones(a), 0); assert.equal(await stones(b), 0)
    await tap(a, 113)
    assert.equal(await a.page.locator('[data-selected]').getAttribute('data-selected'), '113')
    await tap(a, 112)
    await sleep(1100)
    await act(a, 'confirm')
    await until(async () => await stones(b) === 1 && await stones(w) === 1, 'the stone reaches everyone')
    ok('a tap only picks; Confirm plays')
    await tap(a, 0); await tap(w, 0); await sleep(150)
    assert.equal(await a.page.locator('[data-selected]').count() + await w.page.locator('[data-selected]').count(), 0)
    ok('not my turn, and watching: the board does not react')
    const first = await a.page.locator('[data-move="1"] .gk-log__ms').innerText()
    assert.ok(parseFloat(first) >= 1, `time of the first move: ${first}`)
    ok(`the move list has its thinking time (${first})`)

    // ── undo: agreed, both stones, once ──
    await play(b, 97); await play(a, 113); await play(b, 98)
    await sleep(500)
    await act(a, 'undo')
    await b.page.locator('.gk-ask').waitFor(); await shot(b, '3-undo'); await allOnScreen(phone ? 844 : 900)
    if (phone) {
      await b.page.setViewportSize({ width, height: 664 }); await sleep(200)
      for (const el of await b.page.locator('.gk-ask .gk-btn').all()) { const r = await el.boundingBox(); assert.ok(r.y + r.height <= 664 && r.x + r.width <= width, 'undo answer off a short screen') }
      await shot(b, '3b-undo-short'); await b.page.setViewportSize({ width, height: 844 })
    }
    await b.page.locator('.gk-ask .gk-btn--main').click()
    await until(async () => await stones(a) === 2 && await stones(b) === 2, 'two stones back')
    assert.equal(await tone(a, 'bottom'), 'turn')
    ok('undo with consent takes my stone and the reply')
    await play(a, 113)
    assert.ok(await a.page.locator('[data-act="undo"]').isDisabled())
    ok('one undo per game')
    await act(b, 'undo').catch(() => {})
    await a.page.locator('.gk-ask').waitFor()
    await a.page.locator('.gk-ask .gk-btn:not(.gk-btn--main)').click()
    await until(async () => await a.page.locator('.gk-ask').count() === 0, 'refused')
    assert.equal(await stones(b), 3)
    ok('a refused undo changes nothing')

    // ── refresh and a cut connection ──
    const clockText = p => p.page.locator('[data-place="bottom"] .gk-player__total').innerText()
    const before = await clockText(a)
    await a.page.reload()
    await a.page.locator('.gk-board').waitFor()
    await until(async () => await stones(a) === 3, 'the game is back after a refresh')
    assert.equal(await clockText(a), before)
    ok(`refresh returns to the game, clock kept (${before})`)
    await a.page.goto('about:blank')
    await b.page.locator('[data-testid="away"]').waitFor()
    await sleep(1200); await shot(b, '4-away')
    assert.equal(await b.page.locator('.gk-board.is-active').count(), 0)
    await lobby(a)
    await a.page.locator('[data-testid="mine"] .btn-primary').click()
    await b.page.locator('[data-testid="away"]').waitFor({ state: 'detached' })
    ok('away: frozen for the opponent; back from the lobby')
    await b.context.setOffline(true)
    for (const ws of b.sockets) await ws.close().catch(() => {})
    await b.page.locator('.gk-notice').waitFor()
    await a.page.locator('[data-testid="away"]').waitFor({ timeout: 60000 })
    ok('a cut line: both sides are told')
    await b.context.setOffline(false)
    await until(async () => await b.page.locator('.gk-board.is-active').count() === 1, 'b can play after the network returns', 40000)
    ok('a network drop heals by itself')

    // ── leaving a game: called off, then for real ──
    await play(b, 98); await play(a, 128); await play(b, 83); await play(a, 114); await play(b, 111); await play(a, 142); await play(b, 100)
    await sleep(500); await tap(a, 126); await sleep(250)
    await shot(a, '5-game')
    await act(b, 'leave')
    await b.page.locator('.gk-dialog--leave').waitFor(); await sleep(700); await shot(b, '6-leave')
    await b.page.locator('.gk-dialog--leave .gk-btn--main').click()
    await b.page.locator('.gk-dialog--leave').waitFor({ state: 'detached' })
    await sleep(3300)
    assert.equal(await a.page.locator('[data-status]').getAttribute('data-status'), 'playing')
    ok('leaving can be called off within three seconds')

    // ── five in a row and the result ──
    await play(a, 115); await play(b, 126); await play(a, 116)
    await until(async () => await a.page.locator('[data-win]').count() === 5, 'five marked')
    await sleep(500); await shot(w, '7-five')
    await Promise.all([a.page.locator('[data-result="win"]').waitFor(), b.page.locator('[data-result="lose"]').waitFor(), w.page.locator('[data-result="watch"]').waitFor()])
    await sleep(900); await shot(a, '8-win'); await shot(b, '9-lose')
    ok('the winning five are marked, each side gets its result')
    for (const p of [a, b, w]) assert.deepEqual(await gains(p), ['+25', loss ? `−${loss}` : '+0'])
    assert.deepEqual([await myPoints(a), await myPoints(b)], [had + 25, bHad - loss])
    ok('the winner gains 25, the loser gives up to 15')

    // ── rematch, swapped, resign ──
    await a.page.locator('.gk-paper__actions .gk-btn--main').click()
    await sleep(300)
    assert.equal(await a.page.locator('[data-status]').getAttribute('data-status'), 'finished')
    await b.page.locator('.gk-paper__actions .gk-btn--main').click()
    await until(async () => await color(b, 'bottom') === 'black' && await tone(b, 'bottom') === 'turn', 'colours swapped')
    assert.equal(await stones(a), 0)
    ok('rematch needs both and swaps the colours')
    await act(b, 'resign'); await b.page.locator('.modal-footer .btn-danger').click()
    await a.page.locator('[data-reason="resign"][data-result="win"]').waitFor()
    ok('resign, after a second question')
    assert.equal((await gains(a))[1], '+0')
    assert.equal(await myPoints(a), had + 25)
    ok('resigning an empty board pays the other nothing')

    // ── the host walks out of a game: the room stays with the other one ──
    await b.page.locator('[data-reason="resign"]').waitFor()
    await a.page.locator('.gk-paper__actions .gk-btn--main').click(); await b.page.locator('.gk-paper__actions .gk-btn--main').click()
    await a.page.locator('[data-status="playing"]').waitFor()
    await lobby(w)
    const pressed = Date.now()
    await act(a, 'leave')
    await b.page.locator('[data-reason="leave"][data-result="win"]').waitFor()
    const took = Date.now() - pressed
    assert.ok(took >= 2900 && took < 6000, `the countdown took ${took} ms`)
    await a.page.locator('.gk-lobby').waitFor()
    assert.equal(await w.page.locator(`[data-room="${id}"] .btn-primary`).count(), 1)
    ok(`leaving loses after ${(took / 1000).toFixed(1)} s, the room stays in the lobby`)
    await shot(w, '10-lobby')
    await w.page.locator('.radio-inputs [data-tab="ranks"]').click()
    await w.page.locator('.gk-board-list li').first().waitFor()
    assert.ok(await w.page.evaluate(() => document.documentElement.scrollWidth) <= width, 'no sideways scroll')
    const listed = await w.page.locator('.gk-board-list__score strong').allInnerTexts()
    assert.deepEqual(listed.map(Number), listed.map(Number).sort((x, y) => y - x))
    await sleep(200); await shot(w, '11-ranks')
    await w.page.reload(); await w.page.locator('[data-testid="my-rank"]').waitFor()
    await w.page.locator('.radio-inputs [data-tab="rooms"]').click()
    ok('the leaderboard, highest first, survives a refresh')

    // ── the new host removes a newcomer; the last one out closes the room ──
    await b.page.locator('.gk-paper__actions .gk-btn--main').click()
    await w.page.locator(`[data-room="${id}"] .btn-primary`).click()
    await b.page.locator('[data-place="top"] .gk-btn--small').click()
    await w.page.locator('.gk-lobby').waitFor()
    ok('the one who stayed is host now and can remove a player')
    await act(b, 'leave')
    await until(async () => await w.page.locator(`[data-room="${id}"]`).count() === 0, 'empty room gone')
    assert.equal(await b.page.locator('.app-toast').count(), 0)
    ok('an empty room is cleared away')
  }
  assert.deepEqual(problems, [])
  console.log(`PASS ${tag} ${process.env.GK_PART || 'game'}: ${passed.length} checks, no page errors`)
} catch (e) {
  for (const p of [a, b, w]) if (!p.page.isClosed()) await shot(p, `fail-${p.username}`).catch(() => {})
  console.error(`FAIL ${tag}:`, e.message.split('\n').slice(0, 6).join('\n'), problems)
  process.exitCode = 1
} finally { await browser.close() }
