// Invite friends into a game room through the chat, and add friends in the room.
//
// Nothing is mocked: it needs a running LOCAL instance (Flask serving the built
// app) and four test accounts on it, in this order: the host, two friends of
// the host, and someone the host is not friends with.
//
//   TEST_URL            the instance, e.g. http://127.0.0.1:5411
//   RI_ACCOUNTS         JSON file {"username": "password", ...}
//   RI_WIDTH, RI_LANG, RI_THEME   390 | 1440, zh | en, light | dark
//   SHOT_DIR            where images go (default: the OS temp directory)
//   PLAYWRIGHT_MODULE, CHROME_PATH   as in tests/README.md
import assert from 'node:assert/strict'
import fs from 'node:fs/promises'
import os from 'node:os'
import path from 'node:path'
import { launchBrowser, loadPlaywright, sleep } from './smoke-lib.mjs'

const base = (process.env.TEST_URL || '').replace(/\/$/, '')
if (!/^https?:\/\/(localhost|127\.0\.0\.1|\[::1\])(:\d+)?$/.test(base)) throw new Error('TEST_URL must be a local instance')
const accounts = Object.entries(JSON.parse(await fs.readFile(process.env.RI_ACCOUNTS, 'utf8')))
assert.ok(accounts.length >= 4, 'need four accounts')
const width = Number(process.env.RI_WIDTH || 390), phone = width < 768
const lang = process.env.RI_LANG === 'en' ? 'en' : 'zh', theme = process.env.RI_THEME === 'dark' ? 'dark' : 'light'
const out = process.env.SHOT_DIR || path.join(os.tmpdir(), 'room-invite-shots')
await fs.mkdir(out, { recursive: true })
const { chromium } = await loadPlaywright()
const browser = await launchBrowser(chromium)
const problems = []
const ok = label => console.log('  ok', label)

async function open([username, password]) {
  const context = await browser.newContext({ viewport: { width, height: phone ? 844 : 900 }, deviceScaleFactor: 2, isMobile: phone, hasTouch: phone, serviceWorkers: 'block' })
  await context.addInitScript(([l, th]) => {
    if (!location.href.startsWith('http')) return
    localStorage.setItem('archbay.lang', l); localStorage.setItem('archbay.theme', th)
    localStorage.setItem('archbay.push_prompt.snoozed_until', String(Date.now() + 864e5))
  }, [lang, theme])
  const login = await context.request.post(`${base}/api/auth/login`, { data: { username, password } })
  assert.equal(login.status(), 200, `login ${username}`)
  await context.request.put(`${base}/api/auth/accept-terms`)
  await context.request.patch(`${base}/api/auth/me/settings`, { data: { lang, theme } })
  const page = await context.newPage()
  page.on('pageerror', e => problems.push(`${username}: ${e.message}`))
  page.on('console', m => { if (m.type() === 'error' && !/Failed to load resource|WebSocket/.test(m.text())) problems.push(`${username}: ${m.text().slice(0, 200)}`) })
  const call = async (method, url, data) => {
    const r = await context.request.fetch(base + url, { method, data })
    return { status: r.status(), ...(await r.json().catch(() => ({}))) }
  }
  return { username, page, call }
}
const shot = async (p, name) => { await sleep(350); await p.page.screenshot({ path: path.join(out, `${width}-${lang}-${theme}-${name}.png`) }) }
const wide = async (p, where) => assert.ok(await p.page.evaluate(() => document.documentElement.scrollWidth <= innerWidth + 1), `${where}: the page scrolls sideways`)
const chat = async (p, who) => { await p.page.goto(`${base}/friends?with=${who.username}`); await p.page.locator('.invite-card').last().waitFor() }
const lastCard = p => p.page.locator('.invite-card').last()
const acts = { zh: { join: '加入', back: '回到房间', watch: '观战', full: '人满了', started: '已开局', gone: '已失效' },
               en: { join: 'Join', back: 'Back to the room', watch: 'Watch', full: 'Full', started: 'Already started', gone: 'Expired' } }[lang]
const reads = async (p, act) => { await lastCard(p).getByText(acts[act], { exact: true }).waitFor(); assert.equal(await lastCard(p).evaluate(e => e.tagName), ['join', 'back', 'watch'].includes(act) ? 'A' : 'DIV', `${act}: a link only when it leads somewhere`) }
const pick = (p, n) => p.page.locator('.invite-dialog .bill-friends__row').nth(n).click()
const send = async (p) => { await p.page.locator('.invite-dialog .btn-primary').click(); await p.page.locator('.invite-dialog').waitFor({ state: 'detached' }); await p.page.locator('.app-toast').waitFor() }

const [host, one, two, guest] = await Promise.all(accounts.slice(0, 4).map(open))

// Start clean, so the check can run twice on the same accounts.
for (const r of (await guest.call('GET', '/api/friends/requests/pending')).requests) await guest.call('PUT', `/api/friends/requests/${r.id}`, { action: 'reject' })
for (const r of (await host.call('GET', '/api/friends/contact/requests')).requests || []) await host.call('PUT', `/api/friends/contact/requests/${r.id}`, { action: 'decline' })
await host.call('PATCH', '/api/auth/me/settings', { contact_visibility: 'private', allowed: [], phone: '', wechat: '' })

// ── Cheese Thief: ask, join from the chat, add someone at the table ─────────
let { room } = await host.call('POST', '/api/cheese-thief/rooms', {})
await guest.call('POST', `/api/cheese-thief/rooms/${room.code}/join`, {})
await host.page.goto(`${base}/fun/cheese-thief?room=${room.code}`)
await host.page.locator('.ct-add').waitFor()
assert.equal(await host.page.locator('.ct-add').count(), 1, 'only the one who is not a friend')
// The host has both buttons in one seat: inside the card, not on each other
// (side by side, or one under the other where the word is long).
assert.ok(await host.page.locator('.ct-seat', { has: host.page.locator('.ct-add') }).evaluate(seat => {
  const [s, add, kick] = [seat, seat.querySelector('.ct-add'), seat.querySelector('.ct-seat__kick')].map(e => e.getBoundingClientRect())
  return (add.right <= kick.left || add.bottom <= kick.top + 1) && Math.max(add.right, kick.right) <= s.right && Math.max(add.bottom, kick.bottom) <= s.bottom
}), 'add and send out fit in the seat')
await shot(host, '01-cheese-room'); await wide(host, 'cheese room')
await host.page.locator('.ct-add').click()
await host.page.locator('.ct-add:disabled').waitFor()
await shot(host, '02-cheese-friend-asked')
await host.page.locator('[data-act="invite"]').click()
await host.page.locator('.invite-dialog .bill-friends__row').first().waitFor()
const list = await host.call('GET', '/api/friends/list')
const row = u => list.friends.findIndex(f => f.username === u.username)
await pick(host, row(one)); await pick(host, row(two))
await shot(host, '03-invite-dialog')
await send(host)
await shot(host, '04-invite-sent')
ok('a room invites two friends, and asks the stranger to be one')

await chat(one, host); await reads(one, 'join')
await shot(one, '05-friend-chat-card'); await wide(one, 'chat')
await chat(host, one); await reads(host, 'back')
await shot(host, '06-host-chat-card')
await lastCard(one).click()
await one.page.locator('.ct-seat', { hasText: list.friends[row(one)].display_name }).waitFor()
assert.ok((await host.call('GET', `/api/cheese-thief/rooms/${room.code}`)).room.players.some(p => p.username === one.username))
await shot(one, '07-friend-in-room')
ok('tapping the card seats the friend')

await host.call('POST', `/api/cheese-thief/rooms/${room.code}/leave`, {})
for (const p of [one, guest]) await p.call('POST', `/api/cheese-thief/rooms/${room.code}/leave`, {})
await chat(two, host); await reads(two, 'gone')
await shot(two, '08-card-gone')
ok('a room that is gone says so')

// ── The Requests page is for friends; contact requests live in the chat and Settings ──
await two.call('POST', `/api/friends/${host.username}/contact/request`)
await guest.page.goto(`${base}/friends`)
await guest.page.locator('.fr-rail, .fr-list').first().waitFor()
await shot(guest, '09-stranger-chats')
await guest.page.locator('.fr-bell').click()
await guest.page.locator('.fr-row__acts .btn-primary').waitFor()
await shot(guest, '09-stranger-requests')
await host.page.goto(`${base}/friends`)
await host.page.locator('.fr-list').first().waitFor()
await shot(host, '10-host-chats-contact-asked')
await host.page.locator('.fr-bell').click()
await host.page.locator('.fr-list .fr-empty').waitFor()                          // a contact request is not in Requests
await host.page.evaluate(() => document.dispatchEvent(new Event('visibilitychange')))
await shot(host, '10-host-requests')
await host.page.goto(`${base}/friends?with=${two.username}`)
await host.page.locator('.fr-banner .btn-primary').waitFor()
await shot(host, '11-contact-asked-in-chat')
await host.page.goto(`${base}/profile#contact`)
await host.page.locator('#contact-requests').waitFor(); await sleep(700)
await host.page.locator('#contact-requests').evaluate(e => e.scrollIntoView({ block: 'center' }))
await shot(host, '12-settings-contact-asked'); await wide(host, 'settings')
await host.page.locator('#contact-requests .btn-primary').click()       // nothing on file: it asks for that first
assert.equal(await host.page.evaluate(() => document.activeElement.id), 'contact-phone')
await host.call('PATCH', '/api/auth/me/settings', { phone: '(312) 555-0199', wechat: 'linwan_demo' })
await host.page.reload()
await host.page.locator('#contact-requests .btn-primary').click()
await host.page.locator('#contact-requests').waitFor({ state: 'detached' })
assert.ok((await host.call('GET', '/api/auth/me/settings')).allowed.includes(two.username))
await host.page.locator('#allowed-title').evaluate(e => e.scrollIntoView({ block: 'center' }))
await shot(host, '13-settings-contact-shared')
ok('a contact request is answered in Settings and the person is on the list there')

// ── Undercover: the button, an invite, a round that has started ─────────────
;({ room } = await host.call('POST', '/api/undercover/rooms', {}))
for (const p of [guest, one]) await p.call('POST', `/api/undercover/rooms/${room.code}/join`, {})
await host.page.goto(`${base}/fun/undercover?room=${room.code}`)
await host.page.locator('.uc-player').nth(2).waitFor()
await shot(host, '14-undercover-room'); await wide(host, 'undercover')
await host.page.locator('[data-act="invite"]').click()
await pick(host, 0); await send(host)
await host.page.locator('.uc-btn--primary').click()
await host.page.locator('.uc-chip').first().waitFor()
await shot(host, '15-undercover-started')
await chat(two, host); await reads(two, 'started')
await shot(two, '16-card-started')
ok('a round in play is not offered')

// ── Gomoku: one seat, then a place to watch ─────────────────────────────────
await host.page.goto(`${base}/fun/gomoku-online`)
await host.page.locator('.gk-rooms > *, .gk-empty, [data-testid="mine"]').first().waitFor()
if (await host.page.locator('[data-testid="mine"]').count()) {      // a run that stopped half way
  await host.page.locator('[data-testid="mine"] .btn-primary').click()
  await host.page.locator('[data-act="leave"]:not(:disabled)').click()
  await host.page.goto(`${base}/fun/gomoku-online`)
}
await host.page.locator('.btn-primary:not(:disabled)').first().click()
await host.page.locator('.gk-create button[type=submit]:not(:disabled)').click()
await host.page.locator('[data-act="invite"]').waitFor()
await shot(host, '17-gomoku-room'); await wide(host, 'gomoku')
for (const p of [one, two]) {
  await host.page.locator('[data-act="invite"]').click()
  await pick(host, row(p)); await send(host); await sleep(300)
}
await chat(one, host); await reads(one, 'join')
await lastCard(one).click(); await one.page.locator('[data-act="join"]').click()
await chat(two, host); await reads(two, 'watch')
await shot(two, '18-card-watch')
await lastCard(two).click(); await two.page.locator('.gk-room').waitFor()
await two.page.locator('.gk-player .fa-user-plus').waitFor()
await shot(two, '19-gomoku-watcher-adds'); await wide(two, 'gomoku watcher')
ok('a late friend can watch, and add the other player')

for (const p of [two, one, host]) { await p.page.locator('[data-act="leave"]:not(:disabled)').click(); await sleep(300) }
for (const p of [host, one, guest]) await p.call('POST', `/api/undercover/rooms/${room.code}/leave`, {})
assert.deepEqual(problems, [])
await browser.close()
console.log('room-invite-live: all passed')
