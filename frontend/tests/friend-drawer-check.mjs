// The friend drawer on the farm, in a real Chromium: every way in and out, who is
// listed, and where the address and the back button lead.
//   CHROME_PATH, PLAYWRIGHT_MODULE, TEST_URL: see smoke-lib.mjs. SHOT_DIR keeps the screenshots, RECORD=1 a video too.
import assert from 'node:assert/strict'
import fs from 'node:fs/promises'
import path from 'node:path'
import zh from '../src/i18n/zh.js'
import en from '../src/i18n/en.js'
import { collectErrors, ensureServer, launchBrowser, loadPlaywright, mockApi, quietInit, VIEWPORTS } from './smoke-lib.mjs'

const out = process.env.SHOT_DIR
if (out) await fs.mkdir(out, { recursive: true })
const server = await ensureServer({ port: 5206 })
const { chromium } = await loadPlaywright()
const browser = await launchBrowser(chromium)

const iso = ms => new Date(Date.now() + ms).toISOString()
const plot = (slot, crop = null, state = 'empty', extra = {}) => ({ slot, crop, state, planted_at: iso(-36e5), ready_at: crop ? iso(state === 'ripe' ? -72e5 : 36e5) : null, wither_at: crop ? iso(17e7) : null, crop_seq: 1, yield_total: 10, yield_left: 10, fertilizer_used: 0, protected_until: iso(-36e5), ...extra })
const CROPS = ['carrot', 'wheat', 'corn', 'strawberry', 'sunflower', 'grape']
const LONG = 'AVeryLongDisplayNameWithoutASingleSpaceInIt长名字的朋友'
const people = ['Mia', 'Leo', LONG, 'Ana', ...Array.from({ length: 20 }, (_, i) => `Friend ${i + 5}`)]
const FRIENDS = people.map((display_name, i) => ({ username: `u_${i}`, display_name, avatar_url: null, steal_count: Math.max(0, 3 - i) }))

async function open(lang, width, theme, { friends = FRIENDS, motion = 'reduce', at = '/farm', record } = {}) {
  const dict = lang === 'zh' ? zh : en, viewport = VIEWPORTS[width]
  const context = await browser.newContext({ viewport, reducedMotion: motion, hasTouch: width < 768, deviceScaleFactor: record ? 1 : 2, ...(record && { recordVideo: { dir: record, size: viewport } }) })
  await mockApi(context, { user: { username: 'me', display_name: 'Reader', role: 'user', lang } })
  await context.route('**/api/friends/list', route => route.fulfill({ contentType: 'application/json', body: JSON.stringify({ ok: true, friends: friends.map(f => ({ ...f, remark: f.username === 'u_1' ? '攀岩搭子' : null })) }) }))
  const state = { requests: [], failList: false, slow: 0 }
  await context.route('**/api/farm/**', async route => {
    const endpoint = new URL(route.request().url()).pathname.slice('/api/farm/'.length)
    state.requests.push(endpoint)
    const reply = (data, status = 200) => route.fulfill({ status, contentType: 'application/json', body: JSON.stringify({ ok: status < 400, ...data }) })
    if (endpoint === 'me') return reply({ plots: CROPS.map((crop, i) => plot(i, crop, i % 2 ? 'growing' : 'ripe')), coins: 1240, level: 3, warehouse_count: 23, warehouse_cap: 200, unlocked: CROPS, free_seeds: { durian: 0 }, items: { fertilizer: 2 }, steals_today: 0, steal_cap: 10, today: '2027-01-01' })
    if (endpoint === 'shop') return reply({ categories: [], prices_day: '2027-01-01' })
    if (endpoint === 'log') return reply({ today: '2026-12-25', events: [] })
    if (endpoint === 'warehouse') return reply({ items: [], total: 23, cap: 200 })
    if (endpoint === 'friends') return state.failList ? reply({ code: 'RATE_LIMITED' }, 429) : reply({ friends })
    if (endpoint === 'steal_all') { await new Promise(r => setTimeout(r, state.slow)); return reply({ stolen: [{ slot: 0, crop: 'carrot', gained: 1 }], gained: 1, skipped: [] }) }
    if (endpoint.startsWith('u/')) {
      if (state.slow) await new Promise(r => setTimeout(r, state.slow))
      const friend = friends.find(f => f.username === decodeURIComponent(endpoint.slice(2)))
      if (!friend) return reply({ code: 'FARM_NOT_VISIBLE' }, 404)
      return reply({ owner: friend, plots: CROPS.map((crop, i) => plot(i, CROPS[(i + friends.indexOf(friend)) % 6], i < 4 ? 'ripe' : 'growing', { stealable: i < friend.steal_count, stolen_by_me: false, helpable: i >= 4 })), steals_today: 2, steal_cap: 10 })
    }
    throw new Error(`Unhandled farm mock: ${endpoint}`)
  })
  const page = await context.newPage(), errors = collectErrors(page), tag = `${lang}-${width}-${theme}`
  await quietInit(page, lang, theme)
  await page.addInitScript(() => localStorage.setItem('farm.tutorial.v1', 'done'))
  await page.goto(server.base + at)
  await page.locator('.farm-land').first().waitFor()
  const drawer = page.locator('.friend-drawer'), rows = drawer.locator('li button'), button = page.locator('.friend-drawer-tab'), title = page.locator('.farm-visit-head h2')
  return { context, page, state, dict, tag, drawer, rows, button, title,
    shown: async () => { await button.click(); await drawer.waitFor() },
    gone: () => drawer.waitFor({ state: 'detached' }),
    at: name => title.filter({ hasText: dict.farm.friendTitle.replace('{name}', name) }).waitFor(),
    home: () => title.waitFor({ state: 'detached' }),
    where: () => new URL(page.url()).pathname + new URL(page.url()).search,
    shot: name => out && page.screenshot({ path: path.join(out, `${tag}-${name}.png`) }),
    done: async () => { assert.deepEqual([errors.pageerrors, errors.consoleErrors], [[], []], tag); await context.close() } }
}

async function walk(lang, width, theme) {
  const { page, state, dict, tag, drawer, rows, button, shown, gone, at, home, where, shot, done } = await open(lang, width, theme)
  assert.equal(await page.locator('[data-tab="friends"]').count(), 0, `${tag}: no friends tab`)
  const size = await button.evaluate(e => { const b = e.getBoundingClientRect(), s = document.querySelector('.farm-scene').getBoundingClientRect(), d = document.querySelector('.glass-dock')?.getBoundingClientRect(); return { w: b.width, h: b.height, edge: Math.abs(s.right - b.right), inside: b.top > s.top && b.bottom < s.bottom, free: [...document.querySelectorAll('.farm-hit')].every(h => { const r = h.getBoundingClientRect(); return r.right <= b.left || r.left >= b.right || r.bottom <= b.top || r.top >= b.bottom }), seen: b.bottom <= (d?.height ? d.top : innerHeight) } })
  assert.ok(size.w >= 44 && size.h >= 44 && size.edge <= 2 && size.inside && size.free, `${tag}: the button sits on the scene's right edge, clear of every plot ${JSON.stringify(size)}`)
  if (width === 390) assert.ok(size.seen, `${tag}: the button is above the dock without scrolling ${JSON.stringify(size)}`)
  await shot('closed')

  await shown(); await rows.first().waitFor()
  const box = await drawer.boundingBox(), view = page.viewportSize()
  assert.deepEqual([Math.round(box.x + box.width), Math.round(box.y), Math.round(box.height)], [view.width, 0, view.height], `${tag}: full height on the right edge`)
  assert.equal(Math.round(box.width), 320, `${tag}: 320 wide`)
  assert.equal(await rows.count(), FRIENDS.length)
  const text = await rows.allInnerTexts()
  assert.ok(text[0].includes('Mia') && text[0].includes(dict.farm.canSteal.replace('{n}', '3')), text[0])
  assert.ok(text[1].includes('攀岩搭子') && !text[1].includes('Leo'), `${tag}: my remark stands in for the name`)
  assert.equal(text[3].trim(), 'Ana', `${tag}: nothing to take, nothing said`)
  assert.equal(await drawer.getByText(dict.friendDrawer.home, { exact: true }).count(), 0, `${tag}: no way home while at home`)
  const fit = await page.evaluate(() => {
    const ul = document.querySelector('.friend-drawer ul'), before = scrollY
    ul.scrollTop = 1e5
    const last = ul.lastElementChild.getBoundingClientRect(), panel = document.querySelector('.friend-drawer__panel')
    const result = { scrolls: ul.scrollHeight > ul.clientHeight, last: last.bottom <= innerHeight, page: scrollY === before, side: panel.scrollWidth <= panel.clientWidth && ul.scrollWidth <= ul.clientWidth, rows: [...ul.querySelectorAll('button')].every(e => e.getBoundingClientRect().height >= 44), locked: getComputedStyle(document.body).overflow === 'hidden' || getComputedStyle(document.documentElement).overflow === 'hidden' || document.body.style.position === 'fixed' }
    ul.scrollTop = 0
    return result
  })
  assert.deepEqual(fit, { scrolls: true, last: true, page: true, side: true, rows: true, locked: true }, `${tag}: the list scrolls by itself, a long name wraps`)
  await shot('open')
  await page.keyboard.press('Escape'); await gone()
  assert.ok(await button.evaluate(e => e === document.activeElement), `${tag}: Escape closes, the focus goes back to the button`)
  await shown(); await page.mouse.click(8, 400); await gone()                     // outside
  await shown(); await drawer.getByRole('button', { name: dict.common.close }).click(); await gone()

  // Three farms in a row without going home, then one step back is home.
  const names = ['Mia', '攀岩搭子', LONG]
  for (const [i, name] of names.entries()) {
    await shown()
    assert.deepEqual(await rows.nth(i).evaluate(async e => {
      const { top } = e.getBoundingClientRect()
      e.click(); await new Promise(requestAnimationFrame)
      return [!!e.closest('.is-closing'), e.getBoundingClientRect().top - top]
    }), [true, 0], `${tag}: the list stands still while it slides away`)
    await gone(); await at(name)
    assert.equal(where(), `/farm?u=u_${i}`)
    await page.locator('.farm-land[data-slot]').first().waitFor()
    if (i === 0) { await page.locator('[data-steal-all]').waitFor(); await shot('visiting') }
  }
  await shown(); await rows.nth(2).waitFor()
  assert.equal(await rows.nth(2).getAttribute('aria-current'), 'true')
  await shot('open-visiting')
  await rows.nth(2).click(); await gone(); await at(LONG)                          // the farm already on screen
  await page.reload(); await at(LONG)                                            // a refresh stays
  await page.goBack(); await home(); assert.equal(where(), '/farm', `${tag}: back leads home`)
  await shown(); await rows.first().click(); await gone(); await at('Mia')
  await shown(); await drawer.getByText(dict.friendDrawer.home, { exact: true }).click(); await gone(); await home()
  assert.equal(where(), '/farm')
  await shown(); await rows.first().click(); await at('Mia'); await gone()
  await page.locator('[data-tab="log"]').click(); await home()
  assert.ok(await page.locator('[data-tab="log"] input').isChecked(), `${tag}: a tab leaves the visit`)
  await page.locator('[data-tab="my"]').click()
  // The last friend's plots never stand under the next one's address.
  await shown(); await rows.first().click(); await at('Mia'); await gone()
  state.slow = 600
  await shown(); await rows.nth(1).click()
  await page.locator('.farm-visit-wait').waitFor()
  assert.equal(await page.locator('.farm-land[data-slot]').count(), 0)
  await at('攀岩搭子')
  await done()
}

// The address is no way in: the server refuses, and the page shows no plots and a way home.
async function refused(lang, width) {
  const { page, dict, shown, drawer, home, where, button, done } = await open(lang, width, 'light', { at: '/farm?u=stranger' })
  await page.getByRole('alert').filter({ hasText: dict.errors.FARM_NOT_VISIBLE }).waitFor()
  assert.equal(await page.locator('.farm-land[data-slot], [data-steal-all]').count(), 0)
  await shown(); await drawer.getByText(dict.friendDrawer.home, { exact: true }).click(); await home()
  assert.equal(where(), '/farm'); assert.ok(await button.isVisible())
  assert.equal((await page.locator('.farm-notice').innerText()).trim(), '', 'the refusal does not follow you home')
  await done()
}

async function empty(lang, width, theme) {
  const { page, state, dict, drawer, shown, gone, rows, shot, done } = await open(lang, width, theme, { friends: [] })
  await shown(); await drawer.getByText(dict.friendDrawer.empty).waitFor(); await shot('empty')
  await page.keyboard.press('Escape'); await gone()
  state.failList = true
  await shown(); await drawer.getByRole('alert').waitFor()
  state.failList = false
  await drawer.getByRole('button', { name: dict.common.retry }).click(); await drawer.getByText(dict.friendDrawer.empty).waitFor()
  assert.equal(await rows.count(), 0)
  await done()
}

// The phone's back button while the steal is on its way: the answer is not told as a harvest of my own.
async function backMidSteal() {
  const { page, state, rows, shown, gone, at, home, done } = await open('zh', 390, 'light', { motion: 'no-preference' })
  await shown(); await rows.first().click(); await gone(); await at('Mia')
  state.slow = 800; state.requests.length = 0
  await page.locator('[data-steal-all]').click()
  await page.goBack(); await home()
  await page.locator('.farm-panel[aria-busy="false"]').waitFor()
  assert.ok(state.requests.includes('steal_all') && state.requests.includes('friends'), 'the list is read again before it is opened')
  assert.equal(await page.locator('.farm-harvest-all-result').count(), 0)
  assert.equal(await page.locator('.farm-flight').count(), 0, 'her crops do not fly off my own land')
  await done()
}

// A finger, with motion on: right closes, a short pull springs back, up and down only scrolls.
async function swipe() {
  const { context, page, drawer, rows, shown, gone, done } = await open('zh', 390, 'light', { motion: 'no-preference' })
  const cdp = await context.newCDPSession(page)
  const drag = async (dx, dy) => {
    const at = (x, y) => [{ x, y }]
    await cdp.send('Input.dispatchTouchEvent', { type: 'touchStart', touchPoints: at(160, 480) })
    for (let i = 1; i <= 8; i++) { await cdp.send('Input.dispatchTouchEvent', { type: 'touchMove', touchPoints: at(160 + dx * i / 8, 480 + dy * i / 8) }); await page.waitForTimeout(16) }
    await cdp.send('Input.dispatchTouchEvent', { type: 'touchEnd', touchPoints: [] })
  }
  const still = () => page.waitForFunction(() => document.querySelector('.friend-drawer__panel')?.getAnimations().every(a => a.playState !== 'running'))
  await shown(); await rows.first().waitFor(); await still()
  await drag(40, 0); await page.waitForTimeout(400)
  assert.equal(await page.locator('.friend-drawer__panel').evaluate(e => e.style.transform), '', 'a short pull springs back')
  await drag(0, -240); await page.waitForTimeout(300)
  assert.ok(await drawer.isVisible() && await page.locator('.friend-drawer ul').evaluate(e => e.scrollTop > 60), 'up and down scrolls the list')
  assert.equal(await page.evaluate(() => location.search), '', 'no row was tapped by either')
  await drag(160, 0); await gone()
  await done()
}

// One short visit at a person's pace, to look at before a merge.
async function record(width, theme) {
  const dir = path.join(out, `video-${width}-${theme}`)
  const { context, page, dict, drawer, rows, shown, gone, at, home } = await open('zh', width, theme, { motion: 'no-preference', record: dir })
  const pause = ms => page.waitForTimeout(ms)
  await pause(1200)
  for (const [i, name] of ['Mia', '攀岩搭子'].entries()) { await shown(); await pause(1200); await rows.nth(i).click(); await gone(); await at(name); await pause(1400) }
  await shown(); await pause(900); await drawer.getByText(dict.friendDrawer.home, { exact: true }).click(); await gone(); await home(); await pause(900)
  await context.close()
}

const only = process.env.DRAWER_ONLY   // one part while iterating, such as `swipe` or `zh-390-dark`
const part = async (name, run) => { if (!only || only === name) { await run(); console.log('PASS', name) } }
try {
  for (const lang of ['en', 'zh']) for (const width of [390, 1440]) {
    for (const theme of ['light', 'dark']) await part(`${lang}-${width}-${theme}`, async () => { await walk(lang, width, theme); await empty(lang, width, theme) })
    await part(`refused-${lang}-${width}`, () => refused(lang, width))
  }
  await part('back-mid-steal', backMidSteal)
  await part('swipe', swipe)
  if (out && process.env.RECORD) for (const [width, theme] of [[390, 'light'], [1440, 'dark']]) await part(`record-${width}`, () => record(width, theme))
} finally { await browser.close(); await server.stop() }
