// Harvest all, shop unlock reasons and price history, in full Chromium with a
// mocked API: en/zh x 390/1440 x light/dark, one run with motion on, and the
// field with its bar on short and common desktop viewports.
//   CHROME_PATH, PLAYWRIGHT_MODULE, TEST_URL: see smoke-lib.mjs. SHOT_DIR moves the screenshots.
import assert from 'node:assert/strict'
import fs from 'node:fs/promises'
import path from 'node:path'
import { fileURLToPath } from 'node:url'
import en from '../src/i18n/en.js'
import zh from '../src/i18n/zh.js'
import { translate } from '../src/i18n/dict.js'
import { collectErrors, ensureServer, launchBrowser, loadPlaywright, mockApi, quietInit, VIEWPORTS } from './smoke-lib.mjs'

const out = process.env.SHOT_DIR || fileURLToPath(new URL('../../Doc/fix-shots/2026-12-24-farm-harvest-all-prices/', import.meta.url))
await fs.mkdir(out, { recursive: true })
const server = await ensureServer({ port: Number(process.env.SMOKE_PORT || 5205) })
const { chromium } = await loadPlaywright()
const browser = await launchBrowser(chromium)
const DAY = '2026-12-24'
const iso = offset => new Date(Date.now() + offset).toISOString()
const plot = (slot, crop = null, state = 'empty', extra = {}) => ({ slot, crop, state, planted_at: iso(-36e5), ready_at: crop ? iso(state === 'ripe' ? -36e5 : 36e5) : null, wither_at: crop ? iso(17e7) : null, yield_total: 10, yield_left: 10, crop_seq: 1, fertilizer_used: 0, protected_until: iso(-18e5), ...extra })
const ROWS = [ // slug, category, hours, base price, seed, coin unlock, level (farm_config.py)
  ['carrot', 'veg', 1, 2, 0, 0, null], ['wheat', 'grain', 2, 3, 1, 50, null], ['soybean', 'oil', 4, 7, 10, 150, null], ['corn', 'grain', 8, 15, 26, 400, null],
  ['rapeseed', 'oil', 12, 22, 28, 800, null], ['sunflower', 'cash', 16, 30, 36, 1500, null], ['cotton', 'cash', 24, 47, 62, 3000, null],
  ['strawberry', 'fruit', 3, 5, 5, null, 2], ['watermelon', 'fruit', 6, 11, 17, null, 3], ['grape', 'fruit', 10, 19, 30, null, 4], ['mango', 'fruit', 20, 38, 50, null, 5], ['durian', 'fruit', 48, 60, 500, null, 6],
]
const LEVELS = [[1, '新村民', 'New Villager', 0], [2, '老村民', 'Villager', 100], [3, '村民代表', 'Village Rep', 450], [4, '村委委员', 'Council Member', 1500], [5, '村支书', 'Village Elder', 4000], [6, '村长', 'Village Head', 30000]]
  .map(([level, name, name_en, xp]) => ({ level, name, name_en, xp, crops: ROWS.filter(r => r[6] === level).map(r => r[0]) }))
const SOURCES = [['daily_sign', 5, 1], ['listing', 10, 3], ['deal', 30, null], ['review', 10, null], ['wall', 2, 3], ['streak7', 20, null], ['pet_care', 2, 3], ['pet_touch', 1, 3], ['farm_daily', 5, 1], ['tod_rate', 2, 5]]
  .map(([kind, xp, per_day]) => ({ kind, xp, per_day })).concat({ kind: 'review_recv', xp: 10, per_day: null, by_rating: { 5: 10, 4: 5, 3: 2 } })
const priceOn = (slug, back) => { // stable, with a hot-sale spike now and then
  const base = ROWS.find(r => r[0] === slug)[3], wave = Math.sin((back + base) * 12.9898) * 43758.5453
  return Math.max(1, Math.round(base * ((back + base) % 12 === 5 ? 1.5 : .9 + (wave - Math.floor(wave)) * .2)))
}
const history = (slug, days) => Array.from({ length: days }, (_, i) => {
  const back = days - 1 - i
  return { day: new Date(Date.parse(`${DAY}T12:00:00Z`) - back * 864e5).toISOString().slice(0, 10), price: priceOn(slug, back) }
})

async function setup(context, lang, { twelve = false } = {}) {
  await mockApi(context, { user: { username: 'hidden_owner', display_name: 'Reader', role: 'horizon', lang } })
  const state = { requests: [], failHistory: true, mode: 'partial' }
  const unlocked = ['carrot', 'wheat', 'strawberry']
  const crops = ROWS.map(([slug, category, hours, base, seed, unlock_price, unlock_level]) => ({ slug, category, hours, seed, unlock_price, unlock_level, yield: slug === 'carrot' ? 7 : 10, base_price: base, today_price: priceOn(slug, 0), is_hot: slug === 'wheat', unlocked: unlocked.includes(slug), planted_now: slug === 'carrot' ? 3 : 0, limit: slug === 'durian' ? 1 : 3 }))
  const me = { plots: [plot(0, 'carrot', 'ripe'), plot(1, 'wheat', 'growing'), plot(2, 'strawberry', 'ripe', { yield_left: 8 }), plot(3, 'carrot', 'ripe'), plot(4), plot(5, 'wheat', 'growing', { ready_at: iso(-500) })],
    coins: 160, level: 2, warehouse_count: 180, warehouse_cap: 200, unlocked, free_seeds: { durian: 0 }, items: { fertilizer: 2 }, steals_today: 0, steal_cap: 10, today: DAY }
  if (twelve) while (me.plots.length < 12) me.plots.push(plot(me.plots.length, 'wheat', 'ripe'))
  const progress = { xp: 240, level: 2, level_name: '老村民', level_name_en: 'Villager', level_xp: 100, next_level_name: '村民代表', next_level_name_en: 'Village Rep', next_xp: 450, progress: .4 }
  Object.assign(state, { me, progress })
  await context.route('**/api/farm/**', async route => {
    const req = route.request(), url = new URL(req.url()), endpoint = url.pathname.slice('/api/farm/'.length)
    state.requests.push({ endpoint, method: req.method(), body: req.postData() ? req.postDataJSON() : null, query: url.search })
    const reply = (data, status = 200) => route.fulfill({ status, contentType: 'application/json', body: JSON.stringify({ ok: true, ...data }) })
    if (endpoint === 'me') return reply(me)
    if (endpoint === 'shop') return reply({ categories: ['veg', 'grain', 'oil', 'cash', 'fruit', 'items'].map(key => ({ key, items: key === 'items' ? [{ slug: 'fertilizer', category: 'items', price: 20, minutes: 60 }, me.plots.length < 12 ? { slug: 'plot', next_slot: me.plots.length, price: 200 } : { slug: 'plot', next_slot: null, price: null }] : crops.filter(c => c.category === key) })), prices_day: DAY, progress, levels: LEVELS, xp_sources: SOURCES })
    if (endpoint === 'prices') return reply({ day: DAY, items: crops.map(c => ({ slug: c.slug, category: c.category, price: priceOn(c.slug, 0), prev_price: priceOn(c.slug, 1), is_hot: c.is_hot })) })
    if (endpoint === 'prices/history') {
      const crop = url.searchParams.get('crop'), days = Number(url.searchParams.get('days'))
      await new Promise(r => setTimeout(r, 150))
      if (state.failHistory) { state.failHistory = false; return reply({ ok: false, code: 'RATE_LIMITED' }, 429) }
      return reply({ crop, days, today: DAY, points: history(crop, days).slice(-({ wheat: 4, soybean: 1 }[crop] || days)) })
    }
    if (endpoint === 'warehouse') return reply({ items: [{ crop: 'wheat', quantity: me.warehouse_count - 12, today_price: 2, is_hot: true }, { crop: 'corn', quantity: 12, today_price: priceOn('corn', 0), is_hot: false }], total: me.warehouse_count, cap: 200 })
    if (endpoint === 'friends') return reply({ friends: [{ username: 'pal', display_name: 'Pal', steal_count: 1 }] })
    if (endpoint === 'u/pal') return reply({ owner: { username: 'pal', display_name: 'Pal' }, plots: [plot(0, 'carrot', 'ripe', { stealable: true, stolen_by_me: false }), ...[1, 2, 3, 4, 5].map(s => plot(s))], steals_today: 0, steal_cap: 10 })
    if (endpoint === 'log') return reply({ today: DAY, events: [] })
    if (endpoint === 'harvest_all') {
      await new Promise(r => setTimeout(r, 250))
      const harvested = [], skipped = []
      for (const p of me.plots.filter(p => p.state === 'ripe')) {
        if (me.warehouse_count + p.yield_left > 200) { skipped.push({ slot: p.slot, code: 'WAREHOUSE_FULL' }); continue }
        me.warehouse_count += p.yield_left
        harvested.push({ slot: p.slot, crop: p.crop, gained: p.yield_left })
        me.plots[p.slot] = plot(p.slot)
      }
      if (!harvested.length) return reply({ ok: false, code: 'WAREHOUSE_FULL', params: { space: 200 - me.warehouse_count } }, 409)
      return reply({ ...me, harvested, skipped, gained: harvested.reduce((n, p) => n + p.gained, 0), farm_xp_awarded: true, xp_delta: 5 })
    }
    throw new Error(`Unhandled farm mock: ${req.method()} ${endpoint}`)
  })
  return state
}

const settle = page => page.evaluate(() => new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r))))
// Page coordinates: showing the summary may scroll a short screen.
const fieldBox = page => page.evaluate(() => { const r = document.querySelector('.farm-grid--land').getBoundingClientRect(); return [r.x, r.y + scrollY, r.width, r.height].map(Math.round) })
async function sane(page, label) {
  // Measure settled colours, after the shared button transitions.
  await page.evaluate(() => Promise.all(document.getAnimations().filter(a => a instanceof CSSTransition).map(a => a.finished.catch(() => {}))))
  const bad = await page.evaluate(() => {
    const rgb = c => { const n = c.match(/[\d.]+/g)?.map(Number) || [0, 0, 0]; return [...n.slice(0, 3).map(v => c.startsWith('color(srgb') ? v * 255 : v), n[3] ?? 1] }
    const blend = (a, b) => [...a.slice(0, 3).map((v, i) => v * a[3] + b[i] * (1 - a[3])), 1]
    const lum = c => c.slice(0, 3).map(v => v / 255).map(v => v <= .04045 ? v / 12.92 : ((v + .055) / 1.055) ** 2.4).reduce((s, v, i) => s + v * [.2126, .7152, .0722][i], 0)
    const ratio = el => {
      const chain = []; for (let n = el; n; n = n.parentElement) chain.unshift(n)
      const bg = chain.reduce((b, n) => blend(rgb(getComputedStyle(n).backgroundColor), b), [255, 255, 255, 1])
      const css = getComputedStyle(el), fg = blend(rgb(el.closest('svg') ? css.fill : css.color), bg)
      return (Math.max(lum(fg), lum(bg)) + .05) / (Math.min(lum(fg), lum(bg)) + .05)
    }
    const texts = [...document.querySelectorAll('.farm-harvest-all button, .farm-harvest-all p, .farm-shop p, .farm-shop button, .farm-unlock *, .xp-guide *, .farm-history *, .farm-price-toggle, .farm-price-toggle span')]
      .filter(e => e.getClientRects().length && [...e.childNodes].some(n => n.nodeType === 3 && n.textContent.trim()))
    return {
      overflow: document.documentElement.scrollWidth > innerWidth + 1,
      clipped: [...document.querySelectorAll('.farm-unlock, .farm-shop-status, .farm-harvest-all, .farm-history, .farm-stock, .xp-guide, .farm-prices td, .farm-prices th')].filter(e => e.scrollWidth > e.clientWidth + 1).map(e => e.className || e.tagName),
      faint: texts.map(e => ({ text: e.textContent.trim().slice(0, 50), ratio: +ratio(e).toFixed(2) })).filter(e => e.ratio < 4.5),
      placeholders: document.querySelector('.farm-page').innerText.match(/\{\w+\}|farm\.[a-zA-Z]+\.[a-zA-Z.]+/g),
    }
  })
  assert.deepEqual(bad, { overflow: false, clipped: [], faint: [], placeholders: null }, label)
}

async function open(lang, width, theme, { motion = 'reduce', height, ...options } = {}) {
  const context = await browser.newContext({ viewport: height ? { width, height } : VIEWPORTS[width], reducedMotion: motion, hasTouch: width < 768, deviceScaleFactor: width < 768 ? 2 : 1 })
  const state = await setup(context, lang, options)
  const page = await context.newPage()
  const errors = collectErrors(page)
  await quietInit(page, lang, theme)
  await page.addInitScript(() => localStorage.setItem('farm.tutorial.v1', 'done'))
  await page.goto(`${server.base}/farm`)
  await page.locator('.farm-land').first().waitFor()
  const t = (key, vars) => translate(lang, key, vars)
  return { context, page, state, t, dict: (lang === 'zh' ? zh : en).farm, tab: key => page.locator(`[data-tab="${key}"]`).click(),
    done: async label => { assert.deepEqual(errors.pageerrors, [], label); assert.deepEqual(errors.consoleErrors, [], label); await context.close() } }
}

async function run(lang, width, theme) {
  const tag = `${lang}-${width}-${theme}`
  const { page, state, t, dict, tab, done } = await open(lang, width, theme)
  const shot = (name, target = page) => target.screenshot({ path: path.join(out, `${tag}-${name}.png`) })
  const button = page.locator('[data-harvest-all]')

  // ── Harvest all ──
  // Three ripe plots; a fourth has run out locally but the server still says growing.
  assert.equal((await button.innerText()).trim(), t('farm.harvestAll.button', { n: 3 }), tag)
  const field = page.locator('.farm-grid--land')
  const before = await field.boundingBox(), place = await fieldBox(page), size = await button.boundingBox()
  assert.ok(size.height >= 44 && size.width >= 44 && size.y >= before.y + before.height - 1, `${tag}: button ${JSON.stringify(size)} under the field`)
  assert.ok(size.y + size.height <= VIEWPORTS[width].height, `${tag}: button is on the first screen`)
  await sane(page, `${tag} my farm`); await shot('harvest-button')
  await page.evaluate(() => { const b = document.querySelector('[data-harvest-all]'); b.click(); b.click() })
  assert.ok(await button.isDisabled(), `${tag}: inert while in flight`)
  const summary = page.locator('.farm-harvest-all-result')
  await summary.waitFor()
  const crops = [t('farm.harvestAll.item', { n: 10, crop: dict.crop.carrot }), t('farm.harvestAll.item', { n: 8, crop: dict.crop.strawberry })].join(dict.fx.listJoin)
  assert.deepEqual(await summary.locator('p').allInnerTexts(), [
    `${t('farm.harvestAll.done', { count: 2, crops })} · ${t('farm.xp', { n: 5 })}`,
    t('farm.harvestAll.skipped', { count: 1, reason: t('farm.harvestAll.noRoom', { n: 2 }) }),
  ], tag)
  const sent = () => state.requests.filter(r => r.endpoint === 'harvest_all')
  assert.deepEqual(sent().map(r => r.body), [{}], `${tag}: one request, no slot list`)
  assert.equal(await page.locator('.farm-fx--banner').count(), 0, `${tag}: no second banner over the summary`)
  await page.locator('.farm-panel[aria-busy="false"]').waitFor()
  assert.equal((await button.innerText()).trim(), t('farm.harvestAll.button', { n: 1 }), `${tag}: the skipped plot is still offered`)
  assert.deepEqual(await fieldBox(page), place, `${tag}: the field did not move`)
  assert.ok(await button.evaluate(e => e === document.activeElement), `${tag}: focus stays on the button`)
  await sane(page, `${tag} summary`); await shot('harvest-summary')
  // Nothing fits: the server's error, in the same place, and nothing is lost.
  await button.click()
  await page.waitForFunction(text => document.querySelector('.farm-harvest-all-result [role="status"]')?.innerText.trim() === text, t('farm.harvestAll.noRoom', { n: 2 }))
  assert.equal(sent().length, 2)
  await page.locator('.farm-panel[aria-busy="false"]').waitFor()
  await page.getByRole('button', { name: dict.menu.goSell, exact: true }).click()
  await page.locator('.farm-warehouse').waitFor()
  state.me.plots[3] = plot(3)
  await page.reload(); await page.locator('.farm-land').first().waitFor()
  assert.equal(await button.count(), 0, `${tag}: no ripe plot, no button`)
  await tab('my'); await page.locator('.friend-drawer-tab').click(); await page.locator('.friend-drawer li button').click()
  await page.locator('[data-steal-all]').waitFor()
  // Phone, tablet and desktop: the friend's buttons are centred under the field.
  const was = page.viewportSize()
  for (const wide of [was, { width: 768, height: 1024 }, was]) {
    await page.setViewportSize(wide)
    const off = await page.evaluate(() => { const mid = q => { const b = document.querySelector(q).getBoundingClientRect(); return b.left + b.width / 2 }; return Math.abs(mid('.farm-bar-buttons') - mid('.farm-scene')) })
    assert.ok(off <= 12, `${tag}: the buttons are ${off}px off centre at ${wide.width}`)
  }
  assert.equal(await button.count(), 0, `${tag}: never on a friend's farm`)

  // ── Shop ──
  await tab('shop'); await page.locator('.farm-shop-status').waitFor()
  const name = lang === 'zh' ? 'name' : 'name_en', level = n => ({ level: n, name: LEVELS[n - 1][name] })
  const status = await page.locator('.farm-shop-status').innerText()
  for (const line of [t('farm.unlockHow.you', { coins: 160, ...level(2), xp: 240 }), t('farm.unlockHow.next', { n: 210, ...level(3) }), dict.unlockHow.explain]) assert.ok(status.includes(line), `${tag}: ${line}`)
  const card = slug => page.locator(`[data-shop-item="${slug}"]`)
  const reason = async slug => {
    const b = card(slug).locator('button'), id = await b.getAttribute('aria-describedby')
    return { off: await b.getAttribute('aria-disabled') === 'true', label: (await b.innerText()).trim(), text: await page.evaluate(i => document.getElementById(i).innerText, id) }
  }
  const expect = {
    corn: [true, dict.unlock, [t('farm.unlockHow.coins', { n: 400 }), t('farm.unlockHow.coinsShort', { coins: 160, n: 240 })]],
    soybean: [false, dict.unlock, [t('farm.unlockHow.coins', { n: 150 }), t('farm.unlockHow.coinsEnough', { coins: 160 })]],
    durian: [true, t('farm.unlockHow.locked', { level: 6 }), [t('farm.unlockHow.level', level(6)), t('farm.unlockHow.levelNow', { ...level(2), xp: 240, n: 29760 })]],
    watermelon: [true, t('farm.unlockHow.locked', { level: 3 }), [t('farm.unlockHow.level', level(3)), t('farm.unlockHow.levelNow', { ...level(2), xp: 240, n: 210 })]],
    plot: [true, dict.buy, [t('farm.cost', { n: 200 }), t('farm.unlockHow.coinsShort', { coins: 160, n: 40 })]],
    fertilizer: [false, dict.buy, [t('farm.cost', { n: 20 }), t('farm.unlockHow.coinsEnough', { coins: 160 })]],
  }
  for (const [slug, [off, label, lines]] of Object.entries(expect)) {
    const got = await reason(slug)
    assert.equal(got.off, off, `${tag} ${slug}`); assert.equal(got.label, label, `${tag} ${slug}`)
    for (const line of lines) assert.ok(got.text.includes(line), `${tag} ${slug}: "${line}" in "${got.text}"`)
  }
  assert.equal(await card('wheat').locator('button').count(), 0); assert.ok((await card('wheat').innerText()).includes(dict.unlocked))
  assert.ok((await card('carrot').innerText()).includes(dict.unlockHow.plotLimit), `${tag}: planting limit is said`)
  await card('corn').locator('button').click({ force: true })
  assert.equal(state.requests.filter(r => r.endpoint === 'buy').length, 0, `${tag}: a locked button sends nothing`)
  await sane(page, `${tag} shop`)
  await page.evaluate(() => scrollTo(0, 0)); await shot('shop')
  await card('corn').scrollIntoViewIfNeeded(); await shot('shop-coins', card('corn'))
  await card('watermelon').scrollIntoViewIfNeeded(); await shot('shop-level', card('watermelon'))
  if (theme === 'light') {
    // The sticky top bar would be drawn across the middle of a tall element shot.
    const bar = await page.addStyleTag({ content: '.topbar, .env-ribbon, .env-ribbon * { display: none !important }' })
    await shot('shop-full', page.locator('.farm-shop')); await bar.evaluate(e => e.remove())
  }
  const guides = page.locator('[data-xp-guide]')
  assert.equal(await guides.count(), 2, `${tag}: explainer by the status and by the fruit`)
  await guides.last().click()
  const dialog = page.getByRole('dialog', { name: dict.xpGuide.title })
  await dialog.waitFor()
  assert.equal(await dialog.locator('[data-xp-source]').count(), SOURCES.length)
  const listing = await dialog.locator('[data-xp-source="listing"]').innerText()
  assert.ok(listing.includes('+10') && listing.includes(t('farm.xpGuide.perDay', { count: 3 })), listing)
  assert.ok((await dialog.locator('[aria-current]').innerText()).includes(LEVELS[1][name]))
  assert.ok((await dialog.locator('table').last().innerText()).includes(dict.crop.durian))
  await sane(page, `${tag} guide`); await shot('xp-guide')
  await page.keyboard.press('Escape'); await dialog.waitFor({ state: 'detached' })
  assert.ok(await guides.last().evaluate(e => e === document.activeElement), `${tag}: focus returns`)

  // ── Price history ──
  await tab('prices')
  const toggle = slug => page.locator(`tr[data-crop="${slug}"] button`)
  await toggle('grape').waitFor()
  assert.deepEqual(await page.locator('.farm-price-name > span:first-child').evaluateAll(els => els.filter(e => { const r = document.createRange(); r.selectNodeContents(e); return !e.textContent.includes(' ') && r.getClientRects().length > 1 }).map(e => e.textContent)), [], `${tag}: no crop name breaks inside a word`)
  const asked = () => state.requests.filter(r => r.endpoint === 'prices/history').map(r => r.query)
  assert.deepEqual(asked(), [], `${tag}: nothing is loaded before a tap`)
  await toggle('grape').click()
  await page.locator('.farm-history [role="alert"]').waitFor()
  await page.locator('.farm-history').getByRole('button', { name: dict.retry, exact: true }).click()
  const slider = page.locator('.farm-history [role="slider"]')
  await slider.waitFor()
  assert.equal(await toggle('grape').getAttribute('aria-expanded'), 'true')
  assert.ok(await page.locator(`#${await toggle('grape').getAttribute('aria-controls')}`).count())
  for (const days of [7, 30]) {
    await page.locator(`.farm-history [data-days="${days}"]`).click()
    await page.waitForFunction(n => document.querySelector('.farm-history [role="slider"]')?.getAttribute('aria-valuemax') === String(n - 1), days)
    const prices = history('grape', days).map(p => p.price)
    const stats = await page.locator('.farm-history-stats dd').allInnerTexts()
    assert.deepEqual(stats.slice(0, 3).map(Number), [prices.at(-1), Math.min(...prices), Math.max(...prices)], tag)
    assert.equal(await page.locator('.farm-history-table tbody tr').count(), days, `${tag}: table alternative`)
    const boxes = await page.locator('[data-day-label]').evaluateAll(els => els.map(e => { const r = e.getBoundingClientRect(); return [r.left, r.right] }))
    const frame = await slider.boundingBox()
    boxes.forEach(([left, right], i) => { assert.ok(left >= frame.x && right <= frame.x + frame.width + .5, `${tag} ${days}: label outside`); if (i) assert.ok(left >= boxes[i - 1][1] + 4, `${tag} ${days}: labels touch`) })
    await settle(page); await sane(page, `${tag} history ${days}`)
    await page.locator('tr[data-crop="grape"]').evaluate(e => e.scrollIntoView({ block: 'start' })); await page.evaluate(() => scrollBy(0, -90))
    await shot(`prices-${days}`)
  }
  // Keyboard, then pointer.
  await slider.focus(); await page.keyboard.press('Home')
  assert.equal(await slider.getAttribute('aria-valuenow'), '0')
  await page.keyboard.press('ArrowRight')
  const second = history('grape', 30)[1]
  assert.ok((await slider.getAttribute('aria-valuetext')).includes(String(second.price)))
  assert.equal(await page.locator('.farm-history-reading').innerText(), await slider.getAttribute('aria-valuetext'))
  const box = await slider.boundingBox()
  if (width < 768) await page.touchscreen.tap(box.x + box.width / 2, box.y + 60); else await page.mouse.move(box.x + box.width / 2, box.y + 60)
  assert.ok(Math.abs(Number(await slider.getAttribute('aria-valuenow')) - 14) <= 1, `${tag}: nearest day under the pointer`)
  await page.locator('.farm-history-table summary').click(); await sane(page, `${tag} table`)
  // One at a time, range kept, and nothing is asked twice.
  await toggle('carrot').press('Enter')
  await page.locator('#farm-history-carrot [role="slider"]').waitFor()
  assert.equal(await page.locator('.farm-price-detail').count(), 1)
  await toggle('grape').click(); await page.locator('#farm-history-grape [role="slider"]').waitFor()
  await page.locator('.farm-history [data-days="7"]').click(); await settle(page)
  assert.deepEqual(asked(), ['?crop=grape&days=7', '?crop=grape&days=7', '?crop=grape&days=30', '?crop=carrot&days=30'], `${tag}: cached per crop and range`)
  // A farm younger than the range says so; a single day still draws.
  for (const [slug, count] of [['wheat', 4], ['soybean', 1]]) {
    await toggle(slug).click(); await page.locator(`#farm-history-${slug} [role="slider"]`).waitFor()
    assert.equal(await page.locator('.farm-history-table tbody tr').count(), count)
    assert.equal(await page.locator('.farm-history-stats dd').count(), count > 1 ? 4 : 3)
    const since = await page.locator('.farm-history-since').innerText()
    assert.ok(since && !since.includes('{'), since)
    await sane(page, `${tag} short history ${slug}`)
    if (count > 1) { await page.locator('.farm-history').scrollIntoViewIfNeeded(); await shot('prices-since') }
  }
  await toggle('soybean').click()
  assert.equal(await page.locator('.farm-price-detail').count(), 0)
  assert.equal(await page.locator('.farm-history, .farm-history *').evaluateAll(els => els.filter(e => getComputedStyle(e).animationName !== 'none').length), 0)

  // ── Warehouse: the same chart under each product ──
  await tab('warehouse')
  const stock = slug => page.locator(`.farm-stock:has(#farm-qty-${slug})`), opener = slug => stock(slug).locator('.farm-price-toggle')
  const places = () => page.locator('.farm-stock button, .farm-stock input').evaluateAll(els => els.filter(e => !e.closest('.farm-history')).map(e => Math.round(e.getBoundingClientRect().top + scrollY)))
  const row = () => page.locator('.farm-stock').evaluateAll(els => els.map(e => Math.round(e.getBoundingClientRect().height)))
  await opener('corn').waitFor(); await settle(page)
  await sane(page, `${tag} stock`); await shot('stock')
  const closed = await places()
  if (width > 768) assert.equal(new Set(await row()).size, 1, `${tag}: closed cards line up, hot or not: ${await row()}`)
  await opener('corn').click(); await stock('corn').locator('[role="slider"]').waitFor(); await settle(page)
  assert.equal(await opener('corn').getAttribute('aria-expanded'), 'true')
  const week = history('corn', 7).map(p => p.price)
  assert.deepEqual((await stock('corn').locator('.farm-history-stats dd').allInnerTexts()).slice(0, 3).map(Number), [week.at(-1), Math.min(...week), Math.max(...week)], `${tag}: same numbers as the price board`)
  assert.deepEqual(await places(), closed, `${tag}: no button moves when a product opens`)
  await sane(page, `${tag} stock open`); await shot('stock-open')
  await stock('corn').locator('[data-days="30"]').click()
  await page.waitForFunction(() => document.querySelector('.farm-stock [role="slider"]')?.getAttribute('aria-valuemax') === '29')
  await stock('corn').locator('summary').click(); await sane(page, `${tag} stock table`)
  await opener('wheat').click(); await stock('wheat').locator('[role="slider"]').waitFor()
  assert.equal(await page.locator('.farm-stock .farm-history').count(), 2, `${tag}: products open one by one`)
  await opener('corn').click(); await opener('wheat').click()
  assert.equal(await page.locator('.farm-stock .farm-history').count(), 0)
  assert.equal(state.requests.filter(r => r.endpoint === 'sell').length, 0, `${tag}: looking at a price sells nothing`)
  await done(tag)
  console.log('PASS', tag)
}

try {
  const only = process.env.FARM_ONLY
  for (const lang of ['en', 'zh']) for (const width of [390, 1440]) for (const theme of ['light', 'dark']) if (!only || only === `${lang}-${width}-${theme}`) await run(lang, width, theme)
  // Motion on: one fruit per harvested plot flies, then the page is still.
  {
    const { page, done } = await open('en', 390, 'light', { motion: 'no-preference' })
    await page.locator('[data-harvest-all]').click()
    await page.locator('.farm-flight').first().waitFor({ state: 'attached' })
    assert.equal(await page.locator('.farm-flight span').count(), 2)
    const basket = await page.locator('[data-tab="warehouse"]').boundingBox()
    const ends = await page.locator('.farm-flight span').evaluateAll(els => els.map(e => { const a = e.getAnimations()[0]; a.pause(); a.currentTime = a.effect.getComputedTiming().endTime - .01; const r = e.getBoundingClientRect(); a.play(); return [r.left + r.width / 2, r.top + r.height / 2] }))
    for (const [x, y] of ends) assert.ok(x >= basket.x && x <= basket.x + basket.width && y >= basket.y && y <= basket.y + basket.height, `fruit lands on the Warehouse tab: ${x},${y}`)
    await page.locator('.farm-flight').first().waitFor({ state: 'detached' })
    await done('motion'); console.log('PASS motion')
  }
  {
    const { page, done } = await open('en', 390, 'light')
    await page.locator('[data-harvest-all]').click(); await page.locator('.farm-harvest-all-result').waitFor()
    assert.equal(await page.locator('.farm-flight').count(), 0)
    await done('reduced'); console.log('PASS reduced motion')
  }
  // The bar never covers a plot, and a desktop shows field and bar without scrolling.
  for (const lang of ['zh', 'en']) for (const [width, height] of [[360, 640], [390, 667], [1280, 720], [1366, 768], [1440, 900], [1920, 1080]]) for (const twelve of [false, true]) {
    const name = `${lang}-${width}x${height}-${twelve ? 12 : 6}`
    const { page, done } = await open(lang, width, 'light', { twelve, height })
    const layout = () => page.evaluate(() => {
      const box = s => document.querySelector(s).getBoundingClientRect()
      return { scene: Math.round(box('.farm-scene').height), gap: box('.farm-bar').top - box('.farm-scene').bottom, scrolls: document.documentElement.scrollHeight > innerHeight, wide: document.documentElement.scrollWidth > innerWidth }
    })
    // Every plot keeps a free square to tap (24px on a phone, 16px with a mouse), once scrolled to.
    const tappable = () => page.locator('.farm-land[data-slot]').evaluateAll(els => els.filter(e => {
      e.scrollIntoView({ block: 'nearest' })
      const r = e.getBoundingClientRect(), pad = innerWidth < 1024 ? 12 : 8
      for (let y = r.top + pad; y <= r.bottom - pad; y += 4) for (let x = r.left + pad; x <= r.right - pad; x += 4) {
        if ([[0, 0], [-pad, -pad], [pad, -pad], [-pad, pad], [pad, pad]].every(([a, b]) => e.contains(document.elementFromPoint(x + a, y + b)))) return false
      }
      return true
    }).map(e => e.dataset.slot))
    const check = async (state, scene) => {
      const m = await layout()
      assert.ok(m.gap >= 0, `${name} ${state}: bar overlaps the scene by ${-m.gap}`)
      assert.equal(m.wide, false, `${name} ${state}: horizontal overflow`)
      if (width >= 1024) assert.equal(m.scrolls, false, `${name} ${state}: fits one screen`)
      if (scene) assert.equal(m.scene, scene, `${name} ${state}: the scene keeps its size`)
      assert.deepEqual(await tappable(), [], `${name} ${state}: plots under something`)
      return m.scene
    }
    await settle(page)
    const scene = await check('ripe')
    const button = page.locator('[data-harvest-all]')
    await button.scrollIntoViewIfNeeded()
    if (lang === 'zh' && twelve && height < 800) await page.screenshot({ path: path.join(out, `fit-${name}.png`) })
    await button.click()
    const summary = page.locator('.farm-harvest-all-result')
    await summary.waitFor(); await page.locator('.farm-panel[aria-busy="false"]').waitFor(); await settle(page)
    const seen = await summary.boundingBox()
    assert.ok(seen.y >= 0 && seen.y + seen.height <= height, `${name}: the summary is on screen (${JSON.stringify(seen)})`)
    if (lang === 'zh' && twelve && height < 800) await page.screenshot({ path: path.join(out, `fit-${name}-summary.png`) })
    await check('summary', scene)
    await done(name); console.log('PASS', name)
  }
} finally { await browser.close(); await server.stop() }
