// Portrait-photo display + upload crop check: 390/1440 × en/zh.
//
//   frames  Market cards are 4:5; there and in the Home stack a portrait photo fills
//           (object-fit: cover), a landscape one is shown whole over a blurred
//           copy of itself (FramedPhoto)
//   covers  Groups card + room header and Places card + detail hero are 16:9;
//           a square logo and a portrait photo are shown whole over a blurred
//           copy (top and bottom bands both visible), a 16:9 one fills, the
//           status chip / price badge stays on top, no cover = the old icon.
//           Groups show the square one as a circle, as in the chat list
//           COVER_SHOTS=before runs only this part without assertions and
//           writes before-*.png (for a checkout that predates the change)
//   crop    Places cover (16:9), Groups picture and Profile avatar (round, 1:1)
//           open the shared crop dialog; the confirmed file has the frame's
//           aspect, dragging changes which part is kept, Escape keeps nothing;
//           zoomed out (slider, wheel, and a two-finger pinch sent as touch
//           events at 390) the whole photo is in the frame and in the file
//
// Mocked API, fake socket (tests/vite.chatpill.config.js). Env as in
// smoke-lib.mjs, plus SHOT_DIR for the screenshots and BOOTSTRAP_CSS: a local
// bootstrap.min.css served in place of the CDN copy when the machine is offline.
import assert from 'node:assert/strict'
import fs from 'node:fs/promises'
import path from 'node:path'
import en from '../src/i18n/en.js'
import zh from '../src/i18n/zh.js'
import {
  HERE, REPO, USER, VIEWPORTS, chatsPlus, collectErrors, ensureServer, json, launchBrowser, loadPlaywright,
  mockApi, printTable, quietInit,
} from './smoke-lib.mjs'

const OUT = process.env.SHOT_DIR || path.join(REPO, 'Doc/fix-shots/20261223-cover-whole-photo')
const BEFORE = process.env.COVER_SHOTS === 'before'
await fs.mkdir(OUT, { recursive: true })
const PORTRAIT = path.join(HERE, 'fixtures/portrait-bands.png')   // 600×900: red / green / blue bands
const portraitUrl = 'data:image/png;base64,' + (await fs.readFile(PORTRAIT)).toString('base64')
const landscapeUrl = 'data:image/png;base64,' + (await fs.readFile(path.join(HERE, 'fixtures/landscape-bands.png'))).toString('base64')   // 900×600
const fixtureUrl = async (name) => 'data:image/png;base64,' + (await fs.readFile(path.join(HERE, 'fixtures', name))).toString('base64')
const squareUrl = await fixtureUrl('square-logo.png')   // 600×600: red band, a ring logo on white, blue band
const wideUrl = await fixtureUrl('wide-bands.png')      // 1600×900: red / green / blue bands
const DICT = { en, zh }

// One cover per shape, plus one without: [key, url, how the photo must sit in a 16:9 frame].
const COVERS = [['square', squareUrl, 'contain'], ['portrait', portraitUrl, 'contain'], ['wide', wideUrl, 'cover'], ['none', null, null]]
const GROUPS = COVERS.map(([key, url], i) => ({
  id: `00000000-0000-4000-8000-00000000000${i}`, name: `Cover ${key}`, description: 'Sunday laundry run', category: '',
  cover_url: url, visibility: 'public', join_policy: 'open', my_status: ['member', 'pending', 'full', null][i],
  member_count: 3, max_members: 3, members: [], owner: 'mia', owner_display: 'Mia', recruit: null, pending_requests: 0,
}))
const PLACES = COVERS.map(([key, url], i) => ({
  id: `p${i}`, title: `Cover ${key}`, subtitle: 'Soup dumplings', category: 'restaurant', cuisine: 'chinese', price_per_person: 25, score: null, top_dishes: [],
  published: true, cover_url: url, created_at: '2026-12-01T00:00:00', summary: '', body: '', address: '',
  rating: null, difficulty: null, distance_km: null, duration_min: null,
}))

const LISTINGS = [0, 1, 2].map(i => ({
  id: `l${i}`, title: `Portrait listing ${i}`, price: 10 + i, category: 'furniture', status: 'active',
  seller_username: 'mia', seller_display: 'Mia', images: [{ id: i, url: i === 2 ? landscapeUrl : portraitUrl }],
  created_at: '2026-12-01T00:00:00', updated_at: '2026-12-01T00:00:00',
  pickup_available: true, delivery_available: false, condition: 'new', description: '', slot: ['hot', 'fresh', 'rotate'][i],
  ...(i === 2 ? { status: 'sold' } : {}),
}))
const CATEGORIES = [{ slug: 'furniture', label: 'Furniture', label_zh: '家具', icon: 'fa-couch', order: 1, active: true }]

const { chromium } = await loadPlaywright()
const server = await ensureServer({ port: 5196 })
const browser = await launchBrowser(chromium)
const rows = []
let failed = false

/** Natural size and the colour band at the centre, near the top and near the bottom of an <img>. */
const inspect = (locator, edge = 0.04) => locator.evaluate(async (img, edge) => {
  if (!img.complete) await new Promise(r => { img.onload = r; img.onerror = r })
  const c = document.createElement('canvas')
  c.width = img.naturalWidth; c.height = img.naturalHeight
  const ctx = c.getContext('2d'); ctx.drawImage(img, 0, 0)
  const at = (fy) => {
    const [r, g, b] = ctx.getImageData(c.width >> 1, Math.floor(c.height * fy), 1, 1).data
    return r > g && r > b ? 'red' : g > b ? 'green' : 'blue'
  }
  return { w: img.naturalWidth, h: img.naturalHeight, mid: at(0.5), top: at(edge), bottom: at(1 - edge) }
}, edge)

async function cropDialog(page, T, { drag = false, shot } = {}) {
  const dialog = page.locator('.crop-dialog')
  await dialog.waitFor()
  assert.equal(await dialog.locator('.modal-title').innerText(), T.crop.title)
  const frame = dialog.locator('.crop-frame')
  await frame.locator('img').waitFor()
  await page.waitForFunction(() => document.querySelector('.crop-frame img')?.style.width)
  const box = await frame.boundingBox()
  const overflow = await page.evaluate(() => document.documentElement.scrollWidth > window.innerWidth + 1)
  assert.equal(overflow, false, 'crop dialog overflows the viewport')
  assert.ok(box.x >= 0 && box.x + box.width <= page.viewportSize().width + 1, 'crop frame is cut off')
  if (drag) {
    // Pull the picture down: the top (red) band comes into the frame.
    await page.mouse.move(box.x + box.width / 2, box.y + box.height / 2)
    await page.mouse.down()
    await page.mouse.move(box.x + box.width / 2, box.y + box.height / 2 + 2000, { steps: 4 })
    await page.mouse.up()
  }
  if (shot) await page.screenshot({ path: path.join(OUT, shot) })
  return dialog
}

/** Colour at the top and bottom of what a frame actually paints, left of centre: a badge can reach the middle. */
async function bandsOf(page, frame) {
  const png = (await frame.screenshot()).toString('base64')
  return page.evaluate(async (b64) => {
    const img = new Image(); img.src = 'data:image/png;base64,' + b64; await img.decode()
    const c = document.createElement('canvas'); c.width = img.width; c.height = img.height
    const ctx = c.getContext('2d'); ctx.drawImage(img, 0, 0)
    const at = (fy) => {
      const [r, g, b] = ctx.getImageData(Math.round(img.width / 3), Math.round(img.height * fy), 1, 1).data
      return r > 150 && g < 90 && b < 90 ? 'red' : b > 150 && r < 90 && g < 90 ? 'blue' : 'other'
    }
    return [at(0.06), at(0.94)]
  }, png)
}

/** Zoom all the way out: a pinch on a touch page, the wheel on the desktop,
 *  then the slider's own end. Returns the photo and the frame as painted. */
async function zoomOut(page, dialog) {
  const frame = dialog.locator('.crop-frame'); const slider = dialog.locator('.crop-zoom input')
  const box = await frame.boundingBox(); const x = box.x + box.width / 2; const y = box.y + box.height / 2
  const before = Number(await slider.inputValue())
  if (page.viewportSize().width === 390) {
    const cdp = await page.context().newCDPSession(page)
    const fingers = (d) => [{ x: x - d, y, id: 1 }, { x: x + d, y, id: 2 }]
    await cdp.send('Input.dispatchTouchEvent', { type: 'touchStart', touchPoints: fingers(box.width * 0.4) })
    for (const d of [0.38, 0.36, 0.34]) await cdp.send('Input.dispatchTouchEvent', { type: 'touchMove', touchPoints: fingers(box.width * d) })
    await cdp.send('Input.dispatchTouchEvent', { type: 'touchEnd', touchPoints: [] })
  } else {
    await page.mouse.move(x, y); await page.mouse.wheel(0, 60)
  }
  await page.waitForFunction(([el, v]) => Number(el.value) < v, [await slider.elementHandle(), before])
  await slider.press('Home')
  return frame.evaluate((el) => {
    const f = el.getBoundingClientRect(); const i = el.querySelector('img').getBoundingClientRect()
    const cx = f.left + f.width / 2; const cy = f.top + f.height / 2
    return {
      inside: i.left >= f.left - 1 && i.right <= f.right + 1 && i.top >= f.top - 1 && i.bottom <= f.bottom + 1,
      centred: Math.abs(i.left + i.width / 2 - cx) < 1 && Math.abs(i.top + i.height / 2 - cy) < 1,
      // how far the photo's corner is from the centre, as a share of the circle's radius
      corner: Math.hypot(i.width, i.height) / f.width,
    }
  })
}

/** One cover frame (16:9 unless `shape` says otherwise): shape, whole photo vs fill, blurred copy, label on top. */
async function checkCover(page, frame, expect, where, label, shape = 16 / 9, circle = false) {
  // Centred, so the sticky top bar is not in the frame's screenshot.
  await frame.evaluate(el => el.scrollIntoView({ block: 'center' }))
  await frame.evaluate((el) => {
    const img = el.matches('img') ? el : [...el.querySelectorAll('img')].pop()   // the room header was a bare <img> before
    return img.complete || new Promise(r => { img.onload = r; img.onerror = r })
  })
  if (BEFORE) return
  if (expect === 'contain') await frame.locator('img.framed-photo--fit').waitFor()
  const got = await frame.evaluate((el) => {
    const bg = el.querySelector('img.framed-photo__bg'); const img = el.querySelector('img.framed-photo')
    const r = el.getBoundingClientRect(); const ir = img.getBoundingClientRect()
    return {
      ratio: r.width / r.height, fit: getComputedStyle(img).objectFit, bg: !!bg,
      blurred: bg ? /blur/.test(getComputedStyle(bg).filter) : null,
      inside: ir.left >= r.left - 1 && ir.right <= r.right + 1 && ir.top >= r.top - 1 && ir.bottom <= r.bottom + 1,
      filled: Math.abs(img.offsetWidth - r.width) < 1.5 && Math.abs(img.offsetHeight - r.height) < 1.5,
    }
  })
  assert.ok(Math.abs(got.ratio - shape) < 0.02, `${where}: frame ratio ${got.ratio}`)
  assert.deepEqual({ fit: got.fit, bg: got.bg, blurred: got.blurred, inside: got.inside, filled: got.filled },
    { fit: expect, bg: expect === 'contain', blurred: expect === 'contain' ? true : null, inside: true, filled: true }, where)
  assert.equal(await frame.locator('img.framed-photo').evaluate(el => getComputedStyle(el).clipPath !== 'none'), circle, `${where}: circle`)
  if (!circle) assert.deepEqual(await bandsOf(page, frame), ['red', 'blue'], `${where}: the top and bottom of the photo are both in the frame`)
  if (label) {
    await label.waitFor()
    const onTop = await label.evaluate((el) => {
      const r = el.getBoundingClientRect()
      const hit = document.elementFromPoint(r.left + r.width / 2, r.top + r.height / 2)
      return r.width > 0 && (hit === el || el.contains(hit))
    })
    assert.ok(onTop, `${where}: label is covered by the photo`)
  }
}

async function covers(page, base, name, result) {
  const pre = BEFORE ? 'before' : 'after'
  const noOverflow = async (where) => {
    if (BEFORE) return
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth > window.innerWidth + 1), false, `${where}: horizontal overflow`)
  }
  const real = COVERS.filter(c => c[1])
  // ── Groups lobby cards ──
  await page.goto(base + '/groups', { waitUntil: 'networkidle' })
  await chatsPlus(page, 1)
  await page.locator('.gr-card').nth(COVERS.length - 1).waitFor()
  for (const [i, [key, , expect]] of real.entries()) {
    const card = page.locator('.gr-card').nth(i)
    await checkCover(page, card.locator('.gr-card__img'), expect, `group card ${key}`, card.locator('.gr-card__chip'), 16 / 9, key === 'square')
  }
  const bare = page.locator('.gr-card').nth(COVERS.length - 1).locator('.gr-card__img')
  assert.deepEqual([await bare.locator('img').count(), await bare.locator('i.gr-card__ph').count()], [0, 1], 'group card without a cover keeps its icon')
  await noOverflow('groups lobby')
  await page.evaluate(() => window.scrollTo(0, 0))
  await page.screenshot({ path: path.join(OUT, `${pre}-groups-cards-${name}.png`), fullPage: true })
  // ── What a group says about itself ──
  for (const [i, [key, , expect]] of real.entries()) {
    await page.goto(`${base}/groups?g=${GROUPS[i].id}`, { waitUntil: 'networkidle' })
    const cover = page.locator('.gr-about__cover')
    if (await page.locator('.fr-ph .fr-more__btn').count()) {
      await page.locator('.fr-ph .fr-more__btn').click()
      await page.locator('.fr-menu__item', { hasText: DICT[name.slice(0, 2)].groups.room.about }).click()
    }
    await cover.waitFor()
    await checkCover(page, cover, expect, `group room ${key}`, null, 16 / 9, key === 'square')
    if (!BEFORE) {
      assert.ok((await cover.boundingBox()).width > 300, 'the cover is shown large')
      assert.equal(await cover.locator('img.framed-photo').getAttribute('alt'), DICT[name.slice(0, 2)].groups.room.coverAlt.replace('{name}', GROUPS[i].name))
    }
    await noOverflow(`group room ${key}`)
    if (key === 'square') await page.screenshot({ path: path.join(OUT, `${pre}-group-room-${name}.png`) })
  }
  // ── Places cards ──
  await page.goto(base + '/places/c/restaurant', { waitUntil: 'networkidle' })
  await page.locator('.pl-card').nth(COVERS.length - 1).waitFor()
  for (const [i, [key, , expect]] of real.entries()) {
    const card = page.locator('.pl-card').nth(i)
    await checkCover(page, card.locator('.pl-card__image'), expect, `place card ${key}`, card.locator('.pl-card__badge'), page.viewportSize().width <= 640 ? 4 / 3 : 16 / 9)
  }
  const plain = page.locator('.pl-card').nth(COVERS.length - 1).locator('.pl-card__image')
  assert.equal(await plain.locator('img').last().getAttribute('src'), '/places/restaurant.webp', 'place card without a cover shows its section')
  await noOverflow('places')
  await page.evaluate(() => window.scrollTo(0, 0))
  await page.screenshot({ path: path.join(OUT, `${pre}-places-cards-${name}.png`), fullPage: true })
  // ── Place detail hero ──
  for (const [i, [key, , expect]] of real.entries()) {
    await page.goto(`${base}/places/p${i}`, { waitUntil: 'networkidle' })
    const hero = page.locator('.pl-hero')
    await hero.waitFor()
    await checkCover(page, hero, expect, `place hero ${key}`)
    await noOverflow(`place hero ${key}`)
    if (key === 'square') await page.screenshot({ path: path.join(OUT, `${pre}-place-detail-${name}.png`) })
  }
  result.covers = `${real.length}×4`
}

async function scenario(lang, width) {
  const T = DICT[lang]
  const name = `${lang}@${width}`
  const context = await browser.newContext({ viewport: VIEWPORTS[width], hasTouch: width === 390 })
  await mockApi(context, { user: { ...USER, lang } })
  await context.route('**/api/market/my', json({ ok: true, listings: [] }))
  await context.route('**/api/market/listings*', json({ ok: true, listings: LISTINGS, total: 3, has_more: false }))
  await context.route('**/api/market/categories', json({ ok: true, categories: CATEGORIES }))
  await context.route('**/api/market/rail/deck', json({ ok: true, items: LISTINGS }))
  await context.route('**/api/places/categories', json({ ok: true, categories: [{ slug: 'restaurant' }], cuisines: [{ slug: 'chinese' }] }))
  await context.route('**/api/places', json({ ok: true, categories: [{ slug: 'restaurant' }], cuisines: [{ slug: 'chinese' }], places: PLACES }))
  await context.route(/\/api\/places\/p\d$/, (route) => json({ ok: true, place: PLACES[Number(route.request().url().slice(-1))] })(route))
  await context.route('**/api/groups/lobby*', json({ ok: true, groups: GROUPS, categories: [] }))
  await context.route(/\/api\/groups\/[0-9a-f-]{36}$/, (route) => json({ ok: true, group: GROUPS[Number(route.request().url().slice(-1))] })(route))
  if (process.env.BOOTSTRAP_CSS) {
    const css = await fs.readFile(process.env.BOOTSTRAP_CSS, 'utf8')
    await context.route(/^https:\/\/(cdn\.jsdelivr\.net|cdnjs\.cloudflare\.com)\//, r => r.fulfill({ status: 200, body: '' }))
    await context.route('https://cdn.jsdelivr.net/npm/bootstrap@*/dist/css/bootstrap.min.css', r => r.fulfill({ status: 200, contentType: 'text/css', body: css }))
  }
  const page = await context.newPage()
  const errors = collectErrors(page)
  await quietInit(page, lang)
  const result = { name, covers: '', rail: '', card: '', place: '', group: '', avatar: '', errors: 0, verdict: 'PASS' }
  try {
    await covers(page, server.base, name, result)
    if (BEFORE) { rows.push(result); await context.close(); return }

    // ── frames ──
    const ratio = (sel) => page.locator(sel).first().evaluate(el => {
      const r = el.getBoundingClientRect(); const img = el.querySelector('img')
      return { ratio: r.width / r.height, fit: getComputedStyle(img).objectFit, imgW: img.getBoundingClientRect().width, w: r.width }
    })
    // Per frame: is there a blurred copy, how the photo itself is fitted, and
    // whether the copy keeps its blur (the sold / hover rules must not win).
    const framed = (sel) => page.locator(sel).evaluateAll(els => els.map(el => {
      const bg = el.querySelector('img.framed-photo__bg'); const img = el.querySelector('img.framed-photo')
      const r = el.getBoundingClientRect(); const ir = img.getBoundingClientRect()
      return {
        bg: !!bg, fit: getComputedStyle(img).objectFit, blurred: bg ? /blur/.test(getComputedStyle(bg).filter) : null,
        inside: ir.left >= r.left - 1 && ir.right <= r.right + 1 && ir.top >= r.top - 1 && ir.bottom <= r.bottom + 1,
      }
    }))
    const EXPECT_FRAMED = [
      { bg: false, fit: 'cover', blurred: null, inside: true },
      { bg: false, fit: 'cover', blurred: null, inside: true },
      { bg: true, fit: 'contain', blurred: true, inside: true },
    ]
    await page.goto(server.base + '/home', { waitUntil: 'networkidle' })
    await page.locator('.swipe-face__photo img.framed-photo--fit').waitFor()
    const rail = await ratio('.swipe-face__photo')
    assert.equal(rail.fit, 'cover')
    result.rail = rail.ratio.toFixed(3)
    assert.deepEqual(await framed('.swipe-face__photo'), EXPECT_FRAMED, 'rail: portrait fills, landscape is whole')
    await page.locator('.market-rail').scrollIntoViewIfNeeded()
    await page.screenshot({ path: path.join(OUT, `home-rail-${name}.png`) })

    await page.goto(server.base + '/market', { waitUntil: 'networkidle' })
    await page.locator('.market-card__img img.framed-photo--fit').waitFor()
    const card = await ratio('.market-card__img')
    assert.ok(Math.abs(card.ratio - 0.8) < 0.01, `card frame ratio ${card.ratio}`)
    assert.equal(card.fit, 'cover')
    assert.ok(Math.abs(card.imgW - card.w) < 1.5, 'photo does not fill the card frame')
    result.card = card.ratio.toFixed(3)
    // A sold landscape card under hover: the copy keeps its blur and its
    // enlargement, and the whole photo stays opaque over it.
    await page.locator('.market-card').nth(2).hover()
    const soldFit = await page.locator('.market-card__img--sold').evaluate(el => {
      const bg = getComputedStyle(el.querySelector('img.framed-photo__bg')); const img = getComputedStyle(el.querySelector('img.framed-photo--fit'))
      return { blur: /blur/.test(bg.filter), scaled: bg.transform !== 'none', opacity: img.opacity }
    })
    assert.deepEqual(soldFit, { blur: true, scaled: true, opacity: '1' }, 'sold landscape card under hover')
    assert.deepEqual(await framed('.market-card__img'), EXPECT_FRAMED, 'cards: portrait fills, landscape is whole')
    await page.screenshot({ path: path.join(OUT, `market-${name}.png`) })

    // ── Places cover, 16:9 ──
    await page.goto(server.base + '/places', { waitUntil: 'networkidle' })
    await page.locator('.pl-write').click()
    await page.locator('#pl-cover').setInputFiles(PORTRAIT)
    await cropDialog(page, T)
    await page.keyboard.press('Escape')                       // cancel: nothing kept, form still open
    await page.locator('.crop-dialog').waitFor({ state: 'detached' })
    assert.equal(await page.locator('.pl-cover-preview').count(), 0)
    assert.equal(await page.locator('.pl-form').count(), 1)
    await page.locator('#pl-cover').setInputFiles(PORTRAIT)
    let dialog = await cropDialog(page, T, { shot: `crop-place-${name}.png` })
    await dialog.getByRole('button', { name: T.crop.confirm, exact: true }).click()
    let got = await inspect(page.locator('.pl-cover-preview img'))
    assert.ok(Math.abs(got.w / got.h - 16 / 9) < 0.01, `place cover ${got.w}×${got.h}`)
    assert.equal(got.mid, 'green', 'default crop is the middle of the photo')
    await page.locator('#pl-cover').setInputFiles(PORTRAIT)
    dialog = await cropDialog(page, T, { drag: true })
    // The first crop's preview is still on screen until the new file is ready.
    const firstPreview = await page.locator('.pl-cover-preview img').getAttribute('src')
    await dialog.getByRole('button', { name: T.crop.confirm, exact: true }).click()
    await page.waitForFunction((old) => { const img = document.querySelector('.pl-cover-preview img'); return img && img.getAttribute('src') !== old }, firstPreview)
    got = await inspect(page.locator('.pl-cover-preview img'))
    assert.equal(got.mid, 'red', 'dragging down keeps the top of the photo')
    result.place = `${got.w}×${got.h}`
    // Zoomed out: the whole portrait, top band to bottom band, in a 16:9 file.
    await page.locator('#pl-cover').setInputFiles(PORTRAIT)
    dialog = await cropDialog(page, T)
    let out = await zoomOut(page, dialog)
    assert.ok(out.inside && out.centred, 'place cover: the whole photo is in the frame')
    await page.screenshot({ path: path.join(OUT, `crop-place-out-${name}.png`) })
    const secondPreview = await page.locator('.pl-cover-preview img').getAttribute('src')
    await dialog.getByRole('button', { name: T.crop.confirm, exact: true }).click()
    await page.waitForFunction((old) => document.querySelector('.pl-cover-preview img')?.getAttribute('src') !== old, secondPreview)
    got = await inspect(page.locator('.pl-cover-preview img'))
    assert.ok(Math.abs(got.w / got.h - 16 / 9) < 0.01, `zoomed-out place cover ${got.w}×${got.h}`)
    assert.deepEqual([got.top, got.bottom], ['red', 'blue'], 'the file holds the whole photo')

    // ── Groups picture, round, keyboard ──
    await page.goto(server.base + '/groups', { waitUntil: 'networkidle' })
    await chatsPlus(page, 2)
    await page.locator('.gr-form input[type="file"]').setInputFiles(PORTRAIT)
    dialog = await cropDialog(page, T)
    assert.equal(await dialog.locator('.crop-frame__ring').count(), 1)
    await dialog.locator('.crop-frame').focus()
    for (let i = 0; i < 40; i++) await page.keyboard.press('Shift+ArrowDown')   // crop window down → bottom band
    await dialog.getByRole('button', { name: T.crop.confirm, exact: true }).click()
    got = await inspect(page.locator('.gr-form__cover-preview img'))
    assert.equal(got.w, got.h, `group picture ${got.w}×${got.h}`)
    assert.equal(got.bottom, 'blue', 'arrow keys move the crop')
    assert.equal(got.top, 'green')
    await page.locator('.gr-form input[type="file"]').setInputFiles(PORTRAIT)
    dialog = await cropDialog(page, T)
    out = await zoomOut(page, dialog)
    assert.ok(out.inside && out.centred && Math.abs(out.corner - 1) < 0.01, `group picture: the corners are on the circle (${out.corner})`)
    await page.screenshot({ path: path.join(OUT, `crop-group-out-${name}.png`) })
    const firstGroup = await page.locator('.gr-form__cover-preview img').getAttribute('src')
    await dialog.getByRole('button', { name: T.crop.confirm, exact: true }).click()
    await page.waitForFunction((old) => document.querySelector('.gr-form__cover-preview img')?.getAttribute('src') !== old, firstGroup)
    got = await inspect(page.locator('.gr-form__cover-preview img'), 0.12)
    assert.deepEqual([got.w === got.h, got.top, got.bottom], [true, 'red', 'blue'], 'the file holds the whole photo')
    result.group = `${got.w}×${got.h}`

    // ── Profile avatar, 1:1, uploaded file is the crop ──
    let uploaded = null
    await context.route('**/api/auth/avatar', async (route) => {
      uploaded = route.request().postDataBuffer()
      await route.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify({ ok: true, avatar_url: portraitUrl }) })
    })
    await page.goto(server.base + '/profile', { waitUntil: 'networkidle' })
    await page.locator('input[type="file"][accept=".jpg,.jpeg,.png"]').setInputFiles(PORTRAIT)
    dialog = await cropDialog(page, T, { shot: `crop-avatar-${name}.png` })
    assert.equal(await dialog.locator('.crop-frame__ring').count(), 1)
    await dialog.getByRole('button', { name: T.crop.confirm, exact: true }).click()
    got = await inspect(page.locator('.profile-avatar img'))
    assert.equal(got.w, got.h, `avatar ${got.w}×${got.h}`)
    assert.ok(got.w <= 640)
    await page.getByRole('button', { name: T.profile.avatar.save, exact: true }).first().click()
    await page.waitForTimeout(300)
    assert.ok(uploaded, 'avatar was not uploaded')
    const head = uploaded.toString('latin1')
    assert.ok(/filename="portrait-bands\.jpg"/.test(head) && /image\/jpeg/.test(head), 'upload is not the cropped JPEG')
    result.avatar = `${got.w}×${got.h}`
    // The preset avatars share the picker with Upload and must still save.
    let presetPut = 0
    await context.route('**/api/auth/avatar/preset', async (route) => {
      presetPut += 1
      await route.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify({ ok: true, avatar_url: '/avatars/fox.svg' }) })
    })
    await page.locator('.profile-avatar--button').click()
    await page.locator('.avatar-picker__item').first().click()
    await page.locator('.avatar-picker').waitFor({ state: 'detached' })
    assert.equal(presetPut, 1, 'preset avatar did not save')

    result.errors = errors.pageerrors.length + errors.consoleErrors.length
    if (result.errors) throw new Error([...errors.pageerrors, ...errors.consoleErrors].join(' | ').slice(0, 300))
  } catch (e) {
    failed = true
    result.verdict = "FAIL " + String(e.message).split("\n")[0]; if (process.env.DEBUG_STACK) console.error(e.stack)
    await page.screenshot({ path: path.join(OUT, `FAIL-${name}.png`) }).catch(() => {})
  }
  rows.push(result)
  await context.close()
}

const only = process.argv.find(a => a.startsWith('--only='))?.slice(7).split(',')
for (const lang of ['en', 'zh']) for (const width of [390, 1440]) {
  if (!only || only.includes(`${lang}@${width}`)) await scenario(lang, width)
}
await browser.close()
await server.stop()
printTable(rows, ['name', 'covers', 'rail', 'card', 'place', 'group', 'avatar', 'errors', 'verdict'])
if (!BEFORE) await fs.writeFile(path.join(OUT, 'report.json'), JSON.stringify(rows, null, 2) + '\n')
process.exit(failed ? 1 : 0)
