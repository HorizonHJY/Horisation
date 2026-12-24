// Portrait-photo display + upload crop check: 390/1440 × en/zh.
//
//   frames  Home shelf and Market cards are 4:5; a portrait photo fills
//           (object-fit: cover), a landscape one is shown whole over a blurred
//           copy of itself (FramedPhoto)
//   crop    Places cover, Groups cover (16:9) and the Profile avatar (1:1) open
//           the shared crop dialog; the confirmed file has the frame's aspect,
//           dragging changes which part is kept, Escape keeps nothing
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
  HERE, REPO, USER, VIEWPORTS, collectErrors, ensureServer, json, launchBrowser, loadPlaywright,
  mockApi, printTable, quietInit,
} from './smoke-lib.mjs'

const OUT = process.env.SHOT_DIR || path.join(REPO, 'Doc/fix-shots/20261223-landscape-fit')
await fs.mkdir(OUT, { recursive: true })
const PORTRAIT = path.join(HERE, 'fixtures/portrait-bands.png')   // 600×900: red / green / blue bands
const portraitUrl = 'data:image/png;base64,' + (await fs.readFile(PORTRAIT)).toString('base64')
const landscapeUrl = 'data:image/png;base64,' + (await fs.readFile(path.join(HERE, 'fixtures/landscape-bands.png'))).toString('base64')   // 900×600
const DICT = { en, zh }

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

/** Natural size and the colour band at the centre of an <img>. */
const inspect = (locator) => locator.evaluate(async (img) => {
  if (!img.complete) await new Promise(r => { img.onload = r; img.onerror = r })
  const c = document.createElement('canvas')
  c.width = img.naturalWidth; c.height = img.naturalHeight
  const ctx = c.getContext('2d'); ctx.drawImage(img, 0, 0)
  const [r, g, b] = ctx.getImageData(c.width >> 1, c.height >> 1, 1, 1).data
  return { w: img.naturalWidth, h: img.naturalHeight, mid: r > g && r > b ? 'red' : g > b ? 'green' : 'blue' }
})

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

async function scenario(lang, width) {
  const T = DICT[lang]
  const name = `${lang}@${width}`
  const context = await browser.newContext({ viewport: VIEWPORTS[width] })
  await mockApi(context, { user: { ...USER, lang } })
  await context.route('**/api/market/my', json({ ok: true, listings: [] }))
  await context.route('**/api/market/listings*', json({ ok: true, listings: LISTINGS, total: 3, has_more: false }))
  await context.route('**/api/market/categories', json({ ok: true, categories: CATEGORIES }))
  await context.route('**/api/market/rail*', json({ ok: true, items: LISTINGS }))
  await context.route('**/api/places/categories', json({ ok: true, categories: [{ slug: 'restaurant' }], cuisines: [{ slug: 'chinese' }] }))
  await context.route('**/api/places', json({ ok: true, categories: [{ slug: 'restaurant' }], cuisines: [{ slug: 'chinese' }], places: [] }))
  if (process.env.BOOTSTRAP_CSS) {
    const css = await fs.readFile(process.env.BOOTSTRAP_CSS, 'utf8')
    await context.route(/^https:\/\/(cdn\.jsdelivr\.net|cdnjs\.cloudflare\.com)\//, r => r.fulfill({ status: 200, body: '' }))
    await context.route('https://cdn.jsdelivr.net/npm/bootstrap@*/dist/css/bootstrap.min.css', r => r.fulfill({ status: 200, contentType: 'text/css', body: css }))
  }
  const page = await context.newPage()
  const errors = collectErrors(page)
  await quietInit(page, lang)
  const result = { name, rail: '', card: '', place: '', group: '', avatar: '', errors: 0, verdict: 'PASS' }
  try {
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
    await page.locator('.market-rail__thumb img.framed-photo--fit').waitFor()
    const rail = await ratio('.market-rail__thumb')
    assert.ok(Math.abs(rail.ratio - 0.8) < 0.01, `rail frame ratio ${rail.ratio}`)
    assert.equal(rail.fit, 'cover')
    result.rail = rail.ratio.toFixed(3)
    assert.deepEqual(await framed('.market-rail__thumb'), EXPECT_FRAMED, 'rail: portrait fills, landscape is whole')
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
    await dialog.getByRole('button', { name: T.crop.confirm, exact: true }).click()
    got = await inspect(page.locator('.pl-cover-preview img'))
    assert.equal(got.mid, 'red', 'dragging down keeps the top of the photo')
    result.place = `${got.w}×${got.h}`

    // ── Groups cover, 16:9, keyboard ──
    await page.goto(server.base + '/groups', { waitUntil: 'networkidle' })
    await page.locator('.radio-inputs .radio').last().click()
    await page.locator('.gr-form input[type="file"]').setInputFiles(PORTRAIT)
    dialog = await cropDialog(page, T)
    await dialog.locator('.crop-frame').focus()
    for (let i = 0; i < 40; i++) await page.keyboard.press('Shift+ArrowDown')   // crop window down → bottom band
    await dialog.getByRole('button', { name: T.crop.confirm, exact: true }).click()
    got = await inspect(page.locator('.gr-form__cover-preview img'))
    assert.ok(Math.abs(got.w / got.h - 16 / 9) < 0.01, `group cover ${got.w}×${got.h}`)
    assert.equal(got.mid, 'blue', 'arrow keys move the crop')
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
printTable(rows, ['name', 'rail', 'card', 'place', 'group', 'avatar', 'errors', 'verdict'])
await fs.writeFile(path.join(OUT, 'report.json'), JSON.stringify(rows, null, 2) + '\n')
process.exit(failed ? 1 : 0)
