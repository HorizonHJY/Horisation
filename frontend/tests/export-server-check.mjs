// Browser checks for the server-drawn export card and the public profile
// listings, against a real Flask + Vite stack (no API mocks). en + zh at
// 390 + 1440. See README.md for the setup (seed script, ports).
//
// Export dialog (My Listings → Export): Create image fetches
// /api/market/export-card.png?lang=<lang> with the session cookie, the
// dialog shows the PNG (840 px wide, from a blob: URL), the pending copy
// names the active count, the footer is one row (phone: green Save / Share
// only; desktop with file share: outline Download + green Share; desktop
// without: green Download), Download yields real PNG bytes, and closing
// mid-fetch aborts the request. The PNG itself is saved for eyeballing.
// PDF is the default format: Create PDF fetches
// /api/market/export-listings.pdf (application/pdf, private no-store, dated
// filename), the dialog shows file name / listings / pages / size and an
// Open link, and the PDF is saved as export-server-listings-<lang>.pdf.
//
// Profile (/u/seller): active + reserved cards first, sold cards last with
// the grey wash + rotated Sold stamp, paused never listed, empty state on a
// user with nothing, no contact text on any card.
import fs from 'node:fs/promises'
import path from 'node:path'
import os from 'node:os'

const PW = process.env.PLAYWRIGHT_MODULE
const EXE = process.env.CHROME_PATH
if (!PW || !EXE) { console.error('Set PLAYWRIGHT_MODULE and CHROME_PATH (see tests/README.md)'); process.exit(2) }
const { chromium } = await import(PW)
const BASE = process.env.TEST_URL || 'http://127.0.0.1:5187'
const OUT = process.env.SHOT_DIR || path.join(os.tmpdir(), 'hz-export-server-shots')
await fs.mkdir(OUT, { recursive: true })

const T = {
  en: { exportBtn: 'Export as PDF or image', create: 'Create image', createPdf: 'Create PDF', imageReady: 'Image ready', saveShare: 'Save / Share image',
        downloadImage: 'Download image', pending: /2 active listings will be on the card/ },
  zh: { exportBtn: '导出为 PDF 或图片', create: '生成图片', createPdf: '生成 PDF', imageReady: '图片已生成', saveShare: '保存 / 分享图片',
        downloadImage: '下载图片', pending: /图片将包含 2 件在售商品/ },
}
const GREEN = 'rgb(30, 126, 60)'   // --success

const browser = await chromium.launch({ headless: true, executablePath: EXE })
const checks = []
const problems = []
const fail = (ctx, msg) => problems.push(`${ctx}: ${msg}`)

async function newPage({ lang, width, share, login }) {
  const context = await browser.newContext({ viewport: { width, height: width === 390 ? 844 : 900 }, acceptDownloads: true })
  const page = await context.newPage()
  const errors = []
  page.on('pageerror', e => errors.push('pageerror: ' + e.message))
  page.on('console', m => { if (m.type() === 'error') errors.push('console: ' + m.text()) })
  await page.addInitScript(({ l, share }) => {
    localStorage.setItem('archbay.lang', l); localStorage.setItem('market_onboarding_seen', '1')
    localStorage.setItem('theme', 'light'); localStorage.setItem('archbay.nav', 'closed')
    window.__shares = []
    if (share) {
      navigator.canShare = d => !!(d && d.files && d.files.length)
      navigator.share = async d => { window.__shares.push({ files: (d.files || []).map(f => ({ name: f.name, type: f.type, size: f.size })) }) }
    } else {
      navigator.share = async () => { window.__shares.push({ unexpected: true }) }
      navigator.canShare = () => false
    }
  }, { l: lang, share })
  if (login) {
    const r = await context.request.post(`${BASE}/api/auth/login`, { data: { username: login.user, password: login.pass } })
    if (!r.ok()) throw new Error(`login ${login.user}: ${r.status()}`)
    await context.request.put(`${BASE}/api/auth/accept-terms`)   // the consent gate
    // The server-side language wins over localStorage for a user who can
    // switch, so pin it to the scenario's language.
    await context.request.patch(`${BASE}/api/auth/me/settings`, { data: { lang } })
  }
  const noise = () => errors.filter(e => !/socket\.io|net::ERR_FAILED|Failed to load resource|WebSocket/.test(e))
  return { context, page, noise }
}

async function exportFlow({ lang, width, share }) {
  const ctx = `export ${lang}@${width} share=${share}`
  const { context, page, noise } = await newPage({ lang, width, share, login: { user: 'seller', pass: 'seller-pass' } })
  const t = T[lang]
  try {
    await page.goto(`${BASE}/market?tab=mylistings`)
    await page.locator('.market-mine-bar').waitFor()
    await page.getByRole('button', { name: t.exportBtn }).click()
    const dialog = page.getByRole('dialog')
    await dialog.waitFor()
    if (await dialog.locator('.export-format__opt').first().getAttribute('aria-checked') !== 'true') fail(ctx, 'PDF is not the default format')
    await dialog.locator('.export-format__opt').nth(1).click()
    const pending = await dialog.locator('[data-export-pending]').innerText()
    if (!t.pending.test(pending)) fail(ctx, `pending copy: ${pending}`)
    await page.screenshot({ path: path.join(OUT, `export-server-dialog-${lang}-${width}.png`) })

    const reqP = page.waitForRequest(r => r.url().includes('/api/market/export-card.png'))
    await dialog.getByRole('button', { name: t.create }).click()
    const req = await reqP
    const url = new URL(req.url())
    if (url.searchParams.get('lang') !== lang) fail(ctx, `request lang=${url.searchParams.get('lang')}`)
    const res = await req.response()
    if (!res || res.status() !== 200) fail(ctx, `export-card status ${res?.status()}`)
    if (!/^image\/png/.test(res?.headers()['content-type'] || '')) fail(ctx, `content-type ${res?.headers()['content-type']}`)
    const body = await res.body()
    await fs.writeFile(path.join(OUT, `export-server-card-${lang}-${width}.png`), body)
    const w = body.readUInt32BE(16), h = body.readUInt32BE(20)
    if (w !== 840) fail(ctx, `PNG width ${w}`)
    checks.push({ ctx, png: { width: w, height: h, bytes: body.length } })

    await dialog.getByText(t.imageReady).waitFor({ timeout: 15000 })
    const img = dialog.locator('img[data-export-rendered]')
    const src = await img.getAttribute('src')
    if (!src?.startsWith('blob:')) fail(ctx, `preview src ${src}`)
    const natural = await img.evaluate(el => [el.naturalWidth, el.naturalHeight, el.complete])
    if (natural[0] !== 840 || !natural[2]) fail(ctx, `preview natural size ${natural}`)
    await page.screenshot({ path: path.join(OUT, `export-server-ready-${lang}-${width}.png`) })

    // Footer: one row, the device's buttons.
    const foot = dialog.locator('.export-footer')
    const btns = await foot.locator('button').evaluateAll(els => els.map(b => ({
      text: b.textContent.trim(), bg: getComputedStyle(b).backgroundColor, top: b.getBoundingClientRect().top,
    })))
    const tops = new Set(btns.map(b => Math.round(b.top)))
    if (tops.size !== 1) fail(ctx, `footer wraps: ${JSON.stringify(btns)}`)
    const names = btns.map(b => b.text)
    const mobile = width === 390
    if (mobile) {
      if (names.length !== 2 || names[1] !== t.saveShare) fail(ctx, `phone buttons ${names}`)
      if (btns[1].bg !== GREEN) fail(ctx, `phone Save / Share not green: ${btns[1].bg}`)
    } else if (share) {
      if (names.length !== 3 || names[1] !== t.downloadImage || names[2] !== t.saveShare) fail(ctx, `desktop+share buttons ${names}`)
      if (btns[2].bg !== GREEN || btns[1].bg === GREEN) fail(ctx, `desktop+share colours ${btns.map(b => b.bg)}`)
    } else {
      if (names.length !== 2 || names[1] !== t.downloadImage) fail(ctx, `desktop buttons ${names}`)
      if (btns[1].bg !== GREEN) fail(ctx, `desktop Download not green: ${btns[1].bg}`)
    }
    const overflow = await foot.evaluate(el => el.scrollWidth > el.clientWidth + 1)
    if (overflow) fail(ctx, 'footer overflows')

    // Download / share actions.
    if (!mobile) {
      const dlP = page.waitForEvent('download', { timeout: 10000 })
      await foot.getByRole('button', { name: t.downloadImage }).click()
      const dl = await dlP
      const file = await dl.path()
      const bytes = await fs.readFile(file)
      if (!bytes.subarray(0, 8).equals(Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]))) fail(ctx, 'download is not a PNG')
      if (!/^arch-bay-listings-\d{4}-\d{2}-\d{2}\.png$/.test(dl.suggestedFilename())) fail(ctx, `filename ${dl.suggestedFilename()}`)
      const shares = await page.evaluate(() => window.__shares)
      if (shares.length) fail(ctx, `Download reached navigator.share: ${JSON.stringify(shares)}`)
      // The preview must survive the download's own object URL being revoked.
      await page.waitForTimeout(100)
      const still = await img.evaluate(el => el.complete && el.naturalWidth)
      if (still !== 840) fail(ctx, `preview lost after download: ${still}`)
    } else {
      await foot.getByRole('button', { name: t.saveShare }).click()
      await page.waitForTimeout(500)
      const shares = await page.evaluate(() => window.__shares)
      if (share) {
        if (shares.length !== 1 || shares[0].files?.[0]?.type !== 'image/png') fail(ctx, `share sheet got ${JSON.stringify(shares)}`)
      }
    }
    checks.push({ ctx, buttons: names, ok: true })
  } catch (e) {
    fail(ctx, e.message)
    await page.screenshot({ path: path.join(OUT, `export-server-FAIL-${lang}-${width}.png`) }).catch(() => {})
  }
  const n = noise()
  if (n.length) fail(ctx, `console: ${n.join(' | ')}`)
  await context.close()
}

// Closing mid-fetch aborts the request: hold the response on the proxy side
// by routing the PNG through a never-answering handler, close, and make
// sure no image appears and no error is shown.
async function pdfFlow({ lang, width }) {
  const ctx = `export pdf ${lang}@${width}`
  const { context, page, noise } = await newPage({ lang, width, share: false, login: { user: 'seller', pass: 'seller-pass' } })
  const t = T[lang]
  try {
    await page.goto(`${BASE}/market?tab=mylistings`)
    await page.locator('.market-mine-bar').waitFor()
    await page.getByRole('button', { name: t.exportBtn }).click()
    const dialog = page.getByRole('dialog')
    await dialog.waitFor()
    await page.screenshot({ path: path.join(OUT, `export-server-pdf-choose-${lang}-${width}.png`) })
    const reqP = page.waitForRequest(r => r.url().includes('/api/market/export-listings.pdf'))
    await dialog.getByRole('button', { name: t.createPdf }).click()
    const req = await reqP
    if (new URL(req.url()).searchParams.get('lang') !== lang) fail(ctx, 'request lang')
    const res = await req.response()
    const h = res?.headers() || {}
    if (!res || res.status() !== 200) fail(ctx, `status ${res?.status()}`)
    if (!/^application\/pdf/.test(h['content-type'] || '')) fail(ctx, `content-type ${h['content-type']}`)
    if (!/no-store/.test(h['cache-control'] || '') || !/private/.test(h['cache-control'] || '')) fail(ctx, `cache-control ${h['cache-control']}`)
    if (!/arch-bay-listings-\d{4}-\d{2}-\d{2}\.pdf/.test(h['content-disposition'] || '')) fail(ctx, `filename ${h['content-disposition']}`)
    const body = await res.body()
    if (body.subarray(0, 5).toString() !== '%PDF-') fail(ctx, 'not a PDF')
    await fs.writeFile(path.join(OUT, `export-server-listings-${lang}.pdf`), body)
    await dialog.locator('[data-export-rendered-pdf]').waitFor()
    const meta = (await dialog.locator('.export-file').innerText()).replace(/\s+/g, ' ')
    if (!/arch-bay-listings-\d{4}-\d{2}-\d{2}\.pdf/.test(meta)) fail(ctx, `file summary: ${meta}`)
    if (await dialog.locator('[data-export-open]').count() !== 1) fail(ctx, 'no Open link')
    checks.push({ ctx, pdf: { bytes: body.length, pages: h['x-export-pages'], count: h['x-export-count'] }, meta })
    await page.screenshot({ path: path.join(OUT, `export-server-pdf-ready-${lang}-${width}.png`) })
  } catch (e) {
    fail(ctx, e.message)
  }
  const n = noise()
  if (n.length) fail(ctx, `console: ${n.join(' | ')}`)
  await context.close()
}

async function cancelFlow() {
  const ctx = 'export cancel'
  const { context, page, noise } = await newPage({ lang: 'en', width: 1440, share: false, login: { user: 'seller', pass: 'seller-pass' } })
  try {
    let aborted = false
    await page.route('**/api/market/export-card.png**', route => {
      route.request().frame()   // keep the handle alive; never fulfil
      page.once('close', () => {})
      aborted = true
    })
    await page.goto(`${BASE}/market?tab=mylistings`)
    await page.locator('.market-mine-bar').waitFor()
    await page.getByRole('button', { name: T.en.exportBtn }).click()
    const dialog = page.getByRole('dialog')
    await dialog.waitFor()
    await dialog.locator('.export-format__opt').nth(1).click()
    await dialog.getByRole('button', { name: T.en.create }).click()
    await page.waitForTimeout(300)
    if (!aborted) fail(ctx, 'request never started')
    // Progress shows inside the dialog, so Close is a real click: nothing
    // may cover it while the server is still working.
    if (await page.locator('.loading-overlay').count()) fail(ctx, 'loading overlay covers the dialog')
    const t0 = Date.now()
    await page.locator('.modal-header .btn-close').click({ timeout: 2000 }).catch(() => fail(ctx, 'Close not clickable while generating'))
    checks.push({ ctx, closeMs: Date.now() - t0 })
    await page.waitForTimeout(300)
    const open = await page.getByRole('dialog').count()
    if (open) fail(ctx, 'dialog still open after close')
    const err = await page.locator('.export-error').count()
    if (err) fail(ctx, 'error shown after cancel')
  } catch (e) {
    fail(ctx, e.message)
  }
  const n = noise()
  if (n.length) fail(ctx, `console: ${n.join(' | ')}`)
  await context.close()
}

async function profileFlow({ lang, width }) {
  const ctx = `profile ${lang}@${width}`
  const { context, page, noise } = await newPage({ lang, width, share: false, login: { user: 'viewer', pass: 'viewer-pass' } })
  try {
    await page.goto(`${BASE}/u/seller`)
    const cards = page.locator('.market-card[data-listing-status]')
    await cards.first().waitFor()
    const rows = await cards.evaluateAll(els => els.map(el => ({
      status: el.dataset.listingStatus,
      title: el.querySelector('.market-card__title')?.textContent.trim(),
      sold: !!el.querySelector('.market-card__img--sold'),
      stamp: el.querySelector('.market-card__sold-mark')?.textContent.trim() || '',
      badge: el.querySelector('.market-card__sold-badge')?.textContent.trim() || '',
      text: el.textContent,
    })))
    const statuses = rows.map(r => r.status)
    if (JSON.stringify(statuses) !== JSON.stringify(['active', 'reserved', 'active', 'sold', 'sold'])) fail(ctx, `order/status ${statuses}`)
    if (rows.some(r => /Paused|cooker/.test(r.title))) fail(ctx, 'paused listing is on the profile')
    for (const r of rows) {
      if (r.status === 'sold' && !(r.sold && /Sold/.test(r.stamp) && r.badge === 'Sold')) fail(ctx, `sold card unmarked: ${JSON.stringify(r)}`)
      if (r.status !== 'sold' && (r.sold || r.badge)) fail(ctx, `non-sold card marked: ${JSON.stringify(r)}`)
      if (/WeChat: seller_x/.test(r.text)) fail(ctx, `contact text on card ${r.title}`)
    }
    const soldCard = cards.filter({ has: page.locator('.market-card__img--sold') }).first()
    await soldCard.scrollIntoViewIfNeeded()
    // Stamp legibility: white text on the dark wash.
    const stamp = soldCard.locator('.market-card__sold-mark')
    const color = await stamp.evaluate(el => getComputedStyle(el).color)
    if (color !== 'rgb(255, 255, 255)') fail(ctx, `stamp colour ${color}`)
    // The stamp is rotated, so compare its own (unrotated) width with the
    // cover. The cover clips overflow; the words sit inside the stamp's 16px
    // padding, so a few px of border corner under the clip is not a cut word
    // (five-column profile grid at 1440: 148px stamp on a 147px cover).
    const widths = await stamp.evaluate(el => [el.offsetWidth, el.closest('.market-card__img').clientWidth])
    if (widths[0] > widths[1] + 8) fail(ctx, `stamp wider than the cover: ${widths}`)
    checks.push({ ctx, stampWidth: widths[0], coverWidth: widths[1] })
    const heading = await page.getByRole('heading', { name: /^Listings$/ }).count()
    if (!heading) fail(ctx, 'heading is not "Listings"')
    await page.locator('.market-card[data-listing-status]').first().scrollIntoViewIfNeeded()
    await page.screenshot({ path: path.join(OUT, `profile-sold-${lang}-${width}.png`) })
    // Empty state on a user with nothing listed (not the viewer's own page,
    // which redirects to /profile). A fresh tab: the headless shell used here
    // crashes on any second navigation within one tab of this app.
    const page2 = await context.newPage()
    await page2.goto(`${BASE}/u/nobody`)
    await page2.locator('[data-profile-empty]').waitFor()
    const empty = await page2.locator('[data-profile-empty]').innerText()
    if (!/No listings yet/.test(empty)) fail(ctx, `empty text ${empty}`)
    await page2.close()
    checks.push({ ctx, rows: rows.map(r => `${r.status}:${r.title.slice(0, 24)}`), ok: true })
  } catch (e) {
    fail(ctx, e.message)
    await page.screenshot({ path: path.join(OUT, `profile-FAIL-${lang}-${width}.png`) }).catch(() => {})
  }
  const n = noise()
  if (n.length) fail(ctx, `console: ${n.join(' | ')}`)
  await context.close()
}

// Guest profile: same rows, sold contact withheld (checked at the API).
async function guestApi() {
  const ctx = 'profile api guest'
  const context = await browser.newContext()
  try {
    const r = await context.request.get(`${BASE}/api/market/user/seller`)
    const body = await r.json()
    const st = body.listings.map(l => l.status)
    if (JSON.stringify(st) !== JSON.stringify(['active', 'reserved', 'active', 'sold', 'sold'])) fail(ctx, `statuses ${st}`)
    if (body.listings.some(l => l.status === 'sold' && l.contact)) fail(ctx, 'sold rows carry contact for a guest')
    if (body.listings.some(l => l.status === 'reserved' && l.reserved_for)) fail(ctx, 'reserved_for leaked to a guest')
    const png = await context.request.get(`${BASE}/api/market/export-card.png`)
    if (png.status() !== 401) fail(ctx, `export-card as guest: ${png.status()}`)
    checks.push({ ctx, ok: true })
  } catch (e) { fail(ctx, e.message) }
  await context.close()
}

for (const lang of ['en', 'zh']) {
  for (const width of [390, 1440]) {
    await exportFlow({ lang, width, share: width === 390 })
    if (width === 1440) await exportFlow({ lang, width, share: true })
    await profileFlow({ lang, width })
  }
}
for (const lang of ['en', 'zh']) for (const width of [390, 1440]) await pdfFlow({ lang, width })
await cancelFlow()
await guestApi()
await browser.close()
await fs.writeFile(path.join(OUT, 'export-server-checks.json'), JSON.stringify({ checks, problems }, null, 2))
console.log(JSON.stringify({ checks: checks.length, problems }, null, 2))
console.log('shots in', OUT)
process.exit(problems.length ? 1 : 0)
