// Export fix checks: (1) the share/download button matrix driven by
// navigator.canShare — forced false (desktop without file share: green
// Download only) and forced true (phone: green Share + outline Download) at
// 390 and 1440, en + zh, with the explicit Download buttons proven to use a
// plain download and never the share sheet; (2) a stalled document.fonts.load
// must not freeze the loading overlay (best-effort font wait, image still
// produced); (3) a genuinely stuck html2canvas (image request never answers,
// dev-only shrunk limits) ends in the "took too long" toast with the overlay
// cleared; (4) closing the dialog mid-generation cancels silently and releases
// the overlay at once. Mocked API, no backend, no account data. See README.md.
import fs from 'node:fs/promises'
import path from 'node:path'
import os from 'node:os'

const PW = process.env.PLAYWRIGHT_MODULE
const EXE = process.env.CHROME_PATH
if (!PW || !EXE) { console.error('Set PLAYWRIGHT_MODULE and CHROME_PATH (see tests/README.md)'); process.exit(2) }
const { chromium } = await import(PW)
const BASE = process.env.TEST_URL || 'http://127.0.0.1:5187'
const OUT = process.env.SHOT_DIR || path.join(os.tmpdir(), 'hz-export-fix-shots')
const TMP = path.join(os.tmpdir(), 'hz-export-fix-downloads')
await fs.mkdir(OUT, { recursive: true })
await fs.mkdir(TMP, { recursive: true })

const IMG = 'https://photos.test/lamp.svg'
const IMG_SVG = '<svg xmlns="http://www.w3.org/2000/svg" width="320" height="320"><rect width="320" height="320" fill="#d9c9a3"/><circle cx="160" cy="150" r="80" fill="#657b83"/></svg>'
const categories = [
  { slug: 'clothing', label: 'Clothing', label_zh: '衣服', icon: 'fa-tshirt' },
  { slug: 'furniture', label: 'Furniture', label_zh: '家具', icon: 'fa-couch' },
]
const listing = (id, over) => ({
  id, title: `Desk lamp 台灯 ${id}`, description: 'Warm light, works fine. 九成新。', price: 12, original_price: 30,
  category: 'furniture', condition: 'used_6m', status: 'active', seller_username: 'me', seller_display: 'Me 我',
  seller_avatar: null, images: [{ id: 1, url: IMG, order: 0 }], created_at: '2026-11-28T15:20:00Z', view_count: 1234,
  pickup_available: true, delivery_available: true, delivery_fee: 3, reserved_for: null, contact: 'WeChat: me_x', ...over,
})
const myListings = [listing('l1'), listing('l2', { status: 'sold', title: 'Monitor 27"' })]
const T = {
  en: { exportBtn: 'Export as image', create: 'Create image', imageReady: 'Image ready', saveShare: 'Save / Share image', downloadImage: 'Download image',
        again: 'Generate again', createPdf: 'Generate PDF', pdfReady: 'PDF ready', sharePdf: 'Share / Save PDF', downloadPdf: 'Download PDF',
        print: 'Print / Save as PDF', close: 'Close', timedOut: 'Export took too long and was stopped. Check your connection and try again.' },
  zh: { exportBtn: '导出为图片', create: '生成图片', imageReady: '图片已生成', saveShare: '保存 / 分享图片', downloadImage: '下载图片',
        again: '重新生成', createPdf: '生成 PDF', pdfReady: 'PDF 已生成', sharePdf: '分享 / 保存 PDF', downloadPdf: '下载 PDF',
        print: '打印 / 存储为 PDF', close: '关闭', timedOut: '导出耗时过长，已停止。请检查网络后重试。' },
}
const GREEN = 'rgb(30, 126, 60)'
const d0 = new Date()
const today = `${d0.getFullYear()}-${String(d0.getMonth() + 1).padStart(2, '0')}-${String(d0.getDate()).padStart(2, '0')}`

const browser = await chromium.launch({ headless: true, executablePath: EXE })
const checks = []
const problems = []
const fail = (ctx, msg) => problems.push(`${ctx}: ${msg}`)

/* One page per scenario: lang, viewport, whether navigator.canShare says yes
   to files, plus optional init hooks (font stall, limit override) and an
   optional image-route override (stall the photo so html2canvas hangs). */
async function openExport({ lang, width, share, init, stallImages }) {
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
      navigator.share = async d => {
        window.__shares.push({ title: d.title, files: (d.files || []).map(f => ({ name: f.name, type: f.type, size: f.size })) })
      }
    } else {
      // A desktop browser without file share: share exists but canShare says no,
      // which is the macOS Chrome / Firefox shape. Both must lead to Download.
      navigator.share = async () => { window.__shares.push({ unexpected: true }) }
      navigator.canShare = () => false
    }
  }, { l: lang, share })
  if (init) await page.addInitScript(init)
  await page.route('**/socket.io/**', r => r.abort())
  await page.route('https://photos.test/**', r => {
    if (stallImages) return   // never answers: html2canvas sits on it until imageTimeout
    const origin = r.request().headers()['origin']
    const headers = { 'cache-control': 'public, max-age=3600', vary: 'Origin' }
    if (origin) headers['access-control-allow-origin'] = origin
    return r.fulfill({ status: 200, contentType: 'image/svg+xml', headers, body: IMG_SVG })
  })
  await page.route('**/api/**', async route => {
    const p = new URL(route.request().url()).pathname
    let body = { ok: true }
    if (p === '/api/auth/check-session') body = { ok: true, logged_in: true, user: { username: 'me', display_name: 'Me 我', role: 'horizon', lang, role_info: { permissions: ['admin'] } } }
    else if (p === '/api/market/categories') body = { ok: true, categories }
    else if (p === '/api/market/listings') body = { ok: true, listings: [], has_more: false, total: 0 }
    else if (p === '/api/market/my') body = { ok: true, listings: myListings }
    else if (p === '/api/market/my/funnel') body = { ok: true, funnels: {} }
    else if (p === '/api/market/deals/pending') body = { ok: true, deals: [] }
    else if (p === '/api/friends/list') body = { ok: true, friends: [] }
    else if (p === '/api/market/wanted') body = { ok: true, items: [] }
    else if (p === '/api/market/meetups/mine') body = { ok: true, meetups: [] }
    await route.fulfill({ json: body })
  })
  await page.goto(`${BASE}/market?tab=mylistings`)
  await page.locator('.market-mine-bar').waitFor()
  await page.getByRole('button', { name: T[lang].exportBtn }).click()
  await page.getByRole('dialog').waitFor()
  if (!stallImages) await page.evaluate(() => document.fonts.ready)
  const noise = () => errors.filter(e => !/socket\.io|net::ERR_FAILED|Failed to load resource/.test(e))
  return { context, page, noise }
}

const footerButtons = page => page.locator('.modal-footer .btn').evaluateAll(els =>
  els.map(e => ({ text: e.textContent.trim(), green: e.classList.contains('btn-success'), outline: e.classList.contains('btn-outline-secondary'), disabled: e.disabled })))

async function expectButtons(ctx, page, { green, outlines, absent }) {
  const btns = await footerButtons(page)
  const greens = btns.filter(b => b.green)
  if (greens.length !== 1 || greens[0].text !== green) fail(ctx, `green button ${JSON.stringify(greens)} != "${green}"`)
  for (const o of outlines) {
    const b = btns.find(x => x.text === o)
    if (!b) fail(ctx, `missing button "${o}" in ${JSON.stringify(btns.map(x => x.text))}`)
    else if (!b.outline || b.green) fail(ctx, `"${o}" should be an outline button`)
  }
  for (const a of absent) if (btns.some(x => x.text === a)) fail(ctx, `"${a}" should not be shown`)
  await page.mouse.move(1, 1); await page.waitForTimeout(300)
  const bg = await page.locator('.modal-footer .btn-success').evaluate(e => getComputedStyle(e).backgroundColor)
  if (bg !== GREEN) fail(ctx, `green background ${bg}`)
  return btns.map(b => `${b.green ? '[green] ' : b.outline ? '[outline] ' : ''}${b.text}`)
}

async function download(ctx, page, btn, name, magic) {
  const before = await page.evaluate(() => window.__shares.length)
  const [dl] = await Promise.all([page.waitForEvent('download', { timeout: 15000 }), btn.click()])
  const fp = path.join(TMP, `${ctx.replace(/\W+/g, '_')}-${dl.suggestedFilename()}`); await dl.saveAs(fp)
  const buf = await fs.readFile(fp)
  if (dl.suggestedFilename() !== name) fail(ctx, `download name ${dl.suggestedFilename()} != ${name}`)
  if (!magic(buf)) fail(ctx, `download ${name} has wrong bytes`)
  const after = await page.evaluate(() => window.__shares.length)
  if (after !== before) fail(ctx, 'Download button reached navigator.share')
  return { name: dl.suggestedFilename(), bytes: buf.length }
}

const isPng = b => b.subarray(1, 4).toString() === 'PNG'
const isPdf = b => b.subarray(0, 5).toString() === '%PDF-'
const snap = (page, name) => page.waitForTimeout(250).then(() => page.screenshot({ path: `${OUT}/export-fix-${name}.png`, fullPage: true }))

// ── 1. Capability matrix ─────────────────────────────────────────────────
for (const lang of ['en', 'zh']) for (const width of [390, 1440]) for (const share of [false, true]) {
  const tag = `${lang}-${width}-${share ? 'share' : 'noshare'}`
  const ctx = `matrix ${tag}`
  const tt = T[lang]
  const { context, page, noise } = await openExport({ lang, width, share })
  const out = { lang, width, share }

  await page.getByRole('button', { name: tt.create }).click()
  await page.locator('.modal-body .export-ready').waitFor({ timeout: 60000 })
  await page.locator('.modal-body img[src^="data:image/png"]').waitFor()
  out.pngButtons = await expectButtons(ctx, page, share
    ? { green: tt.saveShare, outlines: [tt.downloadImage, tt.again], absent: [] }
    : { green: tt.downloadImage, outlines: [tt.again], absent: [tt.saveShare] })
  out.pngHint = (await page.locator('.export-ready__hint').innerText()).trim()
  await snap(page, `png-ready-${tag}`)
  out.pngDownload = await download(ctx, page, page.getByRole('button', { name: tt.downloadImage }), `arch-bay-listings-${today}.png`, isPng)
  if (share) {
    await page.getByRole('button', { name: tt.saveShare }).click(); await page.waitForTimeout(400)
    const s = await page.evaluate(() => window.__shares)
    if (s.length !== 1 || s[0].files?.[0]?.type !== 'image/png') fail(ctx, `png share call wrong: ${JSON.stringify(s)}`)
    out.pngShare = s[0]?.files?.[0]
  }

  await page.getByRole('button', { name: 'PDF', exact: true }).click()
  await page.locator('.pdf-print-portal .pdf-sheet').first().waitFor()
  await page.getByRole('button', { name: tt.createPdf }).click()
  await page.locator('.modal-body .export-ready').waitFor({ timeout: 60000 })
  out.pdfButtons = await expectButtons(ctx, page, share
    ? { green: tt.sharePdf, outlines: [tt.downloadPdf, tt.again, tt.print], absent: [] }
    : { green: tt.downloadPdf, outlines: [tt.again, tt.print], absent: [tt.sharePdf] })
  out.pdfHint = (await page.locator('.export-ready__hint').innerText()).trim()
  await snap(page, `pdf-ready-${tag}`)
  out.pdfDownload = await download(ctx, page, page.getByRole('button', { name: tt.downloadPdf }), `arch-bay-listings-${today}.pdf`, isPdf)
  if (share) {
    await page.getByRole('button', { name: tt.sharePdf }).click(); await page.waitForTimeout(400)
    const s = await page.evaluate(() => window.__shares)
    if (s.length !== 2 || s[1].files?.[0]?.type !== 'application/pdf') fail(ctx, `pdf share call wrong: ${JSON.stringify(s)}`)
    out.pdfShare = s[1]?.files?.[0]
  }
  if (await page.evaluate(() => window.__shares.some(s => s.unexpected))) fail(ctx, 'navigator.share was called although canShare is false')
  out.errors = noise()
  if (out.errors.length) fail(ctx, `console/page errors: ${out.errors.join(' | ')}`)
  checks.push(out)
  await context.close()
}

// Raster scale: the PNG export box is 420 css px wide → 630 px at 1.5×, 840 at 2×.
{
  const ctx = 'scale'
  const scaleCheck = { }
  for (const width of [390, 1440]) {
    const { context, page } = await openExport({ lang: 'en', width, share: false })
    await page.getByRole('button', { name: T.en.create }).click()
    const img = page.locator('.modal-body img[src^="data:image/png"]')
    await img.waitFor({ timeout: 60000 })
    const w = await img.evaluate(i => new Promise(res => { if (i.complete) res(i.naturalWidth); else i.onload = () => res(i.naturalWidth) }))
    scaleCheck[width] = w
    await context.close()
  }
  if (scaleCheck[390] !== 630) fail(ctx, `390 PNG is ${scaleCheck[390]}px wide, expected 630 (1.5×)`)
  if (scaleCheck[1440] !== 840) fail(ctx, `1440 PNG is ${scaleCheck[1440]}px wide, expected 840 (2×)`)
  checks.push({ scale: scaleCheck })
}

const overlayGone = page => page.locator('.loading-overlay').waitFor({ state: 'detached', timeout: 10000 })
const stallFonts = () => {
  // Google Fonts never answers: fonts.load() hangs for good.
  const fs = document.fonts
  if (fs) Object.defineProperty(fs, 'load', { value: () => new Promise(() => {}), configurable: true })
}

// ── 2. Stalled fonts: best-effort wait, overlay clears, image produced ───
for (const width of [390, 1440]) {
  const ctx = `fonts-stall ${width}`
  const { context, page, noise } = await openExport({ lang: 'zh', width, share: width === 390, init: stallFonts })
  const stalled = await page.evaluate(async () => { const p = document.fonts.load('16px x'); const r = await Promise.race([p.then(() => 'resolved'), new Promise(res => setTimeout(() => res('pending'), 200))]); return r })
  if (stalled !== 'pending') fail(ctx, 'fonts.load stub did not stall')
  const t0 = Date.now()
  await page.getByRole('button', { name: T.zh.create }).click()
  await page.locator('.loading-overlay').waitFor({ timeout: 3000 })
  await overlayGone(page)
  const ms = Date.now() - t0
  const ready = await page.locator('.modal-body .export-ready').count()
  const toasts = await page.locator('.app-toast').allInnerTexts()
  if (ms > 4500) fail(ctx, `overlay stayed ${ms}ms with fonts stalled`)
  if (ms < 2300) fail(ctx, `overlay cleared after ${ms}ms: the 2.5s font budget was not waited for`)
  if (!ready) fail(ctx, 'no image after the font wait gave up')
  if (toasts.length) fail(ctx, `unexpected toast with stalled fonts: ${toasts.join(' | ')}`)
  await snap(page, `fonts-stall-cleared-zh-${width}`)
  const errs = noise()
  if (errs.length) fail(ctx, `console/page errors: ${errs.join(' | ')}`)
  checks.push({ scenario: 'fonts-stall', width, overlayMs: ms, imageReady: !!ready, toasts, errors: errs })
  await context.close()
}

// ── 3. Stuck html2canvas → timeout toast, overlay cleared, dialog usable ─
// The photo request never answers, so html2canvas waits on imageTimeout
// (5 s). Dev-only shrunk limits make the per-sheet (a) and total (b) limits
// fire first; production keeps 30 s / 90 s.
for (const [name, limits] of [['sheet', { sheet: 1500, total: 60000 }], ['total', { sheet: 60000, total: 2000 }]]) {
  for (const [lang, width] of [['en', 1440], ['zh', 390]]) {
    const ctx = `timeout-${name} ${lang}/${width}`
    const tt = T[lang]
    const { context, page, noise } = await openExport({
      lang, width, share: width === 390, stallImages: true,
      init: `window.__exportLimits = ${JSON.stringify({ fonts: 300, decode: 300, ...limits })}`,
    })
    const t0 = Date.now()
    await page.getByRole('button', { name: tt.create }).click()
    await page.locator('.loading-overlay').waitFor({ timeout: 3000 })
    await overlayGone(page)
    const ms = Date.now() - t0
    const toast = page.locator('.app-toast')
    await toast.waitFor({ timeout: 2000 }).catch(() => {})
    const toasts = await toast.allInnerTexts()
    if (ms > 4500) fail(ctx, `overlay stayed ${ms}ms`)
    if (!toasts.some(x => x.includes(tt.timedOut))) fail(ctx, `no timeout toast, got ${JSON.stringify(toasts)}`)
    if (await page.locator('.modal-body .export-ready').count()) fail(ctx, 'ready block shown after a timeout')
    const create = page.getByRole('button', { name: tt.create })
    if (await create.count() !== 1 || await create.isDisabled()) fail(ctx, 'Create image button not back after timeout')
    if (await page.locator('.modal-header .btn-close').isDisabled()) fail(ctx, 'close button disabled after timeout')
    await snap(page, `timeout-${name}-${lang}-${width}`)
    const errs = noise()
    if (errs.length) fail(ctx, `console/page errors: ${errs.join(' | ')}`)
    checks.push({ scenario: `timeout-${name}`, lang, width, overlayMs: ms, toasts, errors: errs })
    await context.close()
  }
}

// ── 4. Close mid-generation cancels silently and releases the overlay ────
// The overlay is a full-screen layer above the dialog, so a pointer cannot
// reach the close button while it shows; the close handler is dispatched
// directly (what a navigation/unmount or any future in-overlay cancel does).
// Fonts are stalled so the job would otherwise take 2.5 s more.
{
  const ctx = 'cancel'
  const { context, page, noise } = await openExport({ lang: 'en', width: 390, share: true, init: stallFonts })
  const closeBtn = page.locator('.modal-header .btn-close')
  if (await closeBtn.isDisabled()) fail(ctx, 'close button disabled before generation')
  await page.getByRole('button', { name: T.en.create }).click()
  await page.locator('.loading-overlay').waitFor({ timeout: 3000 })
  const disabledDuring = await closeBtn.isDisabled()
  if (disabledDuring) fail(ctx, 'close button disabled during generation')
  const reachable = await closeBtn.click({ timeout: 700, trial: true }).then(() => true).catch(() => false)
  const t0 = Date.now()
  await closeBtn.dispatchEvent('click')
  await page.getByRole('dialog').waitFor({ state: 'detached', timeout: 2000 }).catch(() => fail(ctx, 'dialog did not close'))
  await overlayGone(page)
  const ms = Date.now() - t0
  if (ms > 1200) fail(ctx, `overlay lingered ${ms}ms after close (should release at once, not after the font wait)`)
  await page.waitForTimeout(3500)   // past the stalled job's own completion
  const toasts = await page.locator('.app-toast').allInnerTexts()
  if (toasts.length) fail(ctx, `toast after cancelled export: ${toasts.join(' | ')}`)
  await snap(page, `cancelled-en-390`)
  const errs = noise()
  if (errs.length) fail(ctx, `console/page errors: ${errs.join(' | ')}`)
  checks.push({ scenario: 'cancel', closeDisabledDuring: disabledDuring, closeClickableThroughOverlay: reachable, overlayReleaseMs: ms, toasts, errors: errs })
  await context.close()
}

await browser.close()
const report = { base: BASE, checks, problems }
await fs.writeFile(`${OUT}/export-fix-checks.json`, JSON.stringify(report, null, 2))
console.log(JSON.stringify(report, null, 2))
if (problems.length) process.exitCode = 1
