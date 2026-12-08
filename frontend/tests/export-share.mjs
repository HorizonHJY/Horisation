// Market export share UX check: PNG "Image ready" + PDF "PDF ready" result
// blocks, green Save / Share buttons, real PDF bytes (page count, A4 aspect,
// non-blank page 1 with the photo), the share-sheet branch (navigator.share
// mocked, 390) and the download branch (real download, 1440), en + zh, plus
// one dark-theme contrast pass. Mocked API, no backend, no account data.
// See README.md for how to run it. The real iOS share sheet cannot be driven
// headlessly; this covers everything up to the navigator.share call.
import fs from 'node:fs/promises'
import path from 'node:path'
import os from 'node:os'

const PW = process.env.PLAYWRIGHT_MODULE
const EXE = process.env.CHROME_PATH
if (!PW || !EXE) { console.error('Set PLAYWRIGHT_MODULE and CHROME_PATH (see tests/README.md)'); process.exit(2) }
const { chromium } = await import(PW)
const BASE = process.env.TEST_URL || 'http://127.0.0.1:5187'
const OUT = process.env.SHOT_DIR || path.join(os.tmpdir(), 'hz-export-share-shots')
const TMP = path.join(os.tmpdir(), 'hz-export-share-downloads')   // scratch for real downloads, kept out of SHOT_DIR
await fs.mkdir(OUT, { recursive: true })
await fs.mkdir(TMP, { recursive: true })

// Served over HTTP(S) through a route, like R2: the export appends ?export=1
// and html2canvas re-fetches it with CORS, which a data: URL cannot model.
const IMG = 'https://photos.test/lamp.svg'
const IMG_SVG = '<svg xmlns="http://www.w3.org/2000/svg" width="320" height="320"><rect width="320" height="320" fill="#d9c9a3"/><circle cx="160" cy="150" r="80" fill="#657b83"/></svg>'
const categories = [
  { slug: 'clothing', label: 'Clothing', label_zh: '衣服', icon: 'fa-tshirt' },
  { slug: 'furniture', label: 'Furniture', label_zh: '家具', icon: 'fa-couch' },
  { slug: 'kitchen', label: 'Kitchen', label_zh: '厨具', icon: 'fa-utensils' },
]
const listing = (id, over) => ({
  id, title: `Desk lamp 台灯 ${id}`, description: 'Warm light, works fine. 九成新。', price: 12, original_price: 30,
  category: 'furniture', condition: 'used_6m', status: 'active', seller_username: 'me', seller_display: 'Me 我',
  seller_avatar: null, images: [{ id: 1, url: IMG, order: 0 }], created_at: '2026-11-28T15:20:00Z', view_count: 1234,
  pickup_available: true, delivery_available: true, delivery_fee: 3, reserved_for: null, contact: 'WeChat: me_x', ...over,
})
const myListings = [
  listing('l1'),
  listing('l2', { status: 'paused', title: 'Rice cooker 电饭煲', delivery_fee: null, created_at: '2026-12-01T02:00:00Z' }),
  listing('l3', { status: 'reserved', reserved_for: 'ann', title: 'Winter coat', pickup_available: false }),
  listing('l4', { status: 'sold', title: 'Monitor 27"', delivery_available: false, created_at: '2026-10-05T18:00:00Z' }),
]
// The green button is Share where the browser can share files (390, mocked)
// and Download where it cannot (1440): see export-share-fix.mjs for the
// capability matrix itself.
const T = {
  en: { exportBtn: 'Export as image', create: 'Create image', imageReady: 'Image ready', saveShare: 'Save / Share image', downloadImage: 'Download image', again: 'Generate again',
        createPdf: 'Generate PDF', pdfReady: 'PDF ready', sharePdf: 'Share / Save PDF', downloadPdf: 'Download PDF', print: 'Print / Save as PDF', close: 'Close' },
  zh: { exportBtn: '导出为图片', create: '生成图片', imageReady: '图片已生成', saveShare: '保存 / 分享图片', downloadImage: '下载图片', again: '重新生成',
        createPdf: '生成 PDF', pdfReady: 'PDF 已生成', sharePdf: '分享 / 保存 PDF', downloadPdf: '下载 PDF', print: '打印 / 存储为 PDF', close: '关闭' },
}
const GREEN = 'rgb(30, 126, 60)'   // --success
const d0 = new Date()
const today = `${d0.getFullYear()}-${String(d0.getMonth() + 1).padStart(2, '0')}-${String(d0.getDate()).padStart(2, '0')}`

const browser = await chromium.launch({ headless: true, executablePath: EXE })
const checks = []
const problems = []
const fail = (ctx, msg) => problems.push(`${ctx}: ${msg}`)

function contrastOf(sel) {
  const lum = (r,g,b) => { const f = c => { c/=255; return c<=0.03928? c/12.92 : ((c+0.055)/1.055)**2.4 }; return 0.2126*f(r)+0.7152*f(g)+0.0722*f(b) }
  const parse = s => { const m = s.match(/rgba?\(([^)]+)\)/); if (!m) return null; const p = m[1].split(',').map(Number); return { r:p[0], g:p[1], b:p[2], a: p.length>3? p[3] : 1 } }
  const out = []
  for (const el of document.querySelectorAll(sel)) {
    if (!el.offsetParent) continue
    const fg = parse(getComputedStyle(el).color); if (!fg) continue
    let node = el, bg = null
    while (node && node !== document.documentElement) { const b = parse(getComputedStyle(node).backgroundColor); if (b && b.a > 0.9) { bg = b; break } node = node.parentElement }
    if (!bg) bg = { r:255, g:255, b:255 }
    const l1 = lum(fg.r,fg.g,fg.b), l2 = lum(bg.r,bg.g,bg.b)
    out.push({ text: (el.textContent||'').trim().slice(0,40), ratio: Math.round(((Math.max(l1,l2)+0.05)/(Math.min(l1,l2)+0.05))*100)/100 })
  }
  return out
}

// Pull the JPEG streams out of a PDF and measure how much of page 1 is not
// the sheet's cream background — a blank or grey-box render would fail here.
async function inspectPdf(page, buf) {
  const s = buf.toString('latin1')
  const pages = (s.match(/\/Type\s*\/Page[^s]/g) || []).length
  const jpegs = []
  let i = 0
  while ((i = buf.indexOf(Buffer.from([0xff, 0xd8, 0xff]), i)) !== -1) {
    const end = buf.indexOf(Buffer.from([0xff, 0xd9]), i)
    if (end === -1) break
    jpegs.push(buf.subarray(i, end + 2)); i = end + 2
  }
  const ink = await page.evaluate(async b64 => {
    const img = new Image(); img.src = 'data:image/jpeg;base64,' + b64
    await img.decode()
    const c = document.createElement('canvas'); c.width = img.width; c.height = img.height
    const ctx = c.getContext('2d'); ctx.drawImage(img, 0, 0)
    const d = ctx.getImageData(0, 0, c.width, c.height).data
    let dark = 0, photo = 0, n = 0
    for (let p = 0; p < d.length; p += 16) { n++; const r = d[p], g = d[p+1], b = d[p+2]
      if (r + g + b < 300) dark++                                   // text / rules
      if (Math.abs(r - 101) < 20 && Math.abs(g - 123) < 20 && Math.abs(b - 131) < 20) photo++ }  // the fixture photo's circle (#657b83)
    return { w: img.width, h: img.height, darkPct: Math.round(dark / n * 1000) / 10, photoPct: Math.round(photo / n * 1000) / 10 }
  }, jpegs[0].toString('base64'))
  return { bytes: buf.length, pages, jpegs: jpegs.length, page1: ink }
}

for (const lang of ['en', 'zh']) for (const width of [390, 1440]) {
  const ctx = `${lang}/${width}`
  const tt = T[lang]
  const mockShare = width === 390   // phones: exercise navigator.share; desktop: real download
  const context = await browser.newContext({ viewport: { width, height: width === 390 ? 844 : 900 }, acceptDownloads: true })
  const page = await context.newPage()
  const errors = []
  page.on('pageerror', e => errors.push('pageerror: ' + e.message))
  page.on('console', m => { if (m.type() === 'error') errors.push('console: ' + m.text()) })
  await page.addInitScript(({ l, mockShare }) => {
    localStorage.setItem('archbay.lang', l); localStorage.setItem('market_onboarding_seen', '1')
    localStorage.setItem('theme', 'light'); localStorage.setItem('archbay.nav', 'closed')
    if (mockShare) {
      window.__shares = []
      navigator.canShare = d => !!(d && d.files && d.files.length)
      navigator.share = async d => {
        const toB64 = f => new Promise(res => { const r = new FileReader(); r.onload = () => res(r.result.split(',')[1]); r.readAsDataURL(f) })
        const files = await Promise.all((d.files || []).map(async f => ({ name: f.name, type: f.type, size: f.size, b64: await toB64(f) })))
        window.__shares.push({ title: d.title, text: d.text, files })
        if (window.__abortNext) { window.__abortNext = false; throw new DOMException('cancelled', 'AbortError') }
      }
    } else {
      // macOS Chrome does expose navigator.share, and headless never resolves
      // it. Desktop case under test is a browser without file share.
      Object.defineProperty(navigator, 'share', { value: undefined, configurable: true })
      Object.defineProperty(navigator, 'canShare', { value: undefined, configurable: true })
    }
  }, { l: lang, mockShare })
  await page.route('**/socket.io/**', r => r.abort())
  // Models R2: cacheable, and the CORS header only comes back when the request
  // sent an Origin. A non-CORS <img> load would poison the cache for html2canvas.
  await page.route('https://photos.test/**', r => {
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
  const snap = async name => { await page.waitForTimeout(250); await page.screenshot({ path: `${OUT}/export-share-${name}-${lang}-${width}.png`, fullPage: true }) }
  const readyBlock = async (title) => {
    const block = page.locator('.modal-body .export-ready')
    await block.waitFor({ timeout: 60000 })
    const got = await block.locator('.export-ready__title').innerText()
    if (got.trim() !== title) fail(ctx, `ready title "${got}" != "${title}"`)
    const icon = await block.locator('.export-ready__icon').count()
    if (!icon) fail(ctx, 'ready block has no icon')
    return block
  }
  const greenButton = async (label) => {
    const btn = page.locator('.modal-footer .btn-success')
    if (await btn.count() !== 1) fail(ctx, `expected one green button, got ${await btn.count()}`)
    const text = (await btn.innerText()).trim()
    if (text !== label) fail(ctx, `green button "${text}" != "${label}"`)
    await page.mouse.move(1, 1); await page.waitForTimeout(300)   // off the hover state, past the .15s button transition
    const bg = await btn.evaluate(e => getComputedStyle(e).backgroundColor)
    if (bg !== GREEN) fail(ctx, `green button background ${bg} != ${GREEN}`)
    return btn
  }
  const contrast = async (name) => {
    const c = await page.evaluate(contrastOf, '.export-ready__title, .export-ready__hint, .modal-footer .btn, .modal-body .small')
    const low = c.filter(x => x.ratio < 4.5)
    if (low.length) fail(ctx, `${name} low contrast: ${JSON.stringify(low)}`)
    return { min: Math.min(...c.map(x => x.ratio)), n: c.length }
  }

  await page.goto(`${BASE}/market?tab=mylistings`)
  await page.locator('.market-mine-bar').waitFor()
  await page.getByRole('button', { name: tt.exportBtn }).click()
  await page.getByRole('dialog').waitFor()
  await page.evaluate(() => document.fonts.ready)

  // ── PNG ──────────────────────────────────────────────────────────────
  await page.getByRole('button', { name: tt.create }).click()
  await readyBlock(tt.imageReady)
  await page.locator('.modal-body img[src^="data:image/png"]').waitFor()
  const saveBtn = await greenButton(mockShare ? tt.saveShare : tt.downloadImage)
  const againBtn = page.getByRole('button', { name: tt.again })
  if (await againBtn.count() !== 1) fail(ctx, 'no Generate again button')
  const pngContrast = await contrast('png-ready')
  await snap('png-ready')

  let pngResult
  if (mockShare) {
    await saveBtn.click(); await page.waitForTimeout(400)
    const shares = await page.evaluate(() => window.__shares)
    const f = shares[0]?.files?.[0]
    if (!f || f.type !== 'image/png' || f.name !== `arch-bay-listings-${today}.png`) fail(ctx, `png share call wrong: ${JSON.stringify(shares)}`)
    pngResult = { via: 'share', file: f && { name: f.name, type: f.type, size: f.size } }
  } else {
    const [dl] = await Promise.all([page.waitForEvent('download', { timeout: 15000 }), saveBtn.click()])
    const fp = path.join(TMP, `${lang}-${width}-${dl.suggestedFilename()}`); await dl.saveAs(fp)
    const buf = await fs.readFile(fp)
    if (dl.suggestedFilename() !== `arch-bay-listings-${today}.png`) fail(ctx, `png filename ${dl.suggestedFilename()}`)
    if (buf.subarray(1, 4).toString() !== 'PNG') fail(ctx, 'png download is not a PNG')
    pngResult = { via: 'download', file: { name: dl.suggestedFilename(), size: buf.length } }
  }
  // Generate again returns to the preview and clears the result block.
  await againBtn.click()
  await page.getByRole('button', { name: tt.create }).waitFor()
  if (await page.locator('.export-ready').count()) fail(ctx, 'ready block still shown after Generate again')

  // ── PDF ──────────────────────────────────────────────────────────────
  await page.getByRole('button', { name: 'PDF', exact: true }).click()
  await page.locator('.pdf-print-portal .pdf-sheet').first().waitFor()
  const sheets = await page.locator('.pdf-print-portal .pdf-sheet').count()
  const printBefore = page.getByRole('button', { name: tt.print })
  if (await printBefore.count() !== 1 || !(await printBefore.evaluate(e => e.classList.contains('btn-outline-secondary')))) fail(ctx, 'print is not the secondary button before generation')
  await snap('pdf-before')
  await page.getByRole('button', { name: tt.createPdf }).click()
  await readyBlock(tt.pdfReady)
  const shareBtn = await greenButton(mockShare ? tt.sharePdf : tt.downloadPdf)
  const printAfter = page.getByRole('button', { name: tt.print })
  if (await printAfter.count() !== 1 || !(await printAfter.evaluate(e => e.classList.contains('btn-outline-secondary')))) fail(ctx, 'print is not kept as secondary after generation')
  const pdfContrast = await contrast('pdf-ready')
  await snap('pdf-ready')

  let pdfResult
  if (mockShare) {
    // 1. user cancels the sheet: no toast, no download
    await page.evaluate(() => { window.__abortNext = true })
    await shareBtn.click(); await page.waitForTimeout(500)
    const toasts = await page.locator('.app-toast').count()
    if (toasts) fail(ctx, `toast shown after AbortError (${toasts})`)
    // 2. share succeeds with one PDF file
    await shareBtn.click(); await page.waitForTimeout(500)
    // Two PDF share calls expected: the aborted one still reached navigator.share.
    const shares = await page.evaluate(() => window.__shares)
    const pdfShares = shares.filter(s => s.files.some(x => x.type === 'application/pdf'))
    const f = pdfShares.at(-1)?.files?.[0]
    if (pdfShares.length !== 2 || !f || f.name !== `arch-bay-listings-${today}.pdf`) fail(ctx, `pdf share call wrong: ${JSON.stringify(shares.map(s => s.files.map(x => [x.name, x.type, x.size])))}`)
    if (!f) { checks.push({ lang, width, fatal: 'no pdf share' }); await context.close(); continue }
    const buf = Buffer.from(f.b64, 'base64')
    if (buf.subarray(0, 5).toString() !== '%PDF-') fail(ctx, 'shared file is not a PDF')
    pdfResult = { via: 'share', file: { name: f.name, type: f.type }, ...(await inspectPdf(page, buf)) }
  } else {
    const [dl] = await Promise.all([page.waitForEvent('download', { timeout: 15000 }), shareBtn.click()])
    const fp = path.join(TMP, `${lang}-${width}-${dl.suggestedFilename()}`); await dl.saveAs(fp)
    const buf = await fs.readFile(fp)
    if (dl.suggestedFilename() !== `arch-bay-listings-${today}.pdf`) fail(ctx, `pdf filename ${dl.suggestedFilename()}`)
    if (buf.subarray(0, 5).toString() !== '%PDF-') fail(ctx, 'download is not a PDF')
    pdfResult = { via: 'download', file: { name: dl.suggestedFilename() }, ...(await inspectPdf(page, buf)) }
  }
  if (pdfResult.pages !== sheets) fail(ctx, `pdf has ${pdfResult.pages} pages, ${sheets} sheets`)
  if (pdfResult.page1.darkPct < 0.2 || pdfResult.page1.photoPct < 1) fail(ctx, `page 1 looks blank or lost its photo: ${JSON.stringify(pdfResult.page1)}`)
  if (Math.abs(pdfResult.page1.w / pdfResult.page1.h - 210 / 297) > 0.01) fail(ctx, `page 1 aspect ${pdfResult.page1.w}x${pdfResult.page1.h} is not A4`)

  // Dark theme once, phone, zh: the ready block must still read.
  let dark = null
  if (lang === 'zh' && width === 390) {
    await page.evaluate(() => { document.documentElement.setAttribute('data-theme', 'dark'); localStorage.setItem('theme', 'dark') })
    await page.waitForTimeout(200)
    dark = await contrast('pdf-ready-dark')
    await snap('pdf-ready-dark')
    await page.evaluate(() => { document.documentElement.setAttribute('data-theme', 'light') })
  }

  const noise = errors.filter(e => !/socket\.io|net::ERR_FAILED|Failed to load resource/.test(e))
  if (noise.length) fail(ctx, `console/page errors: ${noise.join(' | ')}`)
  checks.push({ lang, width, sheets, png: pngResult, pdf: pdfResult, contrast: { png: pngContrast, pdf: pdfContrast, dark }, errors: noise })
  await context.close()
}
await browser.close()
const report = { base: BASE, checks, problems }
await fs.writeFile(`${OUT}/export-share-checks.json`, JSON.stringify(report, null, 2))
console.log(JSON.stringify(report, null, 2))
if (problems.length) process.exitCode = 1
