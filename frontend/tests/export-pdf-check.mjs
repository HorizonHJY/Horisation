// Mocked browser check for the export dialog's two formats and for
// "Export selected" (Market -> My Listings).
//
//   PLAYWRIGHT_MODULE=… CHROME_PATH=… node tests/export-pdf-check.mjs
//
// Against the smoke-lib mocked API (Vite, no Flask), en + zh at 390 + 1440:
// - Export opens the dialog with PDF chosen, the active count named, and
//   nothing requested yet;
// - Create PDF requests /api/market/export-listings.pdf?lang=<lang> with no
//   ids; the ready view shows the server's file name, listings, pages, size;
// - 1440: Open PDF (a blob: link in a new tab) + a green Download that saves
//   the PDF bytes under the server's name; 390: the system share sheet gets
//   one application/pdf file, Open PDF sits beside it; a phone that cannot
//   share files gets Open PDF alone;
// - choosing Image is remembered for the next open and requests the PNG;
// - select mode: Export selected (n) counts only active picks, the dialog
//   says how many others are left out, the request carries ids=<active ids>;
// - a refused export (400 NO_ACTIVE_LISTINGS) shows its text in the dialog;
// - closing the dialog while the file is generating aborts the request;
// - no page overflow, zero pageerror / console error. Screenshots in SHOT_DIR.
import fs from 'node:fs/promises'
import os from 'node:os'
import path from 'node:path'
import {
  USER, VIEWPORTS, collectErrors, ensureServer, json, launchBrowser, loadPlaywright, mockApi, printTable, quietInit,
} from './smoke-lib.mjs'

const OUT = process.env.SHOT_DIR || path.join(os.tmpdir(), 'hz-export-pdf-shots')
await fs.mkdir(OUT, { recursive: true })

const T = {
  en: { open: 'Export as PDF or image', pdf: 'PDF document', image: 'Image', createPdf: 'Create PDF', createImg: 'Create image',
        count: '2 active listings will be in the PDF.', ready: 'PDF ready', openPdf: 'Open PDF', download: 'Download PDF',
        share: 'Share PDF', select: 'Select listings', all: 'Select all', exportSel: 'Export selected (2)',
        selCount: 'Only the 2 selected active listings will be in the PDF.', skipped: '2 other selected listings are not active and are left out.',
        refused: 'No active listings to export.', imgReady: 'Image ready' },
  zh: { open: '导出为 PDF 或图片', pdf: 'PDF 文档', image: '图片', createPdf: '生成 PDF', createImg: '生成图片',
        count: 'PDF 将包含 2 件在售商品。', ready: 'PDF 已生成', openPdf: '打开 PDF', download: '下载 PDF',
        share: '分享 PDF', select: null, all: '全选', exportSel: '导出所选 (2)',
        selCount: 'PDF 只包含选中的 2 件在售商品。', skipped: '另外选中的 2 件不是在售状态，不会导出。',
        refused: '没有可导出的在售商品。', imgReady: '图片已生成' },
}
const PDF = Buffer.from('%PDF-1.4\n1 0 obj<</Type/Catalog>>endobj\ntrailer<</Root 1 0 R>>\n%%EOF\n')
const PNG = Buffer.from('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==', 'base64')
const NAME = 'arch-bay-listings-2026-12-24.pdf'
const LISTINGS = ['active', 'active', 'paused', 'sold'].map((status, i) => ({
  id: `l${i + 1}`, title: `Lamp ${i + 1}`, price: 10 + i, category: 'furniture', status, seller_username: USER.username,
  seller_display: 'Horizon', images: [], created_at: `2026-12-0${i + 1}T00:00:00`, updated_at: `2026-12-0${i + 1}T00:00:00`,
  pickup_available: true, delivery_available: false, condition: 'new', description: '', view_count: 0,
}))

const { chromium } = await loadPlaywright()
const server = await ensureServer()
const browser = await launchBrowser(chromium)
const rows = []
let failed = false

async function scenario({ lang, width, share = width === 390 }) {
  const name = `${lang}@${width}${share ? ' share' : ''}`
  const context = await browser.newContext({ viewport: VIEWPORTS[width], acceptDownloads: true })
  await mockApi(context)
  await context.route('**/api/market/my', json({ ok: true, listings: LISTINGS }))
  await context.route('**/api/market/my/funnel', json({ ok: true, funnels: {} }))
  await context.route('**/api/market/listings*', json({ ok: true, listings: [], total: 0, has_more: false }))
  await context.route('**/api/market/categories', json({ ok: true, categories: [{ slug: 'furniture', label: 'Furniture', label_zh: '家具', icon: 'fa-couch', order: 1, active: true }] }))
  const requests = []
  let mode = 'ok'
  let hold = null
  const aborted = []
  context.on('requestfailed', r => { if (/export-(listings|card)/.test(r.url())) aborted.push(r.url()) })
  await context.route('**/api/market/export-listings.pdf*', async (route) => {
    requests.push(route.request().url())
    if (hold) await hold
    if (mode === 'refuse') return route.fulfill({ status: 400, contentType: 'application/json', body: JSON.stringify({ ok: false, code: 'NO_ACTIVE_LISTINGS', error: 'No active listings to export.' }) })
    const ids = new URL(route.request().url()).searchParams.get('ids')
    return route.fulfill({ status: 200, contentType: 'application/pdf', body: PDF, headers: {
      'Content-Disposition': `inline; filename="${NAME}"`, 'X-Export-Pages': '3', 'X-Export-Count': String(ids ? ids.split(',').length : 2),
    } }).catch(() => {})
  })
  await context.route('**/api/market/export-card.png*', async (route) => {
    requests.push(route.request().url())
    return route.fulfill({ status: 200, contentType: 'image/png', body: PNG, headers: { 'X-Export-Count': '2' } })
  })
  const page = await context.newPage()
  // A request held by a route never reports `requestfailed`, so the abort is
  // observed where it happens: on the signal the page passed to fetch.
  await page.addInitScript(() => {
    const real = window.fetch
    window.__exportAborts = 0
    window.fetch = (input, init) => {
      const url = typeof input === 'string' ? input : input?.url
      if (/export-(listings|card)/.test(url || '') && init?.signal) {
        init.signal.addEventListener('abort', () => { window.__exportAborts += 1 })
      }
      return real(input, init)
    }
  })
  const errors = collectErrors(page)
  await quietInit(page, lang)
  await page.addInitScript((share) => {
    window.__shares = []
    navigator.canShare = d => share && !!(d && d.files && d.files.length)
    navigator.share = async d => { window.__shares.push((d.files || []).map(f => ({ name: f.name, type: f.type, size: f.size }))) }
  }, share)
  const t = T[lang]
  const result = { name, dialog: '', ready: '', save: '', selected: '', errors: 0, verdict: 'PASS' }
  const bad = (why) => { result.verdict = (result.verdict === 'PASS' ? 'FAIL ' : result.verdict + '; ') + why; failed = true }
  const shot = (label) => page.screenshot({ path: path.join(OUT, `export-${label}-${lang}-${width}.png`) })
  const dialog = page.getByRole('dialog')
  const openExport = async () => {
    await page.locator('.market-mine-bar__actions button').last().click()
    await dialog.waitFor()
  }
  const close = async () => { await dialog.locator('.btn-close').click(); await dialog.waitFor({ state: 'hidden' }) }
  try {
    await page.goto(server.base + '/market?tab=mylistings', { waitUntil: 'networkidle' })
    await page.locator('.market-mine-bar').waitFor()
    const opener = page.locator('.market-mine-bar__actions button').last()
    if ((await opener.getAttribute('aria-label')) !== t.open) bad(`opener label "${await opener.getAttribute('aria-label')}"`)

    // 1. Dialog: PDF by default, count, nothing requested.
    await openExport()
    if (!await dialog.getByRole('radio', { name: new RegExp('^' + t.pdf) }).evaluate(el => el.getAttribute('aria-checked') === 'true')) bad('PDF not the default')
    const count = (await dialog.locator('[data-export-count]').innerText()).trim()
    if (count !== t.count) bad(`count "${count}"`)
    if (requests.length) bad('requested before Create')
    const over = await page.evaluate(() => document.documentElement.scrollWidth > innerWidth)
    if (over) bad('page overflows with the dialog open')
    result.dialog = 'pdf default'
    await shot('1-choose')

    // 2. Create PDF -> ready view.
    await dialog.getByRole('button', { name: t.createPdf, exact: true }).click()
    await dialog.locator('[data-export-rendered-pdf]').waitFor()
    const u = new URL(requests[0])
    if (u.pathname !== '/api/market/export-listings.pdf' || u.searchParams.get('lang') !== lang || u.searchParams.has('ids')) bad(`request ${requests[0]}`)
    const meta = (await dialog.locator('.export-file').innerText()).replace(/\s+/g, ' ')
    if (!meta.includes(NAME) || !/\b2\b/.test(meta) || !/\b3\b/.test(meta) || !/1 KB/.test(meta)) bad(`file summary "${meta}"`)
    if (!(await dialog.innerText()).includes(t.ready)) bad('no ready notice')
    const href = await dialog.locator('[data-export-open]').getAttribute('href')
    if (!href?.startsWith('blob:')) bad('Open PDF is not a blob link')
    const footer = await dialog.locator('.export-footer').evaluate(el => {
      const tops = [...el.children].map(c => Math.round(c.getBoundingClientRect().top))
      return { oneRow: new Set(tops).size === 1, fits: el.scrollWidth <= el.clientWidth + 1 }
    })
    if (!footer.oneRow || !footer.fits) bad('footer wraps or overflows')
    result.ready = meta
    await shot('2-pdf-ready')
    if (width === 390) {
      if (share) {
        await dialog.getByRole('button', { name: t.share, exact: true }).click()
        const shares = await page.evaluate(() => window.__shares)
        if (shares.length !== 1 || shares[0][0]?.type !== 'application/pdf' || shares[0][0]?.name !== NAME) bad(`share ${JSON.stringify(shares)}`)
        result.save = 'shared pdf'
      } else {
        if (await dialog.getByRole('button', { name: t.share, exact: true }).count()) bad('Share offered without file share')
        if (await dialog.getByRole('button', { name: t.download, exact: true }).count()) bad('Download offered on a phone')
        result.save = 'open only'
      }
    } else {
      const dl = page.waitForEvent('download', { timeout: 8000 })
      await dialog.getByRole('button', { name: t.download, exact: true }).click()
      const file = await dl
      const bytes = await fs.readFile(await file.path())
      if (file.suggestedFilename() !== NAME || !bytes.subarray(0, 5).equals(Buffer.from('%PDF-'))) bad(`download ${file.suggestedFilename()}`)
      result.save = 'downloaded ' + file.suggestedFilename()
    }
    await close()

    // 3. Image is remembered and still works.
    await openExport()
    await dialog.getByRole('radio', { name: new RegExp('^' + t.image) }).click()
    await close()
    await openExport()
    if (!await dialog.getByRole('radio', { name: new RegExp('^' + t.image) }).evaluate(el => el.getAttribute('aria-checked') === 'true')) bad('format not remembered')
    await dialog.getByRole('button', { name: t.createImg, exact: true }).click()
    await dialog.locator('[data-export-rendered]').waitFor()
    if (!new URL(requests.at(-1)).pathname.endsWith('/export-card.png')) bad('image did not request the PNG')
    await close()
    await page.evaluate(() => localStorage.setItem('archbay.export.format', 'pdf'))

    // 4. Export selected.
    await page.locator('.market-mine-bar__actions button').first().click()
    await page.getByRole('button', { name: t.all, exact: true }).click()
    const bulk = page.locator('.market-bulk-bar')
    const exportSel = bulk.getByRole('button', { name: t.exportSel, exact: true })
    if (!await exportSel.count()) bad(`bulk button: ${(await bulk.innerText()).replace(/\s+/g, ' ')}`)
    const bar = await bulk.evaluate(el => ({ fits: el.scrollWidth <= el.clientWidth + 1, right: el.getBoundingClientRect().right <= innerWidth + 1 }))
    if (!bar.fits || !bar.right) bad('bulk bar overflows')
    await shot('3-select-bar')
    await exportSel.click()
    await dialog.waitFor()
    const sel = (await dialog.locator('[data-export-count]').innerText()).replace(/\s+/g, ' ').trim()
    if (sel !== `${t.selCount} ${t.skipped}`) bad(`selected copy "${sel}"`)
    await shot('4-selected-dialog')
    await dialog.getByRole('button', { name: t.createPdf, exact: true }).click()
    await dialog.locator('[data-export-rendered-pdf]').waitFor()
    const ids = new URL(requests.at(-1)).searchParams.get('ids')
    if (ids !== 'l2,l1' && ids !== 'l1,l2') bad(`ids "${ids}"`)
    result.selected = `ids=${ids}`
    await close()

    // 5. A refusal is shown in the dialog.
    mode = 'refuse'
    await bulk.getByRole('button', { name: t.exportSel, exact: true }).click()
    await dialog.getByRole('button', { name: t.createPdf, exact: true }).click()
    const alert = (await dialog.getByRole('alert').innerText()).trim()
    if (alert !== t.refused) bad(`refusal "${alert}"`)
    await shot('5-refused')
    await close()

    // 6. Closing mid-generation aborts the request.
    mode = 'ok'
    let release
    hold = new Promise(r => { release = r })
    const before = requests.length
    await bulk.getByRole('button', { name: t.exportSel, exact: true }).click()
    await dialog.getByRole('button', { name: t.createPdf, exact: true }).click()
    await page.waitForFunction(() => true)
    for (let i = 0; i < 40 && requests.length === before; i++) await page.waitForTimeout(50)
    await dialog.locator('.btn-close').click()   // a real click: nothing may cover Close while it generates
    await dialog.waitFor({ state: 'hidden' })
    const aborts = await page.evaluate(() => window.__exportAborts)
    if (!aborts && !aborted.length) bad('close did not abort the request')
    release(); hold = null
  } catch (e) {
    bad(String(e.message || e).split('\n')[0])
    await shot('error').catch(() => {})
  } finally {
    result.errors = errors.pageerrors.length + errors.consoleErrors.length
    if (result.errors) { bad('console errors'); console.error(errors.pageerrors.concat(errors.consoleErrors).join('\n')) }
    rows.push(result)
    await context.close()
  }
}

for (const lang of ['en', 'zh']) {
  for (const width of [390, 1440]) await scenario({ lang, width })
  await scenario({ lang, width: 390, share: false })
}
await browser.close()
await server.stop?.()
printTable(rows, ['name', 'dialog', 'ready', 'save', 'selected', 'errors', 'verdict'])
process.exit(failed ? 1 : 0)
