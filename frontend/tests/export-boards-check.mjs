// Mocked browser check for Horizon's category-boards export button
// (Market title row, GET /api/market/admin/export-collection).
//
//   PLAYWRIGHT_MODULE=… CHROME_PATH=… node tests/export-boards-check.mjs
//
// Against the smoke-lib mocked API (Vite + fake socket.io, no Flask):
// - horizon with an EMPTY /api/market/my still sees the button on Browse at
//   390 and 1440 (the My Listings bar is not rendered, so the button cannot
//   live there), in en and zh;
// - clicking it requests /api/market/admin/export-collection?lang=<lang>,
//   a mocked ZIP comes back, a download named market-<date>.zip is saved
//   with the ZIP bytes, and the success toast shows;
// - a mocked 403 JSON body shows the translated error toast, no download;
// - a 200 whose body is not a ZIP shows the error toast, no download;
// - an admin (not horizon) never sees the button;
// - zero pageerror / console error throughout. Screenshots in SHOT_DIR.
import fs from 'node:fs/promises'
import os from 'node:os'
import path from 'node:path'
import {
  USER, VIEWPORTS, collectErrors, ensureServer, json, launchBrowser, loadPlaywright, mockApi, printTable, quietInit,
} from './smoke-lib.mjs'

const OUT = process.env.SHOT_DIR || path.join(os.tmpdir(), 'hz-export-boards-shots')
await fs.mkdir(OUT, { recursive: true })

const T = {
  en: { btn: 'Export display boards', ok: 'Display boards downloaded.', fail: 'Could not export the display boards.',
        forbidden: 'Only Horizon can do that.' },
  zh: { btn: '导出陈列图', ok: '陈列图已下载。', fail: '无法导出陈列图。', forbidden: '只有 Horizon 可以执行此操作。' },
}
// A real (empty) ZIP: local header-less archive = just the end-of-central-directory record.
const ZIP = Buffer.from('504b0506000000000000000000000000000000000000', 'hex')
const LISTINGS = [1, 2].map(i => ({
  id: `l${i}`, title: `Lamp ${i}`, price: 10 + i, category: 'furniture', status: 'active', seller_username: 'mia',
  seller_display: 'Mia', images: [], created_at: '2026-12-01T00:00:00', updated_at: '2026-12-01T00:00:00',
  pickup_available: true, delivery_available: false, condition: 'new', description: '',
}))

const { chromium } = await loadPlaywright()
const server = await ensureServer()
const browser = await launchBrowser(chromium)
const rows = []
let failed = false

async function scenario({ lang, width, user = USER, exportRoute, expect }) {
  const name = `${expect} ${lang}@${width}${user === USER ? '' : ' role=' + user.role}`
  const context = await browser.newContext({ viewport: VIEWPORTS[width], acceptDownloads: true })
  await mockApi(context, { user })
  // Horizon owns nothing: the My Listings bar never renders.
  await context.route('**/api/market/my', json({ ok: true, listings: [] }))
  await context.route('**/api/market/listings*', json({ ok: true, listings: LISTINGS, total: 2, has_more: false }))
  await context.route('**/api/market/categories', json({ ok: true, categories: [{ slug: 'furniture', label: 'Furniture', label_zh: '家具', icon: 'fa-couch', order: 1, active: true }] }))
  const requests = []
  await context.route('**/api/market/admin/export-collection*', (route) => {
    requests.push(route.request().url())
    exportRoute(route)
  })
  const page = await context.newPage()
  const errors = collectErrors(page)
  await quietInit(page, lang)
  const result = { name, visible: '', toast: '', download: '', requests: 0, errors: 0, verdict: 'PASS' }
  const bad = (why) => { result.verdict = 'FAIL ' + why; failed = true }
  try {
    await page.goto(server.base + '/market', { waitUntil: 'networkidle' })
    await page.locator('h1.page-title').waitFor()
    const btn = page.locator('[data-export-boards]')
    const n = await btn.count()
    result.visible = n ? 'yes' : 'no'
    if (expect === 'hidden') {
      if (n) bad('button visible to non-horizon')
      if (await page.locator('.market-mine-bar').count()) bad('mine bar rendered with no own listings')
      return
    }
    if (!n) { bad('button missing'); return }
    if (await page.locator('.market-mine-bar').count()) bad('mine bar rendered with no own listings')
    const text = (await btn.innerText()).trim()
    if (text !== T[lang].btn) bad(`label "${text}"`)
    // The title row must stay one line at 390: the button and the title share a top.
    const [titleBox, btnBox] = await Promise.all([page.locator('h1.page-title').boundingBox(), btn.boundingBox()])
    if (btnBox.x + btnBox.width > VIEWPORTS[width].width) bad('button overflows the viewport')
    await page.screenshot({ path: path.join(OUT, `boards-${expect}-${lang}-${width}.png`) })

    const downloadP = expect === 'download'
      ? page.waitForEvent('download', { timeout: 5000 })
      : page.waitForEvent('download', { timeout: 1500 }).catch(() => null)
    await btn.click()
    const toast = page.locator('.app-toast')
    await toast.waitFor({ timeout: 8000 })
    result.toast = (await toast.innerText()).trim()
    result.requests = requests.length
    if (requests.length !== 1) bad(`${requests.length} export requests`)
    else if (new URL(requests[0]).searchParams.get('lang') !== lang) bad('lang param')
    const dl = await downloadP
    if (expect === 'download') {
      if (!dl) { bad('no download'); return }
      result.download = dl.suggestedFilename()
      const file = await dl.path()
      const bytes = await fs.readFile(file)
      if (!bytes.equals(ZIP)) bad('downloaded bytes differ from the ZIP body')
      if (!/^market-\d{4}-\d{2}-\d{2}\.zip$/.test(result.download)) bad(`filename ${result.download}`)
      if (result.toast !== T[lang].ok) bad(`toast "${result.toast}"`)
    } else {
      if (dl) bad('download happened on an error')
      const want = expect === 'forbidden' ? T[lang].forbidden : T[lang].fail
      if (result.toast !== want) bad(`toast "${result.toast}"`)
    }
    await page.screenshot({ path: path.join(OUT, `boards-${expect}-${lang}-${width}-after.png`) })
    // Button is enabled again once the job is over.
    if (await btn.isDisabled()) bad('button still disabled')
    void titleBox
  } catch (e) {
    bad(e.message.split('\n')[0])
  } finally {
    result.errors = errors.pageerrors.length + errors.consoleErrors.length
    if (result.errors) { bad('page/console errors'); console.error(errors.pageerrors, errors.consoleErrors) }
    rows.push(result)
    await context.close()
  }
}

const okZip = (route) => route.fulfill({
  status: 200, contentType: 'application/zip', body: ZIP,
  headers: { 'Content-Type': 'application/zip', 'Content-Disposition': 'attachment; filename="market-2026-12-13.zip"' },
})
const forbidden = json({ ok: false, code: 'HORIZON_REQUIRED', error: 'Horizon role required.' }, 403)
const notZip = json({ ok: true, surprise: true })      // 200 JSON where a ZIP was promised

try {
  for (const lang of ['en', 'zh']) {
    for (const width of [390, 1440]) {
      await scenario({ lang, width, exportRoute: okZip, expect: 'download' })
    }
  }
  await scenario({ lang: 'en', width: 1440, exportRoute: forbidden, expect: 'forbidden' })
  await scenario({ lang: 'zh', width: 390, exportRoute: notZip, expect: 'notzip' })
  await scenario({ lang: 'en', width: 1440, exportRoute: okZip, expect: 'hidden',
                   user: { ...USER, username: 'boss', role: 'admin', role_info: { name: 'admin', permissions: ['admin'] } } })
} finally {
  await browser.close()
  await server.stop()
}
printTable(rows, ['name', 'visible', 'requests', 'download', 'toast', 'errors', 'verdict'])
console.log('shots:', OUT)
process.exit(failed ? 1 : 0)
