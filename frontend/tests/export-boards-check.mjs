// Mocked browser check for Horizon's category-boards export button
// (Market title row, GET /api/market/admin/export-collection).
//
//   PLAYWRIGHT_MODULE=… CHROME_PATH=… node tests/export-boards-check.mjs
//
// Against the smoke-lib mocked API (Vite + fake socket.io, no Flask):
// - horizon with an EMPTY /api/market/my still sees the button on Browse at
//   390 and 1440 (the My Listings bar is not rendered, so the button cannot
//   live there), in en and zh;
// - clicking opens a range modal; All confirms with lang only;
// - week/month presets use Chicago today, custom inversion stays inline;
// - Escape restores opener focus and busy confirmation is disabled;
// - confirming requests /api/market/admin/export-collection?lang=<lang>,
//   a mocked ZIP comes back, a download named market-<date>.zip is saved
//   with the ZIP bytes, and the success toast shows;
// - a mocked 403 JSON body shows the translated error toast, no download;
// - a 200 whose body is not a ZIP shows the error toast, no download;
// - an admin (not horizon) never sees the button, nor the market Share beside it;
// - zero pageerror / console error throughout. Screenshots in SHOT_DIR.
import fs from 'node:fs/promises'
import os from 'node:os'
import path from 'node:path'
import {
  USER, VIEWPORTS, collectErrors, ensureServer, json, launchBrowser, loadPlaywright, mockApi, printTable, quietInit,
} from './smoke-lib.mjs'

const OUT = process.env.SHOT_DIR || path.join(os.tmpdir(), 'hz-export-boards-shots')
await fs.mkdir(OUT, { recursive: true })

const SHARE = { en: 'Share the whole market', zh: '分享整个集市' }
const T = {
  en: { btn: 'Export display boards', ok: 'Display boards downloaded.', fail: 'Could not export the display boards.',
        forbidden: 'Only Horizon can do that.', all: 'All', week: 'Past week', month: 'Past 30 days',
        custom: 'Custom', from: 'From', to: 'To', confirm: 'Download', invalid: 'Choose both dates; From must not be after To.' },
  zh: { btn: '导出陈列图', ok: '陈列图已下载。', fail: '无法导出陈列图。', forbidden: '只有 Horizon 可以执行此操作。', all: '全部', week: '过去一周', month: '过去 30 天',
        custom: '自定义', from: '从', to: '到', confirm: '下载', invalid: '请选择起止日期，开始日期不能晚于结束日期。' },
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

async function scenario({ lang, width, user = USER, exportRoute, expect, preset = 'all' }) {
  const name = `${expect}/${preset} ${lang}@${width}${user === USER ? '' : ' role=' + user.role}`
  const context = await browser.newContext({ viewport: VIEWPORTS[width], acceptDownloads: true, timezoneId: 'Asia/Tokyo' })
  await mockApi(context, { user })
  await context.route('**/api/market/my/funnel', json({ ok: true, funnels: {} }))
  // Horizon owns nothing: the My Listings bar never renders.
  await context.route('**/api/market/my', json({ ok: true, listings: [] }))
  await context.route('**/api/market/listings*', json({ ok: true, listings: LISTINGS, total: 2, has_more: false }))
  await context.route('**/api/market/categories', json({ ok: true, categories: [{ slug: 'furniture', label: 'Furniture', label_zh: '家具', icon: 'fa-couch', order: 1, active: true }] }))
  const requests = []
  let releaseExport
  const release = new Promise(resolve => { releaseExport = resolve })
  await context.route('**/api/market/admin/export-collection*', async (route) => {
    requests.push(route.request().url())
    await release
    await exportRoute(route)
  })
  const page = await context.newPage()
  const errors = collectErrors(page)
  await quietInit(page, lang)
  // Tokyo is on Dec 18, but Chicago is still on Dec 17.
  await page.clock.setFixedTime(new Date('2026-12-18T02:30:00Z'))
  const result = { name, visible: '', toast: '', download: '', requests: 0, errors: 0, verdict: 'PASS' }
  const bad = (why) => { result.verdict = 'FAIL ' + why; failed = true }
  try {
    await page.goto(server.base + '/market', { waitUntil: 'networkidle' })
    await page.locator('h1.page-title').waitFor()
    const btn = page.locator('[data-export-boards]')
    const n = await btn.count()
    result.visible = n ? 'yes' : 'no'
    // The whole-market Share sits beside it, for the same role.
    const share = page.locator('.page-head').getByRole('button', { name: SHARE[lang], exact: true })
    if (await share.count() !== (expect === 'hidden' ? 0 : 1)) bad('share button: wrong for this role')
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
    await page.screenshot({ path: path.join(OUT, `boards-${expect}-${preset}-${lang}-${width}.png`) })

    await btn.click()
    const dialog = page.getByRole('dialog')
    await dialog.waitFor()
    if (requests.length) bad('request before confirmation')
    if (!await dialog.getByRole('radio', { name: T[lang].all, exact: true }).isChecked()) bad('All not default')
    await page.keyboard.press('Escape')
    await dialog.waitFor({ state: 'hidden' })
    if (!await btn.evaluate(el => el === document.activeElement)) bad('opener focus not restored')
    await btn.click()
    await dialog.getByRole('radio', { name: T[lang][preset], exact: true }).check()
    if (preset === 'custom') {
      await dialog.getByLabel(T[lang].from, { exact: true }).fill('2026-12-18')
      await dialog.getByLabel(T[lang].to, { exact: true }).fill('2026-12-17')
      await dialog.getByRole('button', { name: T[lang].confirm, exact: true }).click()
      if ((await dialog.getByRole('alert').innerText()).trim() !== T[lang].invalid) bad('missing inline date error')
      if (requests.length) bad('invalid range requested export')
      await dialog.getByLabel(T[lang].from, { exact: true }).fill('2026-12-10')
    }
    const overflow = await dialog.evaluate(el => ({
      page: document.documentElement.scrollWidth > innerWidth,
      dialog: el.scrollWidth > el.clientWidth,
      root: document.getElementById('root')?.childElementCount || 0,
    }))
    if (overflow.page || overflow.dialog || !overflow.root) bad('modal overflow or empty root')
    await page.screenshot({ path: path.join(OUT, `boards-${expect}-${preset}-${lang}-${width}-modal.png`) })
    const downloadP = expect === 'download'
      ? page.waitForEvent('download', { timeout: 8000 })
      : page.waitForEvent('download', { timeout: 1500 }).catch(() => null)
    const confirm = dialog.getByRole('button', { name: T[lang].confirm, exact: true })
    await confirm.click()
    if (!await confirm.isDisabled()) bad('confirmation not disabled while busy')
    releaseExport()
    const toast = page.locator('.app-toast')
    await toast.waitFor({ timeout: 8000 })
    if (await dialog.count()) bad('modal obscures result toast')
    result.toast = (await toast.innerText()).trim()
    result.requests = requests.length
    if (requests.length !== 1) bad(`${requests.length} export requests`)
    else {
      const params = new URL(requests[0]).searchParams
      if (params.get('lang') !== lang) bad('lang param')
      if (preset === 'all') {
        if (params.size !== 1) bad('All should send lang only')
      } else {
        const first = { week: '2026-12-11', month: '2026-11-18', custom: '2026-12-10' }[preset]
        if (params.get('from') !== first || params.get('to') !== '2026-12-17') bad('incorrect range params')
      }
    }
    const dl = await downloadP
    if (expect === 'download') {
      if (!dl) { bad('no download'); return }
      result.download = dl.suggestedFilename()
      const file = await dl.path()
      const bytes = await fs.readFile(file)
      if (!bytes.equals(ZIP)) bad('downloaded bytes differ from the ZIP body')
      const params = new URL(requests[0]).searchParams
      const wantName = preset === 'all' ? 'market-2026-12-13.zip' : `market-${params.get('from')}_${params.get('to')}.zip`
      if (result.download !== wantName) bad(`filename ${result.download}`)
      if (result.toast !== T[lang].ok) bad(`toast "${result.toast}"`)
    } else {
      if (dl) bad('download happened on an error')
      const want = expect === 'forbidden' ? T[lang].forbidden : T[lang].fail
      if (result.toast !== want) bad(`toast "${result.toast}"`)
    }
    await page.screenshot({ path: path.join(OUT, `boards-${expect}-${preset}-${lang}-${width}-after.png`) })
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

const okZip = (route) => {
  const params = new URL(route.request().url()).searchParams
  const day = params.has('from') ? `${params.get('from')}_${params.get('to')}` : '2026-12-13'
  return route.fulfill({
    status: 200, contentType: 'application/zip', body: ZIP,
    headers: { 'Content-Type': 'application/zip', 'Content-Disposition': `attachment; filename="market-${day}.zip"` },
  })
}
const forbidden = json({ ok: false, code: 'HORIZON_REQUIRED', error: 'Horizon role required.' }, 403)
const notZip = json({ ok: true, surprise: true })      // 200 JSON where a ZIP was promised

try {
  for (const lang of ['en', 'zh']) {
    for (const width of [390, 1440]) {
      for (const preset of ['all', 'week', 'month', 'custom']) {
        await scenario({ lang, width, exportRoute: okZip, expect: 'download', preset })
      }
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
