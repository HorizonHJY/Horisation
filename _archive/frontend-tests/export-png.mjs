// Market export, PNG-only. Checks, en + zh at 390 + 1440, with
// navigator.canShare forced false and true: (1) the dialog has no PNG/PDF
// toggle and no PDF or Regenerate button; (2) the card lists only active
// listings, shows the seller's public profile link under "Arch Bay", carries
// no seller name / view count / dates, shows a +N badge on a listing with
// more than one photo, and uses the agreed delivery wording; (3) the raster
// is 2× (840px for the 420px card) on every device; (4) the footer is one
// row: phones get only the green Save / Share, a desktop that can share files
// gets outline Download + green Save / Share, a desktop that cannot gets a
// green Download; (5) Download produces PNG bytes and never reaches
// navigator.share, Save / Share on a phone reaches it exactly once with a PNG;
// (6) the page toast renders inline under the tab bar, inside the content
// box; (7) a stalled fonts.load still yields an image, a stuck html2canvas
// (dev-only shrunk limits) ends in an in-dialog error with the overlay
// cleared, and closing mid-generation cancels silently. Mocked API, no
// backend, no account data. See README.md.
import fs from 'node:fs/promises'
import path from 'node:path'
import os from 'node:os'

const PW = process.env.PLAYWRIGHT_MODULE
const EXE = process.env.CHROME_PATH
if (!PW || !EXE) { console.error('Set PLAYWRIGHT_MODULE and CHROME_PATH (see tests/README.md)'); process.exit(2) }
const { chromium } = await import(PW)
const BASE = process.env.TEST_URL || 'http://127.0.0.1:5187'
const OUT = process.env.SHOT_DIR || path.join(os.tmpdir(), 'hz-export-png-shots')
const TMP = path.join(os.tmpdir(), 'hz-export-png-downloads')
await fs.mkdir(OUT, { recursive: true })
await fs.mkdir(TMP, { recursive: true })

// Served over HTTP through a route, like R2: the export appends ?export=1 and
// html2canvas re-fetches it with CORS, which a data: URL cannot model.
const IMG = 'https://photos.test/lamp.svg'
const IMG2 = 'https://photos.test/lamp-side.svg'
const IMG_SVG = '<svg xmlns="http://www.w3.org/2000/svg" width="320" height="200"><rect width="320" height="200" fill="#d9c9a3"/><circle cx="160" cy="100" r="70" fill="#657b83"/></svg>'
const categories = [
  { slug: 'clothing', label: 'Clothing', label_zh: '衣服', icon: 'fa-tshirt' },
  { slug: 'furniture', label: 'Furniture', label_zh: '家具', icon: 'fa-couch' },
]
const listing = (id, over) => ({
  id, title: `Desk lamp 台灯 ${id}`, description: 'Warm light, works fine. 九成新。', price: 12, original_price: 30,
  category: 'furniture', condition: 'used_6m', status: 'active', seller_username: 'me', seller_display: 'SellerNameShouldNotShow',
  seller_avatar: null, images: [{ id: 1, url: IMG, order: 0 }], created_at: '2026-11-28T15:20:00Z', view_count: 987654,
  pickup_available: true, delivery_available: true, delivery_fee: 3, reserved_for: null, contact: 'WeChat: me_x', ...over,
})
const myListings = [
  listing('l1', { images: [{ id: 1, url: IMG, order: 0 }, { id: 2, url: IMG2, order: 1 }] }),          // active, 2 photos, pickup + paid delivery
  listing('l2', { status: 'sold', title: 'SoldMonitorHidden' }),
  listing('l3', { status: 'paused', title: 'PausedCookerHidden' }),
  listing('l4', { status: 'reserved', reserved_for: 'ann', title: 'ReservedCoatHidden' }),
  listing('l5', { title: 'Bookshelf 书架', pickup_available: false, delivery_fee: null, condition: 'new', original_price: null }),  // active, free delivery only
]
const T = {
  en: { exportBtn: 'Export as image', create: 'Create image', imageReady: 'Image ready', saveShare: 'Save / Share image', downloadImage: 'Download image',
        again: 'Generate again', close: 'Close', share: 'Share my page', linkCopied: 'Link copied — paste it anywhere.',
        pickupFee: 'Pickup · Delivery', free: 'Free delivery', hintShare: 'Tap the green button', hintDownload: 'Click the green button',
        timedOut: 'Export took too long and was stopped. Check your connection and try again.' },
  zh: { exportBtn: '导出为图片', create: '生成图片', imageReady: '图片已生成', saveShare: '保存 / 分享图片', downloadImage: '下载图片',
        again: '重新生成', close: '关闭', share: '分享我的主页', linkCopied: '链接已复制，可以粘贴分享。',
        pickupFee: '可自提 · 配送费', free: '可免费配送', hintShare: '点击绿色按钮即可保存到相册或分享', hintDownload: '点击绿色按钮即可下载图片',
        timedOut: '导出耗时过长，已停止。请检查网络后重试。' },
}
const GREEN = 'rgb(30, 126, 60)'   // --success
const d0 = new Date()
const today = `${d0.getFullYear()}-${String(d0.getMonth() + 1).padStart(2, '0')}-${String(d0.getDate()).padStart(2, '0')}`

const browser = await chromium.launch({ headless: true, executablePath: EXE })
const checks = []
const problems = []
const fail = (ctx, msg) => problems.push(`${ctx}: ${msg}`)

/* One page per scenario: lang, viewport, whether navigator.canShare says yes
   to files, optional init hooks (font stall, limit override) and an optional
   image-route override (stall the photo so html2canvas hangs). */
async function openMine({ lang, width, share, init, stallImages }) {
  const context = await browser.newContext({ viewport: { width, height: width === 390 ? 844 : 900 }, acceptDownloads: true })
  const page = await context.newPage()
  const errors = []
  page.on('pageerror', e => errors.push('pageerror: ' + e.message))
  page.on('console', m => { if (m.type() === 'error') errors.push('console: ' + m.text()) })
  await page.addInitScript(({ l, share }) => {
    localStorage.setItem('archbay.lang', l); localStorage.setItem('market_onboarding_seen', '1')
    localStorage.setItem('theme', 'light'); localStorage.setItem('archbay.nav', 'closed')
    window.__shares = []
    Object.defineProperty(navigator, 'clipboard', { value: { writeText: async () => {} }, configurable: true })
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
  const noise = () => errors.filter(e => !/socket\.io|net::ERR_FAILED|Failed to load resource/.test(e))
  return { context, page, noise }
}

async function openExport(opts) {
  const o = await openMine(opts)
  await o.page.getByRole('button', { name: T[opts.lang].exportBtn }).click()
  await o.page.getByRole('dialog').waitFor()
  if (!opts.stallImages) await o.page.evaluate(() => document.fonts.ready)
  return o
}

const footerButtons = page => page.locator('.modal-footer .btn').evaluateAll(els =>
  els.map(e => ({ text: e.textContent.trim(), green: e.classList.contains('btn-success'), outline: e.classList.contains('btn-outline-secondary'), top: e.getBoundingClientRect().top })))

async function expectButtons(ctx, page, { green, outlines, absent }) {
  const btns = await footerButtons(page)
  const greens = btns.filter(b => b.green)
  if (greens.length !== 1 || greens[0].text !== green) fail(ctx, `green button ${JSON.stringify(greens.map(b => b.text))} != "${green}"`)
  for (const o of outlines) {
    const b = btns.find(x => x.text === o)
    if (!b) fail(ctx, `missing button "${o}" in ${JSON.stringify(btns.map(x => x.text))}`)
    else if (!b.outline || b.green) fail(ctx, `"${o}" should be an outline button`)
  }
  for (const a of absent) if (btns.some(x => x.text === a)) fail(ctx, `"${a}" should not be shown`)
  // One row: every footer button shares the same top edge and nothing overflows.
  const tops = new Set(btns.map(b => Math.round(b.top)))
  if (tops.size !== 1) fail(ctx, `footer wrapped onto ${tops.size} rows: ${JSON.stringify(btns.map(b => [b.text, Math.round(b.top)]))}`)
  const overflow = await page.locator('.modal-footer').evaluate(e => e.scrollWidth - e.clientWidth)
  if (overflow > 1) fail(ctx, `footer overflows by ${overflow}px`)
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
const snap = (page, name) => page.waitForTimeout(250).then(() => page.screenshot({ path: `${OUT}/export-png-${name}.png`, fullPage: true }))

// ── 1. Dialog shape, card content, buttons, download / share ─────────────
for (const lang of ['en', 'zh']) for (const width of [390, 1440]) for (const share of [false, true]) {
  const tag = `${lang}-${width}-${share ? 'share' : 'noshare'}`
  const ctx = `matrix ${tag}`
  const tt = T[lang]
  const mobile = width === 390
  const { context, page, noise } = await openExport({ lang, width, share })
  const out = { lang, width, share }

  // No format toggle, no PDF, no print.
  if (await page.getByRole('button', { name: 'PDF', exact: true }).count()) fail(ctx, 'PDF button still present')
  if (await page.getByRole('button', { name: 'PNG', exact: true }).count()) fail(ctx, 'PNG toggle still present')
  if (await page.locator('.modal-body .btn-group').count()) fail(ctx, 'format toggle still present')
  if (await page.locator('.pdf-sheet, .pdf-print-portal').count()) fail(ctx, 'PDF sheet DOM still present')

  // Card content.
  const card = page.locator('[data-export-card]')
  await card.waitFor()
  const text = (await card.innerText()).replace(/\s+/g, ' ')
  out.cardText = text
  if (!text.includes('Arch Bay')) fail(ctx, 'wordmark missing')
  if (!text.includes('horizonyhj.com/u/me')) fail(ctx, 'profile link missing')
  const items = await page.locator('[data-export-item]').evaluateAll(els => els.map(e => e.dataset.exportItem))
  if (items.join() !== 'l1,l5') fail(ctx, `card items ${items.join()} != l1,l5 (active only)`)
  for (const hidden of ['SoldMonitorHidden', 'PausedCookerHidden', 'ReservedCoatHidden']) if (text.includes(hidden)) fail(ctx, `${hidden} is on the card`)
  if (text.includes('SellerNameShouldNotShow') || text.includes('Me 我')) fail(ctx, 'seller name on the card')
  if (/987[,.]?654/.test(text)) fail(ctx, 'view count on the card')
  if (/2026|11\/28|28\b.*Nov|Nov.*\b28|11月28/.test(text)) fail(ctx, `a date is on the card: ${text}`)
  if (!text.includes('Desk lamp 台灯 l1') || !text.includes('Bookshelf 书架')) fail(ctx, 'active titles missing')
  if (!text.includes('Warm light, works fine.')) fail(ctx, 'description missing')
  const more = await page.locator('[data-export-more]').allInnerTexts()
  if (more.length !== 1 || more[0].trim() !== '+1') fail(ctx, `+N badge ${JSON.stringify(more)} != ["+1"]`)
  const badgeInL1 = await page.locator('[data-export-item="l1"] [data-export-more]').count()
  if (badgeInL1 !== 1) fail(ctx, '+N badge not on the 2-photo listing')
  if (await page.locator('[data-export-item] img').count() !== 2) fail(ctx, 'extra photos rendered')
  const fit = await page.locator('[data-export-item="l1"] img').evaluate(i => getComputedStyle(i).objectFit)
  if (fit !== 'cover') fail(ctx, `photo object-fit ${fit}`)
  const delivery = await page.locator('[data-export-delivery]').allInnerTexts()
  out.delivery = delivery
  if (!delivery[0]?.startsWith(tt.pickupFee)) fail(ctx, `delivery[0] "${delivery[0]}" should start with "${tt.pickupFee}"`)
  if (delivery[1] !== tt.free) fail(ctx, `delivery[1] "${delivery[1]}" != "${tt.free}"`)
  if (lang === 'zh' && !/配送费 .*3/.test(delivery[0])) fail(ctx, `zh fee wording: ${delivery[0]}`)
  await snap(page, `preview-${tag}`)

  // Create → ready block, 2× raster, buttons for this device.
  await page.getByRole('button', { name: tt.create }).click()
  await page.locator('.modal-body .export-ready').waitFor({ timeout: 60000 })
  const img = page.locator('.modal-body img[src^="data:image/png"]')
  await img.waitFor()
  out.rasterWidth = await img.evaluate(i => new Promise(res => { if (i.complete) res(i.naturalWidth); else i.onload = () => res(i.naturalWidth) }))
  if (out.rasterWidth !== 840) fail(ctx, `raster ${out.rasterWidth}px wide, expected 840 (2× of 420)`)
  out.readyTitle = (await page.locator('.export-ready__title').innerText()).trim()
  out.readyHint = (await page.locator('.export-ready__hint').innerText()).trim()
  if (out.readyTitle !== tt.imageReady) fail(ctx, `ready title ${out.readyTitle}`)
  const wantHint = (mobile || share) ? tt.hintShare : tt.hintDownload
  if (!out.readyHint.startsWith(wantHint)) fail(ctx, `hint "${out.readyHint}" should start with "${wantHint}"`)
  out.buttons = await expectButtons(ctx, page, mobile
    ? { green: tt.saveShare, outlines: [], absent: [tt.downloadImage, tt.again] }
    : share
      ? { green: tt.saveShare, outlines: [tt.downloadImage], absent: [tt.again] }
      : { green: tt.downloadImage, outlines: [], absent: [tt.saveShare, tt.again] })
  if (await page.locator('.modal-footer .btn').count() !== (mobile ? 2 : share ? 3 : 2)) fail(ctx, `footer button count ${JSON.stringify(out.buttons)}`)
  await snap(page, `ready-${tag}`)

  if (mobile) {
    if (share) {
      await page.getByRole('button', { name: tt.saveShare }).click(); await page.waitForTimeout(400)
      const s = await page.evaluate(() => window.__shares)
      if (s.length !== 1 || s[0].files?.[0]?.type !== 'image/png' || s[0].files?.[0]?.name !== `arch-bay-listings-${today}.png`) fail(ctx, `share call wrong: ${JSON.stringify(s)}`)
      out.share = s[0]?.files?.[0]
    } else {
      // No file share on this phone: Save / Share falls back to a plain download.
      out.fallbackDownload = await download(ctx, page, page.getByRole('button', { name: tt.saveShare }), `arch-bay-listings-${today}.png`, isPng)
    }
  } else {
    out.download = await download(ctx, page, page.getByRole('button', { name: tt.downloadImage }), `arch-bay-listings-${today}.png`, isPng)
    if (share) {
      await page.getByRole('button', { name: tt.saveShare }).click(); await page.waitForTimeout(400)
      const s = await page.evaluate(() => window.__shares)
      if (s.length !== 1 || s[0].files?.[0]?.type !== 'image/png') fail(ctx, `desktop share call wrong: ${JSON.stringify(s)}`)
      out.share = s[0]?.files?.[0]
    }
  }
  if (await page.evaluate(() => window.__shares.some(s => s.unexpected))) fail(ctx, 'navigator.share was called although canShare is false')
  out.errors = noise()
  if (out.errors.length) fail(ctx, `console/page errors: ${out.errors.join(' | ')}`)
  checks.push(out)
  await context.close()
}

// ── 2. Inline toast under the tab bar, inside the content box ────────────
for (const lang of ['en', 'zh']) for (const width of [390, 1440]) {
  const ctx = `toast ${lang}/${width}`
  const tt = T[lang]
  const { context, page, noise } = await openMine({ lang, width, share: false })
  await page.getByRole('button', { name: tt.share, exact: true }).click()
  const toast = page.locator('.app-toast')
  await toast.waitFor({ timeout: 3000 })
  const info = await toast.evaluate(el => {
    const r = el.getBoundingClientRect()
    const tabs = document.querySelector('.radio-inputs').getBoundingClientRect()
    const box = el.closest('.container-fluid').getBoundingClientRect()
    const cs = getComputedStyle(el)
    return { text: el.textContent.trim(), inline: el.classList.contains('app-toast--inline'), success: el.classList.contains('alert-success'),
      position: cs.position, top: r.top, bottom: r.bottom, left: r.left, right: r.right, tabsBottom: tabs.bottom, boxLeft: box.left, boxRight: box.right,
      nextIsTabs: el.previousElementSibling?.classList.contains('radio-inputs') === true }
  })
  if (info.text !== tt.linkCopied) fail(ctx, `toast text ${info.text}`)
  if (!info.inline) fail(ctx, 'toast lacks the inline variant')
  if (!info.success) fail(ctx, 'toast is not the green success alert')
  if (info.position !== 'static') fail(ctx, `toast position ${info.position}`)
  if (info.top < info.tabsBottom - 1) fail(ctx, `toast top ${info.top} above tab bar bottom ${info.tabsBottom}`)
  if (info.top - info.tabsBottom > 40) fail(ctx, `toast ${info.top - info.tabsBottom}px below the tab bar, not directly under it`)
  if (!info.nextIsTabs) fail(ctx, 'toast is not the element right after the tab bar')
  if (info.left < info.boxLeft - 1 || info.right > info.boxRight + 1) fail(ctx, 'toast sticks out of the content box')
  await snap(page, `toast-${lang}-${width}`)
  const errs = noise()
  if (errs.length) fail(ctx, `console/page errors: ${errs.join(' | ')}`)
  checks.push({ scenario: 'toast', lang, width, ...info, errors: errs })
  await context.close()
}

const overlayGone = page => page.locator('.loading-overlay').waitFor({ state: 'detached', timeout: 10000 })
const stallFonts = () => {
  // Google Fonts never answers: fonts.load() hangs for good.
  const fs = document.fonts
  if (fs) Object.defineProperty(fs, 'load', { value: () => new Promise(() => {}), configurable: true })
}

// ── 3. Stalled fonts: best-effort wait, overlay clears, image produced ───
for (const width of [390, 1440]) {
  const ctx = `fonts-stall ${width}`
  const { context, page, noise } = await openExport({ lang: 'zh', width, share: width === 390, init: stallFonts })
  const t0 = Date.now()
  await page.getByRole('button', { name: T.zh.create }).click()
  await page.locator('.loading-overlay').waitFor({ timeout: 3000 })
  await overlayGone(page)
  const ms = Date.now() - t0
  const ready = await page.locator('.modal-body .export-ready').count()
  const errorsShown = await page.locator('.export-error').allInnerTexts()
  if (ms > 4500) fail(ctx, `overlay stayed ${ms}ms with fonts stalled`)
  if (ms < 2300) fail(ctx, `overlay cleared after ${ms}ms: the 2.5s font budget was not waited for`)
  if (!ready) fail(ctx, 'no image after the font wait gave up')
  if (errorsShown.length) fail(ctx, `unexpected error with stalled fonts: ${errorsShown.join(' | ')}`)
  await snap(page, `fonts-stall-cleared-zh-${width}`)
  const errs = noise()
  if (errs.length) fail(ctx, `console/page errors: ${errs.join(' | ')}`)
  checks.push({ scenario: 'fonts-stall', width, overlayMs: ms, imageReady: !!ready, errorsShown, errors: errs })
  await context.close()
}

// ── 4. Stuck html2canvas → in-dialog timeout error, overlay cleared ──────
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
    const err = page.locator('.modal-body .export-error')
    await err.waitFor({ timeout: 2000 }).catch(() => {})
    const shown = await err.allInnerTexts()
    if (ms > 4500) fail(ctx, `overlay stayed ${ms}ms`)
    if (!shown.some(x => x.includes(tt.timedOut))) fail(ctx, `no timeout error in the dialog, got ${JSON.stringify(shown)}`)
    if (await page.locator('.modal-body .export-ready').count()) fail(ctx, 'ready block shown after a timeout')
    const create = page.getByRole('button', { name: tt.create })
    if (await create.count() !== 1 || await create.isDisabled()) fail(ctx, 'Create image button not back after timeout')
    if (await page.locator('.modal-header .btn-close').isDisabled()) fail(ctx, 'close button disabled after timeout')
    await snap(page, `timeout-${name}-${lang}-${width}`)
    const errs = noise()
    if (errs.length) fail(ctx, `console/page errors: ${errs.join(' | ')}`)
    checks.push({ scenario: `timeout-${name}`, lang, width, overlayMs: ms, shown, errors: errs })
    await context.close()
  }
}

// ── 5. Close mid-generation cancels silently and releases the overlay ────
{
  const ctx = 'cancel'
  const { context, page, noise } = await openExport({ lang: 'en', width: 390, share: true, init: stallFonts })
  const closeBtn = page.locator('.modal-header .btn-close')
  await page.getByRole('button', { name: T.en.create }).click()
  await page.locator('.loading-overlay').waitFor({ timeout: 3000 })
  if (await closeBtn.isDisabled()) fail(ctx, 'close button disabled during generation')
  const t0 = Date.now()
  await closeBtn.dispatchEvent('click')
  await page.getByRole('dialog').waitFor({ state: 'detached', timeout: 2000 }).catch(() => fail(ctx, 'dialog did not close'))
  await overlayGone(page)
  const ms = Date.now() - t0
  if (ms > 1200) fail(ctx, `overlay lingered ${ms}ms after close`)
  await page.waitForTimeout(3500)   // past the stalled job's own completion
  const toasts = await page.locator('.app-toast, .export-error').allInnerTexts()
  if (toasts.length) fail(ctx, `message after cancelled export: ${toasts.join(' | ')}`)
  await snap(page, `cancelled-en-390`)
  const errs = noise()
  if (errs.length) fail(ctx, `console/page errors: ${errs.join(' | ')}`)
  checks.push({ scenario: 'cancel', overlayReleaseMs: ms, toasts, errors: errs })
  await context.close()
}

await browser.close()
const report = { base: BASE, checks, problems }
await fs.writeFile(`${OUT}/export-png-checks.json`, JSON.stringify(report, null, 2))
console.log(JSON.stringify(report, null, 2))
if (problems.length) process.exitCode = 1
