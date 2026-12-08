// Browser checks for the three 2026-12-07 fixes, against a real Flask + Vite
// stack (no API mocks; see README.md for the seed and ports):
//
//  A. Sidebar: the page you are on is not repeated under Recent — the active
//     nav label appears exactly once in the sidebar; Home stays pinned.
//  B. Admin → Invite Codes: quick link scrolls to the section; a rejected
//     create keeps the modal open and shows the server message inside it; a
//     good create closes the modal, refreshes the table and scrolls to it;
//     the dialog is scrollable with the Create button reachable at 390.
//  C. Public profile: two always-open groups (Listings = active + reserved,
//     Sold), each with a count; a card opens a read-only detail for a guest
//     via GET /api/market/listings/<id>?track=0 with gallery, price, original,
//     category, condition, delivery, description, seller and status; no
//     contact text, no member-only buttons, no redirect to login.
//
// en + zh at 390 + 1440. Screenshots: nav-fix-*, invite-fix-*, profile-detail-*.
import fs from 'node:fs/promises'
import path from 'node:path'
import os from 'node:os'
import { fileURLToPath } from 'node:url'

const PW = process.env.PLAYWRIGHT_MODULE
const EXE = process.env.CHROME_PATH
if (!PW || !EXE) { console.error('Set PLAYWRIGHT_MODULE and CHROME_PATH (see tests/README.md)'); process.exit(2) }
const { chromium } = await import(PW)
const HERE = path.dirname(fileURLToPath(import.meta.url))
const { default: en } = await import(path.join(HERE, '../src/i18n/en.js'))
const { default: zh } = await import(path.join(HERE, '../src/i18n/zh.js'))
const DICT = { en, zh }
const BASE = process.env.TEST_URL || 'http://127.0.0.1:5187'
const OUT = process.env.SHOT_DIR || path.join(os.tmpdir(), 'hz-nav-profile-shots')
await fs.mkdir(OUT, { recursive: true })

const browser = await chromium.launch({ headless: true, executablePath: EXE })
const checks = []
const problems = []
const fail = (ctx, msg) => problems.push(`${ctx}: ${msg}`)
const widths = [390, 1440]

async function newPage({ lang, width, login, nav = 'closed' }) {
  const context = await browser.newContext({ viewport: { width, height: width === 390 ? 844 : 900 } })
  const page = await context.newPage()
  const errors = []
  page.on('pageerror', e => errors.push('pageerror: ' + e.message))
  page.on('console', m => { if (m.type() === 'error') errors.push('console: ' + m.text()) })
  await page.addInitScript(({ l, nav }) => {
    localStorage.setItem('archbay.lang', l); localStorage.setItem('market_onboarding_seen', '1')
    localStorage.setItem('theme', 'light'); localStorage.setItem('archbay.nav', nav)
    // (A fresh context starts with no archbay.recent; do not clear it here —
    // init scripts run on every navigation and would erase the memory.)
  }, { l: lang, nav })
  if (login) {
    const r = await context.request.post(`${BASE}/api/auth/login`, { data: { username: login.user, password: login.pass } })
    if (!r.ok()) throw new Error(`login ${login.user}: ${r.status()}`)
    await context.request.patch(`${BASE}/api/auth/me/settings`, { data: { lang } })
  }
  const noise = () => errors.filter(e => !/socket\.io|net::ERR_FAILED|Failed to load resource|WebSocket|manifest|sw\.js/.test(e))
  return { context, page, noise }
}

// ── A. Sidebar: no duplicate of the current page under Recent ───────────────
async function navFlow({ lang, width }) {
  const ctx = `nav ${lang}@${width}`
  const d = DICT[lang]
  const { context, page, noise } = await newPage({ lang, width, login: { user: 'seller', pass: 'seller-pass' }, nav: 'open' })
  try {
    // Visit Market, then Friends, then Market again: Market is now both the
    // most recent entry and the current page.
    await page.goto(`${BASE}/market`)
    await page.locator('.sidebar').waitFor()
    await page.goto(`${BASE}/friends`)
    await page.locator('.sidebar').waitFor()
    await page.goto(`${BASE}/market`)
    const sidebar = page.locator('.sidebar')
    await sidebar.waitFor()
    if (width === 390) {
      await page.getByRole('button', { name: d.shell.openMenu }).click()
      await page.locator('.sidebar.sidebar-open').waitFor()
    }
    const items = await sidebar.locator('.nav-item').evaluateAll(els => els.map(el => ({
      text: el.textContent.trim(), active: el.classList.contains('active'),
      section: el.closest('.nav-section')?.querySelector('.nav-title__text')?.textContent.trim() || '',
    })))
    const market = items.filter(i => i.text === d.nav.market)
    if (market.length !== 1) fail(ctx, `Market label appears ${market.length} times: ${JSON.stringify(market)}`)
    if (!market[0]?.active) fail(ctx, 'Market item is not marked active')
    if (market[0]?.section !== d.nav.community) fail(ctx, `Market sits under "${market[0]?.section}", not ${d.nav.community}`)
    const recent = items.filter(i => i.section === d.nav.recent).map(i => i.text)
    if (recent[0] !== d.nav.home) fail(ctx, `Home is not first under Recent: ${recent}`)
    if (!recent.includes(d.nav.friends)) fail(ctx, `Friends (the previous page) missing from Recent: ${recent}`)
    if (recent.includes(d.nav.market)) fail(ctx, `Market still under Recent: ${recent}`)
    // The active label appears once anywhere in the sidebar. (Other recent
    // pages are meant to appear twice — that is what Recent is for.)
    const actives = items.filter(i => i.active)
    if (actives.length !== 1) fail(ctx, `active items: ${JSON.stringify(actives)}`)
    // Leave Market: it must come back under Recent (the memory was not erased).
    await page.goto(`${BASE}/friends`)
    await sidebar.waitFor()
    if (width === 390) {
      await page.getByRole('button', { name: d.shell.openMenu }).click()
      await page.locator('.sidebar.sidebar-open').waitFor()
    }
    const after = await sidebar.locator('.nav-item').evaluateAll(els => els.map(el => ({
      text: el.textContent.trim(), section: el.closest('.nav-section')?.querySelector('.nav-title__text')?.textContent.trim() || '',
    })))
    const recentAfter = after.filter(i => i.section === d.nav.recent).map(i => i.text)
    if (!recentAfter.includes(d.nav.market)) fail(ctx, `Market did not return to Recent after leaving: ${recentAfter}`)
    if (recentAfter.includes(d.nav.friends)) fail(ctx, `Friends (now current) under Recent: ${recentAfter}`)
    await page.goto(`${BASE}/market`)
    await sidebar.waitFor()
    if (width === 390) {
      await page.getByRole('button', { name: d.shell.openMenu }).click()
      await page.locator('.sidebar.sidebar-open').waitFor()
    }
    await page.waitForTimeout(300)
    await page.screenshot({ path: path.join(OUT, `nav-fix-${lang}-${width}.png`) })
    checks.push({ ctx, recent, recentAfter, marketCount: market.length })
  } catch (e) {
    fail(ctx, e.message)
    await page.screenshot({ path: path.join(OUT, `nav-fix-FAIL-${lang}-${width}.png`) }).catch(() => {})
  }
  const n = noise()
  if (n.length) fail(ctx, `console: ${n.join(' | ')}`)
  await context.close()
}

// ── B. Admin → Invite Codes ─────────────────────────────────────────────────
async function inviteFlow({ width }) {
  const ctx = `invite @${width}`
  const { context, page, noise } = await newPage({ lang: 'en', width, login: { user: 'horizon', pass: 'horizon' } })
  const dupe = `chk-dupe-${width}`
  const fresh = `chk-new-${width}-${Date.now().toString(36)}`
  const created = []
  try {
    // A code that already exists, so the server has something to reject.
    const r = await context.request.post(`${BASE}/api/auth/invite-codes`, { data: { code: dupe, valid_from: '2026-12-01', valid_to: '2026-12-31' } })
    const body = await r.json()
    if (!body.ok) throw new Error(`seed dupe code: ${JSON.stringify(body)}`)
    created.push(body.invite_code.id)

    await page.goto(`${BASE}/admin`)
    await page.getByRole('heading', { name: 'User Management' }).waitFor()
    // Wait for the long user table, or the page is still short when measured.
    await page.waitForFunction(() => document.querySelectorAll('.ulist__row').length >= 20, null, { timeout: 10000 })
    await page.waitForTimeout(300)
    const quick = page.locator('[data-invite-quick-link]')
    if (!(await quick.count())) fail(ctx, 'no Invite Codes quick link near the top')
    const inView = async () => page.locator('#invite-codes').evaluate(el => {
      const r = el.getBoundingClientRect(); return r.top >= 0 && r.top < window.innerHeight
    })
    if (await inView()) fail(ctx, 'Invite Codes section already in view before the click (table too short to prove the scroll)')
    await quick.click()
    await page.waitForTimeout(900)
    if (!(await inView())) fail(ctx, 'quick link did not bring the Invite Codes section into view')
    await page.screenshot({ path: path.join(OUT, `invite-fix-quicklink-${width}.png`) })

    // Rejected create: modal stays, message inside.
    await page.locator('#invite-codes').getByRole('button', { name: 'New Code' }).click()
    const modal = page.locator('#codeModal')
    await modal.locator('.modal-dialog').waitFor({ state: 'visible' })
    await page.waitForTimeout(400)
    const cls = await modal.locator('.modal-dialog').getAttribute('class')
    if (!/modal-dialog-scrollable/.test(cls || '')) fail(ctx, `dialog not scrollable: ${cls}`)
    const createBtn = modal.getByRole('button', { name: 'Create' })
    const box = await createBtn.boundingBox()
    const vh = width === 390 ? 844 : 900
    if (!box || box.y + box.height > vh) fail(ctx, `Create button not reachable: ${JSON.stringify(box)}`)
    await modal.locator('#codeModalCode').fill(`  ${dupe}  `)
    const reqP = page.waitForRequest(r => r.url().includes('/api/auth/invite-codes') && r.method() === 'POST')
    await createBtn.click()
    const req = await reqP
    const sent = req.postDataJSON()
    if (sent.code !== dupe) fail(ctx, `code not trimmed before send: ${JSON.stringify(sent.code)}`)
    const res = await req.response()
    if (res?.status() !== 409) fail(ctx, `expected 409 for the duplicate, got ${res?.status()}`)
    const err = modal.locator('[data-code-error]')
    await err.waitFor({ timeout: 5000 })
    const errText = await err.innerText()
    if (!/already exists/i.test(errText)) fail(ctx, `error text inside modal: ${errText}`)
    if (!(await modal.locator('.modal-dialog').isVisible())) fail(ctx, 'modal closed on error')
    await page.screenshot({ path: path.join(OUT, `invite-fix-error-${width}.png`) })

    // Good create: closes, refreshes, scrolls.
    await modal.locator('#codeModalCode').fill(fresh)
    if (await err.count()) fail(ctx, 'error did not clear when the code was edited')
    await createBtn.click()
    await modal.waitFor({ state: 'hidden', timeout: 5000 }).catch(() => fail(ctx, 'modal still open after a successful create'))
    await page.waitForTimeout(900)
    const backdrop = await page.locator('.modal-backdrop').count()
    if (backdrop) fail(ctx, 'backdrop left behind after close')
    const bodyOpen = await page.evaluate(() => document.body.classList.contains('modal-open'))
    if (bodyOpen) fail(ctx, 'body still has modal-open')
    const rowText = await page.locator('#invite-codes table').innerText().catch(() => '')
    if (!rowText.includes(fresh)) fail(ctx, `new code not in the table after create: ${rowText.slice(0, 120)}`)
    if (!(await inView())) fail(ctx, 'Invite Codes section not in view after create')
    const list = await (await context.request.get(`${BASE}/api/auth/invite-codes`)).json()
    const mine = (list.codes || []).find(c => c.code === fresh)
    if (!mine) fail(ctx, 'created code missing from the API list')
    else created.push(mine.id)
    // The form reset: reopening shows an empty code and no stale error.
    await page.locator('#invite-codes').getByRole('button', { name: 'New Code' }).click()
    await modal.locator('.modal-dialog').waitFor({ state: 'visible' })
    await page.waitForTimeout(400)
    const val = await modal.locator('#codeModalCode').inputValue()
    if (val !== '') fail(ctx, `code field not reset: "${val}"`)
    if (await err.count()) fail(ctx, 'stale error shown on reopen')
    await page.screenshot({ path: path.join(OUT, `invite-fix-created-${width}.png`) })
    checks.push({ ctx, dupeStatus: res?.status(), errText, created: fresh })
  } catch (e) {
    fail(ctx, e.message)
    await page.screenshot({ path: path.join(OUT, `invite-fix-FAIL-${width}.png`) }).catch(() => {})
  }
  for (const id of created) await context.request.delete(`${BASE}/api/auth/invite-codes/${id}`).catch(() => {})
  const n = noise()
  if (n.length) fail(ctx, `console: ${n.join(' | ')}`)
  await context.close()
}

// ── C. Public profile: groups + guest detail ────────────────────────────────
// A guest is pinned to English; the zh pass signs in as `viewer`, who may
// switch languages and is not the seller (so no redirect to /profile).
async function profileFlow({ lang, width, guest }) {
  const ctx = `profile ${guest ? 'guest' : 'viewer'} ${lang}@${width}`
  const d = DICT[lang]
  const { context, page, noise } = await newPage({ lang, width, login: guest ? null : { user: 'viewer', pass: 'viewer-pass' } })
  try {
    await page.goto(`${BASE}/u/seller`)
    const listSec = page.locator('[data-profile-section="listings"]')
    const soldSec = page.locator('[data-profile-section="sold"]')
    await listSec.locator('.market-card').first().waitFor()
    if (!/\/u\/seller$/.test(page.url())) fail(ctx, `redirected to ${page.url()}`)
    // textContent, not innerText: the heading is upper-cased by CSS.
    const h1 = await listSec.locator('h6').evaluate(el => el.textContent.trim())
    const h2 = await soldSec.locator('h6').evaluate(el => el.textContent.trim())
    if (h1 !== d.profile.listings) fail(ctx, `listings heading "${h1}"`)
    if (h2 !== d.profile.sold) fail(ctx, `sold heading "${h2}"`)
    const c1 = await listSec.locator('[data-profile-count]').innerText()
    const c2 = await soldSec.locator('[data-profile-count]').innerText()
    if (c1 !== '3' || c2 !== '2') fail(ctx, `counts ${c1}/${c2}`)
    const st1 = await listSec.locator('.market-card').evaluateAll(els => els.map(e => e.dataset.listingStatus))
    const st2 = await soldSec.locator('.market-card').evaluateAll(els => els.map(e => e.dataset.listingStatus))
    if (JSON.stringify(st1) !== JSON.stringify(['active', 'reserved', 'active'])) fail(ctx, `listings statuses ${st1}`)
    if (JSON.stringify(st2) !== JSON.stringify(['sold', 'sold'])) fail(ctx, `sold statuses ${st2}`)
    if (!(await soldSec.locator('.market-card__img--sold').count())) fail(ctx, 'sold cards lost the wash')
    if (await page.getByText(/^(收起|展开)$/).count()) fail(ctx, 'collapse toggle still present')
    const pageText = await page.locator('main, body').first().innerText()
    if (/¥/.test(pageText)) fail(ctx, 'yen sign on the profile')
    if (!/\$12\.00/.test(pageText)) fail(ctx, 'lamp price not formatted with fmt.money')
    if (/WeChat: seller_x/.test(pageText)) fail(ctx, 'contact text on the page')
    await page.screenshot({ path: path.join(OUT, `profile-detail-sections-${guest ? 'guest-' : ''}${lang}-${width}.png`), fullPage: true })

    // Open the active lamp (3 photos, original price, fee delivery).
    const lampCard = listSec.locator('.market-card[data-listing-status="active"]').first()
    const reqP = page.waitForRequest(r => /\/api\/market\/listings\/chk-active-new\?track=0$/.test(r.url()))
    await lampCard.locator('.market-card__open').click()
    const req = await reqP
    const res = await req.response()
    if (res?.status() !== 200) fail(ctx, `detail fetch status ${res?.status()}`)
    const dialog = page.getByRole('dialog')
    await dialog.waitFor()
    await dialog.locator('[data-profile-facts]').waitFor()
    await page.waitForTimeout(400)
    if (!/\/u\/seller$/.test(page.url())) fail(ctx, `opening the detail navigated to ${page.url()}`)
    const text = await dialog.innerText()
    const need = {
      title: /Desk lamp/, price: /\$12\.00/, original: /\$30\.00/,
      category: lang === 'zh' ? /家具|Furniture/ : /Furniture/,
      condition: new RegExp(d.market.enum.condition.used_6m.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')),
      pickup: new RegExp(d.market.enum.delivery.pickup), delivery: new RegExp(d.market.enum.delivery.delivery),
      fee: /\$5\.00/, description: /Warm light/, seller: /Seller 卖家/,
      status: new RegExp(d.profile.detail.forSale), statusLabel: new RegExp(d.profile.detail.status),
    }
    for (const [k, re] of Object.entries(need)) if (!re.test(text)) fail(ctx, `detail missing ${k} (${re})`)
    if (/WeChat: seller_x/.test(text)) fail(ctx, 'contact text in the detail')
    for (const forbidden of [d.market.card.messageSeller, d.market.card.markSold, d.market.card.markReserved, d.common.edit, 'Sign in', '登录'])
      if (forbidden && text.includes(forbidden)) fail(ctx, `member-only control in the guest detail: ${forbidden}`)
    const struck = await dialog.locator('[style*="line-through"]').count()
    if (!struck) fail(ctx, 'original price not struck through')
    const thumbs = dialog.locator('[role="group"] button')
    if ((await thumbs.count()) !== 3) fail(ctx, `thumbnail count ${await thumbs.count()}`)
    const mainImg = dialog.locator('.modal-body > div > div > img').first()
    const src0 = await mainImg.getAttribute('src')
    await thumbs.nth(1).click()
    const src1 = await mainImg.getAttribute('src')
    if (src0 === src1 || !/chair\.jpg$/.test(src1 || '')) fail(ctx, `thumbnail did not switch the main photo: ${src0} -> ${src1}`)
    await page.screenshot({ path: path.join(OUT, `profile-detail-${guest ? 'guest-' : ''}${lang}-${width}.png`) })
    // Keyboard close.
    await page.keyboard.press('Escape')
    await dialog.waitFor({ state: 'detached', timeout: 3000 }).catch(() => fail(ctx, 'Escape did not close the detail'))

    // A sold card: status Sold, wash in the gallery, still no contact.
    const soldReq = page.waitForRequest(r => /\/api\/market\/listings\/chk-sold-new\?track=0$/.test(r.url()))
    await soldSec.locator('.market-card[data-listing-status="sold"]').first().locator('.market-card__open').click()
    const sres = await (await soldReq).response()
    const sbody = await sres.json()
    if (sbody.listing?.contact !== '') fail(ctx, `sold detail leaks contact: ${JSON.stringify(sbody.listing?.contact)}`)
    await dialog.waitFor()
    await dialog.locator('[data-profile-facts]').waitFor()
    await page.waitForTimeout(300)
    const stext = await dialog.innerText()
    if (!new RegExp(d.profile.detail.sold).test(stext)) fail(ctx, 'sold detail does not say Sold')
    if (!(await dialog.locator('.market-card__sold-mark--detail').count())) fail(ctx, 'sold detail lacks the stamp')
    if (/WeChat: seller_x/.test(stext)) fail(ctx, 'contact text in the sold detail')
    await page.screenshot({ path: path.join(OUT, `profile-detail-sold-${guest ? 'guest-' : ''}${lang}-${width}.png`) })
    await dialog.locator('.modal-header .btn-close').click()
    await dialog.waitFor({ state: 'detached', timeout: 3000 }).catch(() => fail(ctx, 'close button did not close the detail'))

    // Reserved card: status Reserved, reserved_for never shown to this viewer.
    await listSec.locator('.market-card[data-listing-status="reserved"]').first().locator('.market-card__open').click()
    await dialog.waitFor()
    await dialog.locator('[data-profile-facts]').waitFor()
    const rtext = await dialog.innerText()
    if (!new RegExp(d.profile.detail.reserved).test(rtext)) fail(ctx, 'reserved detail does not say Reserved')
    if (/viewer/i.test(rtext) && guest) fail(ctx, 'reserved_for shown to a guest')
    await page.keyboard.press('Escape')
    checks.push({ ctx, counts: [c1, c2], detailStatus: res?.status(), soldContact: sbody.listing?.contact })
  } catch (e) {
    fail(ctx, e.message)
    await page.screenshot({ path: path.join(OUT, `profile-detail-FAIL-${lang}-${width}.png`) }).catch(() => {})
  }
  const n = noise()
  if (n.length) fail(ctx, `console: ${n.join(' | ')}`)
  await context.close()
}

// Guest API: the detail withholds sold contact and reserved_for.
async function guestApi() {
  const ctx = 'guest api'
  const context = await browser.newContext()
  try {
    const sold = await (await context.request.get(`${BASE}/api/market/listings/chk-sold-new?track=0`)).json()
    if (sold.listing?.contact !== '') fail(ctx, `sold contact for guest: ${JSON.stringify(sold.listing?.contact)}`)
    const active = await (await context.request.get(`${BASE}/api/market/listings/chk-active-new?track=0`)).json()
    if (active.listing?.contact !== 'WeChat: seller_x') fail(ctx, 'active contact unexpectedly withheld')
    const reserved = await (await context.request.get(`${BASE}/api/market/listings/chk-reserved?track=0`)).json()
    if (reserved.listing?.reserved_for) fail(ctx, 'reserved_for shown to guest')
    const v0 = active.listing.view_count
    const again = await (await context.request.get(`${BASE}/api/market/listings/chk-active-new?track=0`)).json()
    if (again.listing.view_count !== v0) fail(ctx, 'track=0 counted a view')
    checks.push({ ctx, soldContact: sold.listing?.contact, viewCount: v0 })
  } catch (e) { fail(ctx, e.message) }
  await context.close()
}

await guestApi()
for (const width of widths) {
  for (const lang of ['en', 'zh']) await navFlow({ lang, width })
  await inviteFlow({ width })
  await profileFlow({ lang: 'en', width, guest: true })
  for (const lang of ['en', 'zh']) await profileFlow({ lang, width, guest: false })
}
await browser.close()
await fs.writeFile(path.join(OUT, 'nav-profile-checks.json'), JSON.stringify({ base: BASE, checks, problems }, null, 2))
if (problems.length) { console.error('FAILED\n' + problems.join('\n')); process.exit(1) }
console.log(`ok: ${checks.length} checks, screenshots in ${OUT}`)
