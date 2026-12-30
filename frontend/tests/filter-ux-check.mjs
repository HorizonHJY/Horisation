// Browser checks for the unified Market / Wanted filter surface, against a
// real Flask + Vite stack (seed: tests/seed-filter-check.py; ports in
// README.md). Signed in as filterbuyer (role horizon, so zh is available).
//
//  Browse (en + zh, 390 + 1440):
//   1. No inline filter bar: one Filters button next to the search box, no
//      element wider than the viewport, no horizontal-scroll container.
//   2. The sheet is a dialog: focus inside, Escape closes, Tab wraps. Four
//      sections in order (Category / Condition / Delivery / Quick); Brand new
//      is in Condition and nowhere near Pickup / Delivery. On 390 the sheet
//      is full height with the Apply button inside the viewport.
//   3. Draft: pick Brand new + Pickup, close with Escape → URL unchanged, no
//      chips. Pick again and Apply → ?cond=new&del=pickup, two chips,
//      Filters (2), the grid shows exactly the seeded rows that match.
//   4. Chip × removes one filter; Reset in the sheet clears the draft and
//      Apply writes a clean URL; a legacy ?cond=new&cat=…&new=1 deep link
//      hydrates three chips.
//   5. Contrast of the pressed pill and the count badge ≥ 4.5:1.
//  Wanted (en + zh, 390 + 1440): sub-tabs intact, one Filters button,
//   category + condition radio groups, Apply narrows the posts, chips show.
//
// Screenshots: filter-ux-browse-*, filter-ux-sheet-*, filter-ux-applied-*,
// filter-ux-wanted-*, filter-ux-wanted-sheet-*. Results: filter-ux-checks.json.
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
const OUT = process.env.SHOT_DIR || path.join(os.tmpdir(), 'hz-filter-ux-shots')
await fs.mkdir(OUT, { recursive: true })

const browser = await chromium.launch({ headless: true, executablePath: EXE })
const checks = []
const problems = []
const fail = (ctx, msg) => problems.push(`${ctx}: ${msg}`)
const widths = [390, 1440]
const LOGIN = { user: 'filterbuyer', pass: 'filter-pass' }

// Seeded rows (tests/seed-filter-check.py) and what each filter should keep.
const SEED = {
  'flt-lamp':   { category: 'furniture',   condition: 'new',          pickup: true,  delivery: false },
  'flt-chair':  { category: 'furniture',   condition: 'used_1y',      pickup: false, delivery: true },
  'flt-kettle': { category: 'kitchen',     condition: 'new',          pickup: true,  delivery: true },
  'flt-pan':    { category: 'kitchen',     condition: 'used_6m',      pickup: true,  delivery: false },
  'flt-phone':  { category: 'electronics', condition: 'used_1y_plus', pickup: false, delivery: true },
  'flt-coat':   { category: 'clothing',    condition: 'used_6m',      pickup: true,  delivery: false },
}

async function newPage({ lang, width }) {
  const context = await browser.newContext({ viewport: { width, height: width === 390 ? 844 : 900 } })
  const page = await context.newPage()
  const errors = []
  page.on('pageerror', e => errors.push('pageerror: ' + e.message))
  page.on('console', m => { if (m.type() === 'error') errors.push('console: ' + m.text()) })
  await page.addInitScript(({ l }) => {
    localStorage.setItem('archbay.lang', l); localStorage.setItem('market_onboarding_seen', '1')
    localStorage.setItem('theme', 'light'); localStorage.setItem('archbay.nav', 'closed')
  }, { l: lang })
  const r = await context.request.post(`${BASE}/api/auth/login`, { data: { username: LOGIN.user, password: LOGIN.pass } })
  if (!r.ok()) throw new Error(`login ${LOGIN.user}: ${r.status()}`)
  await context.request.put(`${BASE}/api/auth/accept-terms`)   // the consent gate
  await context.request.patch(`${BASE}/api/auth/me/settings`, { data: { lang } })
  const noise = () => errors.filter(e => !/socket\.io|net::ERR_FAILED|Failed to load resource|WebSocket|manifest|sw\.js|cdn\.jsdelivr|fonts/.test(e))
  return { context, page, noise }
}

const lum = ([r, g, b]) => {
  const f = c => { c /= 255; return c <= 0.03928 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4 }
  return 0.2126 * f(r) + 0.7152 * f(g) + 0.0722 * f(b)
}
const contrast = (a, b) => { const [x, y] = [lum(a), lum(b)].sort((p, q) => q - p); return (x + 0.05) / (y + 0.05) }
const parseRgb = s => (s.match(/[\d.]+/g) || []).slice(0, 3).map(Number)

async function layoutChecks(page, ctx) {
  const info = await page.evaluate(() => {
    const vw = document.documentElement.clientWidth
    const wide = [...document.querySelectorAll('body *')].filter(el => {
      const r = el.getBoundingClientRect(); return r.width > 0 && r.right > vw + 1
    }).slice(0, 5).map(el => `${el.tagName}.${el.className}`.slice(0, 60))
    const sideScroll = [...document.querySelectorAll('main *, .page *')].filter(el => {
      const cs = getComputedStyle(el)
      return /auto|scroll/.test(cs.overflowX) && el.scrollWidth > el.clientWidth + 1 && !el.classList.contains('radio-inputs')
    }).map(el => `${el.tagName}.${el.className}`.slice(0, 60))
    return { scrollW: document.scrollingElement.scrollWidth, vw, wide, sideScroll,
             oldBars: document.querySelectorAll('.market-filter-scroll, .market-filter-chips').length,
             triggers: document.querySelectorAll('[data-filter-trigger]').length }
  })
  if (info.scrollW > info.vw + 1) fail(ctx, `page scrolls sideways: ${info.scrollW} > ${info.vw} (${info.wide.join(', ')})`)
  if (info.sideScroll.length) fail(ctx, `horizontal-scroll filter containers: ${info.sideScroll.join(', ')}`)
  if (info.oldBars) fail(ctx, 'old inline filter bar still rendered')
  if (info.triggers !== 1) fail(ctx, `${info.triggers} Filters buttons (expected one)`)
  return info
}

async function sheetA11y(page, ctx, d, width) {
  const dialog = page.getByRole('dialog', { name: d.market.filters.title })
  await dialog.waitFor({ timeout: 4000 })
  const inside = await page.evaluate(() => !!document.activeElement?.closest('[role="dialog"]'))
  if (!inside) fail(ctx, 'focus did not move into the sheet')
  // Tab many times: focus must stay inside (trap).
  for (let i = 0; i < 25; i++) await page.keyboard.press('Tab')
  const still = await page.evaluate(() => !!document.activeElement?.closest('[role="dialog"]'))
  if (!still) fail(ctx, 'Tab escaped the sheet')
  const box = await dialog.locator('.modal-content').boundingBox()
  const apply = dialog.locator('[data-filter-apply]')
  const applyBox = await apply.boundingBox()
  const vh = width === 390 ? 844 : 900
  if (!applyBox || applyBox.y + applyBox.height > vh + 1) fail(ctx, `Apply button not inside the viewport: ${JSON.stringify(applyBox)}`)
  if (width === 390) {
    if (!box || box.height < vh - 2) fail(ctx, `phone sheet is not full height: ${box?.height}`)
    const scrollable = await dialog.locator('.modal-body').evaluate(el => getComputedStyle(el).overflowY === 'auto' || getComputedStyle(el).overflowY === 'scroll')
    if (!scrollable) fail(ctx, 'phone sheet body is not the scrolling region')
  } else if (!box || box.height > vh - 40) fail(ctx, `desktop dialog fills the screen: ${box?.height}`)
  return dialog
}

async function browseFlow({ lang, width }) {
  const ctx = `browse ${lang}@${width}`
  const d = DICT[lang]
  const F = d.market.filters
  const E = d.market.enum
  const { context, page, noise } = await newPage({ lang, width })
  const out = { ctx }
  try {
    await page.goto(`${BASE}/market`)
    await page.locator('.market-card').first().waitFor({ timeout: 10000 })
    const cards0 = await page.locator('.market-card').count()
    if (cards0 !== Object.keys(SEED).length) fail(ctx, `${cards0} cards before filtering (seed has ${Object.keys(SEED).length})`)
    const trigger = page.locator('[data-filter-trigger]')
    if ((await trigger.getAttribute('aria-label')) !== F.button) fail(ctx, `trigger label: ${await trigger.getAttribute('aria-label')}`)
    if ((await trigger.textContent()).trim() !== F.button) fail(ctx, `trigger text: ${await trigger.textContent()}`)
    // Trigger shares a row with the search box.
    const [tb, sb] = await Promise.all([trigger.boundingBox(), page.locator('#market-search').boundingBox()])
    if (Math.abs((tb.y + tb.height / 2) - (sb.y + sb.height / 2)) > 6) fail(ctx, `Filters button not on the search row: ${tb.y} vs ${sb.y}`)
    if (await page.locator('[data-filter-chips]').count()) fail(ctx, 'chips row shown with nothing applied')
    out.layout = await layoutChecks(page, ctx)
    await page.screenshot({ path: path.join(OUT, `filter-ux-browse-${lang}-${width}.png`) })

    // ── Open the sheet ──
    await trigger.click()
    const dialog = await sheetA11y(page, ctx, d, width)
    const legends = await dialog.locator('legend').allTextContents()
    const want = [d.market.browse.category, F.condition, d.market.browse.delivery, F.quick]
    if (JSON.stringify(legends) !== JSON.stringify(want)) fail(ctx, `sections: ${JSON.stringify(legends)} ≠ ${JSON.stringify(want)}`)
    const cond = dialog.locator('[data-filter-section="condition"]')
    const del = dialog.locator('[data-filter-section="delivery"]')
    const condOpts = await cond.locator('button').allTextContents()
    const delOpts = await del.locator('button').allTextContents()
    const condWant = ['new', 'used_6m', 'used_1y', 'used_1y_plus'].map(c => E.condition[c])
    const delWant = ['pickup', 'delivery'].map(c => E.delivery[c])
    if (JSON.stringify(condOpts.map(s => s.trim())) !== JSON.stringify(condWant)) fail(ctx, `condition options: ${condOpts}`)
    if (JSON.stringify(delOpts.map(s => s.trim())) !== JSON.stringify(delWant)) fail(ctx, `delivery options: ${delOpts}`)
    if (delOpts.some(s => s.includes(E.condition.new))) fail(ctx, 'New still sits in the Delivery group')
    const quick = dialog.locator('[data-filter-section="justListed"] [role="switch"]')
    if ((await quick.textContent()).indexOf(d.market.browse.justListed) < 0) fail(ctx, 'Just listed switch missing')
    // Browse previews the draft's result count on the Apply button, even at
    // zero filters ("Show 6 results" = the whole shelf).
    const applyBtn = dialog.locator('[data-filter-apply]')
    const previewFor = n => (lang === 'en' ? `Show ${n} result${n === 1 ? '' : 's'}` : `显示 ${n} 个结果`)
    if ((await applyBtn.textContent()).trim() !== previewFor(cards0)) fail(ctx, `apply label at zero: ${await applyBtn.textContent()}`)
    const resetBtn = dialog.getByRole('button', { name: F.reset })
    if (!(await resetBtn.isDisabled())) fail(ctx, 'Reset enabled with an empty draft')
    await page.screenshot({ path: path.join(OUT, `filter-ux-sheet-${lang}-${width}.png`) })

    // ── Draft, then discard with Escape ──
    await cond.getByRole('button', { name: E.condition.new }).click()
    await del.getByRole('button', { name: E.delivery.pickup, exact: true }).click()
    const expectNewPickup = Object.entries(SEED).filter(([, r]) => r.condition === 'new' && r.pickup).map(([id]) => id)
    const previewText = (await applyBtn.textContent()).trim()
    if (previewText !== previewFor(expectNewPickup.length)) fail(ctx, `preview "${previewText}" ≠ "${previewFor(expectNewPickup.length)}"`)
    if ((await dialog.locator('.filter-sheet__count').textContent()).trim() !== '2') fail(ctx, 'header count is not 2 after two picks')
    if (await resetBtn.isDisabled()) fail(ctx, 'Reset still disabled with a non-empty draft')
    await page.keyboard.press('Escape')
    await dialog.waitFor({ state: 'detached', timeout: 3000 })
    if (new URL(page.url()).search !== '') fail(ctx, `Escape committed the draft: ${page.url()}`)
    if (await page.locator('[data-filter-chips]').count()) fail(ctx, 'chips appeared without Apply')
    if ((await page.locator('.market-card').count()) !== cards0) fail(ctx, 'grid changed without Apply')
    const focusBack = await page.evaluate(() => document.activeElement?.hasAttribute('data-filter-trigger'))
    if (!focusBack) fail(ctx, 'focus did not return to the Filters button')

    // ── Draft, then Apply ──
    await trigger.click()
    await dialog.waitFor()
    if (await dialog.locator('[aria-pressed="true"]').count()) fail(ctx, 'reopened sheet remembers a discarded draft')
    await cond.getByRole('button', { name: E.condition.new }).click()
    await del.getByRole('button', { name: E.delivery.pickup, exact: true }).click()
    await applyBtn.click()
    await dialog.waitFor({ state: 'detached' })
    const sp = new URL(page.url()).searchParams
    if (sp.get('cond') !== 'new' || sp.get('del') !== 'pickup' || sp.has('cat') || sp.has('new')) fail(ctx, `URL after apply: ${page.url()}`)
    const chips = page.locator('[data-filter-chips] .filter-chip')
    await chips.first().waitFor()
    const chipTexts = (await chips.allTextContents()).map(s => s.trim())
    if (JSON.stringify(chipTexts) !== JSON.stringify([E.condition.new, E.delivery.pickup])) fail(ctx, `chips: ${chipTexts}`)
    if ((await trigger.getAttribute('aria-label')) !== F.activeCount.replace('{n}', '2')) fail(ctx, `trigger count label: ${await trigger.getAttribute('aria-label')}`)
    const ids = await page.locator('.market-card [data-listing-id], .market-card').evaluateAll(els => els.map(el => el.getAttribute('data-listing-id') || el.querySelector('[aria-label]')?.getAttribute('aria-label') || ''))
    const shown = await page.locator('.market-card__title, .market-card h3, .market-card h5').allTextContents()
    const expectTitles = expectNewPickup.map(id => ({ 'flt-lamp': 'Desk lamp', 'flt-kettle': 'Electric kettle' })[id])
    for (const t of expectTitles) if (!shown.some(s => s.includes(t))) fail(ctx, `expected "${t}" in the filtered grid, got ${JSON.stringify(shown)}`)
    if ((await page.locator('.market-card').count()) !== expectNewPickup.length) fail(ctx, `${await page.locator('.market-card').count()} cards after apply (expected ${expectNewPickup.length}: ${expectNewPickup})`)
    const summary = (await page.locator('.filter-chips__summary').textContent()).trim()
    if (!summary.includes(String(expectNewPickup.length))) fail(ctx, `results summary: ${summary}`)
    // Contrast: pressed option (reopen briefly) and the trigger count badge.
    const badge = page.locator('.filter-trigger__count')
    const [bFg, bBg] = await badge.evaluate(el => { const cs = getComputedStyle(el); return [cs.color, cs.backgroundColor] })
    const badgeRatio = contrast(parseRgb(bFg), parseRgb(bBg))
    if (badgeRatio < 4.5) fail(ctx, `count badge contrast ${badgeRatio.toFixed(2)}`)
    out.badgeRatio = +badgeRatio.toFixed(2)
    await page.screenshot({ path: path.join(OUT, `filter-ux-applied-${lang}-${width}.png`) })

    // ── One-tap chip removal ──
    await page.getByRole('button', { name: F.remove.replace('{label}', E.delivery.pickup) }).click()
    await page.waitForFunction(() => !new URL(location.href).searchParams.has('del'))
    if ((await chips.count()) !== 1) fail(ctx, `${await chips.count()} chips after removing Pickup`)
    const expectNew = Object.entries(SEED).filter(([, r]) => r.condition === 'new').map(([id]) => id)
    if ((await page.locator('.market-card').count()) !== expectNew.length) fail(ctx, `${await page.locator('.market-card').count()} cards with only Brand new`)

    // ── Reset inside the sheet, then Apply → clean URL ──
    await trigger.click()
    await dialog.waitFor()
    const onBefore = await dialog.locator('[aria-pressed="true"]').allTextContents()
    if (JSON.stringify(onBefore.map(s => s.trim())) !== JSON.stringify([E.condition.new])) fail(ctx, `draft did not open from the applied value: ${onBefore}`)
    const pressed = dialog.locator('[aria-pressed="true"]').first()
    const [pFg, pBg] = await pressed.evaluate(el => { const cs = getComputedStyle(el); return [cs.color, cs.backgroundColor] })
    const pressedRatio = contrast(parseRgb(pFg), parseRgb(pBg))
    if (pressedRatio < 4.5) fail(ctx, `pressed pill contrast ${pressedRatio.toFixed(2)}`)
    out.pressedRatio = +pressedRatio.toFixed(2)
    await resetBtn.click()
    if (await dialog.locator('[aria-pressed="true"]').count()) fail(ctx, 'Reset left options pressed')
    if (new URL(page.url()).searchParams.get('cond') !== 'new') fail(ctx, 'Reset changed the URL before Apply')
    await applyBtn.click()
    await dialog.waitFor({ state: 'detached' })
    if (new URL(page.url()).search !== '') fail(ctx, `URL after reset+apply: ${page.url()}`)
    if (await page.locator('[data-filter-chips]').count()) fail(ctx, 'chips remain after reset')
    if ((await page.locator('.market-card').count()) !== cards0) fail(ctx, 'grid not restored after reset')

    // ── Legacy deep link ──
    // The page mounts twice on a hard load (guest shell, then the signed-in
    // shell once /api/auth/me answers) and each mount refetches, hiding the
    // chips while loading; wait for the network to settle and three chips.
    await page.goto(`${BASE}/market?cond=new&cat=furniture&new=1`)
    await page.waitForLoadState('networkidle')
    await page.waitForFunction(() => document.querySelectorAll('[data-filter-chips] .filter-chip').length === 3, null, { timeout: 8000 })
    const deep = (await page.locator('[data-filter-chips] .filter-chip').allTextContents()).map(s => s.trim())
    const catLabel = lang === 'zh' ? '家具' : 'Furniture'
    if (JSON.stringify(deep) !== JSON.stringify([catLabel, E.condition.new, d.market.browse.justListed])) fail(ctx, `deep-link chips: ${deep}`)
    if ((await trigger.getAttribute('aria-label')) !== F.activeCount.replace('{n}', '3')) fail(ctx, 'deep link count ≠ 3')
    const deepCards = await page.locator('.market-card').count()
    if (deepCards !== 1) fail(ctx, `${deepCards} cards for furniture + new + just listed (expected the lamp only)`)
    out.deepChips = deep
    checks.push(out)
  } catch (e) {
    fail(ctx, e.message)
    await page.screenshot({ path: path.join(OUT, `filter-ux-FAIL-browse-${lang}-${width}.png`) }).catch(() => {})
  }
  const n = noise()
  if (n.length) fail(ctx, `console: ${n.join(' | ')}`)
  await context.close()
}

async function wantedFlow({ lang, width }) {
  const ctx = `wanted ${lang}@${width}`
  const d = DICT[lang]
  const F = d.market.filters
  const W = d.market.wanted
  const E = d.market.enum
  const { context, page, noise } = await newPage({ lang, width })
  try {
    await page.goto(`${BASE}/market?tab=wanted`)
    await page.locator('.wanted-card').first().waitFor({ timeout: 10000 })
    const cards0 = await page.locator('.wanted-card').count()
    if (cards0 !== 3) fail(ctx, `${cards0} wanted cards before filtering`)
    for (const label of [W.tabBrowse, W.tabMine, W.tabPost]) {
      if (!(await page.locator('.market-wanted .radio .name', { hasText: label }).count())) fail(ctx, `sub-tab "${label}" missing`)
    }
    const trigger = page.locator('.market-wanted [data-filter-trigger]')
    if ((await trigger.count()) !== 1) fail(ctx, 'Wanted has no single Filters button')
    await layoutChecks(page, ctx)
    await page.screenshot({ path: path.join(OUT, `filter-ux-wanted-${lang}-${width}.png`) })

    await trigger.click()
    const dialog = await sheetA11y(page, ctx, d, width)
    const legends = (await dialog.locator('legend').allTextContents()).map(s => s.trim())
    if (JSON.stringify(legends) !== JSON.stringify([d.market.browse.category, W.condition])) fail(ctx, `wanted sections: ${legends}`)
    if ((await dialog.locator('[role="radiogroup"]').count()) !== 2) fail(ctx, 'wanted sections are not radio groups')
    const checked = (await dialog.locator('[role="radio"][aria-checked="true"]').allTextContents()).map(s => s.trim())
    if (JSON.stringify(checked) !== JSON.stringify([W.allCategories, E.wantedCondition.any])) fail(ctx, `defaults: ${checked}`)
    await page.screenshot({ path: path.join(OUT, `filter-ux-wanted-sheet-${lang}-${width}.png`) })
    // Draft + Escape: nothing changes.
    await dialog.getByRole('radio', { name: E.wantedCondition.used }).click()
    await page.keyboard.press('Escape')
    await dialog.waitFor({ state: 'detached' })
    if ((await page.locator('.wanted-card').count()) !== cards0) fail(ctx, 'Escape applied the wanted draft')
    // Apply condition = used → one post (the jacket).
    await trigger.click()
    await dialog.waitFor()
    await dialog.getByRole('radio', { name: E.wantedCondition.used }).click()
    await dialog.locator('[data-filter-apply]').click()
    await dialog.waitFor({ state: 'detached' })
    await page.waitForFunction(() => document.querySelectorAll('.wanted-card').length === 1)
    const title = await page.locator('.wanted-card__title').first().textContent()
    if (!title.includes('jacket')) fail(ctx, `used filter kept "${title}"`)
    const chips = (await page.locator('.market-wanted [data-filter-chips] .filter-chip').allTextContents()).map(s => s.trim())
    if (JSON.stringify(chips) !== JSON.stringify([E.wantedCondition.used])) fail(ctx, `wanted chips: ${chips}`)
    if ((await trigger.getAttribute('aria-label')) !== F.activeCount.replace('{n}', '1')) fail(ctx, 'wanted count ≠ 1')
    // Add a category that does not match → filtered empty state with Clear filters.
    await trigger.click()
    await dialog.waitFor()
    const kitchen = lang === 'zh' ? '厨具' : 'Kitchen'
    await dialog.getByRole('radio', { name: kitchen }).click()
    await dialog.locator('[data-filter-apply]').click()
    await dialog.waitFor({ state: 'detached' })
    await page.getByText(W.emptyFiltered).waitFor({ timeout: 6000 })
    if ((await trigger.getAttribute('aria-label')) !== F.activeCount.replace('{n}', '2')) fail(ctx, 'wanted count ≠ 2')
    await page.screenshot({ path: path.join(OUT, `filter-ux-wanted-empty-${lang}-${width}.png`) })
    await page.getByRole('button', { name: d.market.empty.clearFilters }).click()
    await page.waitForFunction(n => document.querySelectorAll('.wanted-card').length === n, cards0)
    if (await page.locator('.market-wanted [data-filter-chips]').count()) fail(ctx, 'wanted chips remain after Clear filters')
    checks.push({ ctx, cards0 })
  } catch (e) {
    fail(ctx, e.message)
    await page.screenshot({ path: path.join(OUT, `filter-ux-FAIL-wanted-${lang}-${width}.png`) }).catch(() => {})
  }
  const n = noise()
  if (n.length) fail(ctx, `console: ${n.join(' | ')}`)
  await context.close()
}

for (const lang of ['en', 'zh']) {
  for (const width of widths) {
    await browseFlow({ lang, width })
    await wantedFlow({ lang, width })
  }
}

await browser.close()
await fs.writeFile(path.join(OUT, 'filter-ux-checks.json'), JSON.stringify({ checks, problems }, null, 2))
if (problems.length) { console.error('PROBLEMS:\n' + problems.join('\n')); process.exit(1) }
console.log('filter-ux checks passed:', checks.length, 'flows; shots in', OUT)
