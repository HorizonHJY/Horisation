// Places route + interaction smoke: full Chromium, 390/1440 × en/zh × role × theme.
// Starts isolated Vite with the shared fake socket. Env: CHROME_PATH, PLAYWRIGHT_MODULE, TEST_URL, SHOT_DIR.
import assert from 'node:assert/strict'
import fs from 'node:fs/promises'
import path from 'node:path'
import { fileURLToPath } from 'node:url'
import en from '../src/i18n/en.js'
import zh from '../src/i18n/zh.js'
import { ensureServer } from './smoke-lib.mjs'

if (!process.env.CHROME_PATH || !process.env.PLAYWRIGHT_MODULE) {
  throw new Error('Set CHROME_PATH to full Chromium and PLAYWRIGHT_MODULE to the installed Playwright module')
}
const module = await import(process.env.PLAYWRIGHT_MODULE)
const chromium = module.chromium ?? module.default?.chromium
const server = await ensureServer({ port: 5198 })
const base = server.base
const out = process.env.SHOT_DIR || path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../../Doc/fix-shots/20261219-places')
await fs.mkdir(out, { recursive: true })
const categories = ['restaurant', 'trail', 'guide'].map(slug => ({ slug }))
const cuisines = Object.keys(en.places.cuisine).map(slug => ({ slug }))
const cover = 'data:image/svg+xml,' + encodeURIComponent('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 800 450"><rect width="800" height="450" fill="#c9dccc"/><path d="M0 450 280 100 510 450M300 450 620 70 800 450" fill="#416550"/><path d="m300 450 120-180 60 180" fill="#e4d4b7"/></svg>')
const make = (id, category, extra = {}) => ({
  id, category, cuisine: category === 'restaurant' ? 'chinese' : null, title: `English place ${id}`,
  subtitle: 'St. Louis · An English-only recommendation', summary: 'An English summary.', body: 'First line\nSecond line',
  cover_url: null, link_url: 'https://example.com/place', address: '123 Main Street', price_level: null,
  rating: null, distance_km: null, duration_min: null, difficulty: null, sort_order: 0, published: 1,
  created_at: '2026-12-10T12:00:00Z', ...extra,
})
const initial = [
  ...Array.from({ length: 5 }, (_, n) => make(`c${n}`, 'restaurant', { price_level: 2, rating: n === 0 ? 0 : 4.5 })),
  make('j0', 'restaurant', { cuisine: 'japanese' }),
  make('draft', 'restaurant', { cuisine: 'other', published: 0 }),
  make('trail', 'trail', { cover_url: cover, distance_km: 3.5, duration_min: 60, difficulty: 'moderate' }),
  make('guide', 'guide', { title: 'A very long English guide title that still fits the eighty character title limit' }),
]
const png = Buffer.from('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+jv1sAAAAASUVORK5CYII=', 'base64')
const reports = []
const browser = await chromium.launch({ headless: true, executablePath: process.env.CHROME_PATH })

async function setup(context, { lang, role }) {
  let rows = structuredClone(initial)
  let coverFails = false
  const requests = []
  // Offline machines: BOOTSTRAP_CSS serves a local copy in place of the CDN one.
  if (process.env.BOOTSTRAP_CSS) {
    const css = await fs.readFile(process.env.BOOTSTRAP_CSS, 'utf8')
    await context.route(/^https:\/\/(cdn\.jsdelivr\.net|cdnjs\.cloudflare\.com)\//, r => r.fulfill({ status: 200, body: '' }))
    await context.route('https://cdn.jsdelivr.net/npm/bootstrap@*/dist/css/bootstrap.min.css', r => r.fulfill({ status: 200, contentType: 'text/css', body: css }))
  }
  const reply = (route, data, status = 200) => route.fulfill({ status, contentType: 'application/json', body: JSON.stringify(data) })
  await context.route('**/api/**', route => {
    const req = route.request(), url = new URL(req.url()), pathname = url.pathname, method = req.method()
    if (pathname === '/api/auth/check-session') return reply(route, {
      ok: true, logged_in: true, local_dev: false, user: { username: role === 'horizon' ? 'curator' : 'reader', display_name: 'Reader', role, lang },
    })
    if (pathname === '/api/friends/notifications') return reply(route, { ok: true, unread: { total: 0, by_friend: {} }, friend_requests: [], contact_requests: [] })
    if (!pathname.startsWith('/api/places')) return reply(route, { ok: true })
    const suffix = pathname.slice('/api/places'.length)
    requests.push({ method, suffix, body: req.postData() })
    if (suffix === '/categories') return reply(route, { ok: true, categories, cuisines })
    if (!suffix && method === 'GET') return reply(route, { ok: true, categories, cuisines, places: rows.filter(p => role === 'horizon' || p.published) })
    if (!suffix && method === 'POST') {
      const place = make('created', req.postDataJSON().category, req.postDataJSON())
      rows.push(place)
      return reply(route, { ok: true, place }, 201)
    }
    const [, id, action] = suffix.split('/')
    const row = rows.find(p => p.id === id)
    if (!row || (!row.published && role !== 'horizon')) return reply(route, { ok: false, code: 'PLACE_NOT_FOUND' }, 404)
    if (action === 'cover') {
      if (coverFails) return reply(route, { ok: false, code: 'COVER_UPLOAD_FAILED' }, 502)
      row.cover_url = method === 'DELETE' ? null : cover
      return reply(route, { ok: true, place: row })
    }
    if (method === 'PUT') Object.assign(row, req.postDataJSON())
    if (method === 'DELETE') rows = rows.filter(p => p.id !== id)
    return reply(route, { ok: true, place: row })
  })
  return { requests, setCoverFails: value => { coverFails = value } }
}

async function layout(page, label) {
  const result = await page.evaluate(() => {
    const rgb = color => { const n = color.match(/[\d.]+/g)?.map(Number) || [0, 0, 0]; return [...n.slice(0, 3), n[3] ?? 1] }
    const blend = (a, b) => [...a.slice(0, 3).map((n, i) => n * a[3] + b[i] * (1 - a[3])), 1]
    const luminance = c => c.slice(0, 3).map(v => v / 255).map(v => v <= .04045 ? v / 12.92 : ((v + .055) / 1.055) ** 2.4).reduce((sum, v, i) => sum + v * [.2126, .7152, .0722][i], 0)
    const contrast = el => {
      const chain = []; for (let n = el; n; n = n.parentElement) chain.unshift(n)
      const bg = chain.reduce((acc, node) => blend(rgb(getComputedStyle(node).backgroundColor), acc), [255, 255, 255, 1])
      const fg = blend(rgb(getComputedStyle(el).color), bg)
      const hi = Math.max(luminance(fg), luminance(bg)), lo = Math.min(luminance(fg), luminance(bg))
      return (hi + .05) / (lo + .05)
    }
    const text = [...document.querySelectorAll('.pl-page h1, .pl-page h2, .pl-subhead, .pl-card__title, .pl-card__subtitle, .pl-card__badge, .pl-pill, .pl-subtitle, .pl-attributes, .pl-summary, .pl-body, .pl-form label, .pl-hint, .pl-page .btn, .pl-form .btn')]
      .filter(e => e.getClientRects().length && e.textContent.trim())
    const hero = document.querySelector('.pl-hero'), detail = document.querySelector('.pl-detail')
    return {
      heroWidth: hero?.getBoundingClientRect().width ?? null,
      detailWidth: detail?.clientWidth ?? null,
      root: !!document.querySelector('#root')?.textContent.trim(),
      overflow: document.documentElement.scrollWidth > innerWidth + 1,
      clipped: [...document.querySelectorAll('.pl-page, .pl-form, .pl-card')].filter(e => {
        const r = e.getBoundingClientRect(); return r.left < -1 || r.right > innerWidth + 1 || e.scrollWidth > e.clientWidth + 1
      }).map(e => e.className),
      lowContrast: text.map(e => ({ text: e.textContent.trim().slice(0, 50), ratio: +contrast(e).toFixed(2) })).filter(e => e.ratio < 4.5),
      columns: document.querySelector('.pl-grid') ? getComputedStyle(document.querySelector('.pl-grid')).gridTemplateColumns.split(' ').length : null,
    }
  })
  assert.ok(result.root && !result.overflow, `${label}: empty root / overflow ${JSON.stringify(result)}`)
  if (result.heroWidth !== null) {
    // clientWidth excludes the detail card's border, which the hero must fill.
    assert.ok(Math.abs(result.heroWidth - result.detailWidth) <= 1, `${label}: hero does not fill detail card ${JSON.stringify(result)}`)
  }
  assert.deepEqual(result.clipped, [], `${label}: clipped components`)
  assert.deepEqual(result.lowContrast, [], `${label}: text contrast below 4.5:1`)
  return result
}

async function run({ lang, width, role, theme }) {
  const tag = `${lang}-${width}-${role}-${theme}`, T = (lang === 'zh' ? zh : en).places
  const context = await browser.newContext({ viewport: { width, height: width === 390 ? 844 : 900 }, hasTouch: width === 390 })
  const mocks = await setup(context, { lang, role })
  await context.addInitScript(({ lang, theme }) => {
    localStorage.setItem('archbay.lang', lang); localStorage.setItem('theme', theme); localStorage.setItem('archbay.nav', 'closed')
  }, { lang, theme })
  const page = await context.newPage(), errors = []
  page.on('pageerror', error => errors.push(String(error)))
  page.on('console', message => {
    if (message.type() !== 'error') return
    // Expected 404/502 API responses log Chromium network-resource errors;
    // only those exact mocked endpoints are excluded, never JS errors.
    if (/Failed to load resource/.test(message.text()) && /\/api\/places\/(missing|draft|created\/cover)$/.test(message.location().url)) return
    errors.push(`${message.text()} (${message.location().url})`)
  })
  await page.goto(`${base}/places`, { waitUntil: 'networkidle' })
  await page.locator('.pl-card').first().waitFor()
  assert.equal(await page.locator('[role="dialog"]').count(), 0, `${tag}: form starts closed`)
  assert.equal(await page.locator('.pl-write').count(), role === 'horizon' ? 1 : 0)
  assert.equal(await page.locator('.pl-delete').count(), 0)
  assert.deepEqual(await page.locator('.pl-section').evaluateAll(nodes => nodes.map(e => e.dataset.category)), ['restaurant', 'trail', 'guide'])
  assert.deepEqual(await page.locator('[data-cuisine]').evaluateAll(nodes => nodes.map(e => e.dataset.cuisine)), role === 'horizon' ? ['chinese', 'japanese', 'other'] : ['chinese', 'japanese'])
  assert.equal((await page.locator('[data-cuisine="chinese"] .pl-subhead').innerText()).replace(/\s+/g, ' '), `${T.cuisine.chinese} 5`)
  assert.equal(await page.locator('.pl-section h2').first().innerText(), T.cat.restaurant)
  const indexLayout = await layout(page, `${tag}/index`)
  assert.equal(indexLayout.columns, width === 390 ? 1 : 4, `${tag}: expected mobile 1 / desktop 4 columns (320px minimum since 2026-12-24)`)
  await page.screenshot({ path: path.join(out, `${tag}-index.png`), fullPage: true })
  // Reader primary action: card navigation.
  await page.locator('a[href="/places/c0"]').click()
  await page.locator('.pl-detail__title').waitFor()
  assert.equal(new URL(page.url()).pathname, '/places/c0')
  assert.equal(await page.locator('.pl-detail__title').innerText(), 'English place c0')
  assert.ok((await page.locator('.pl-badges').innerText()).includes(T.ratingValue.replace('{n}', '0')))
  const external = page.locator('.pl-attributes a')
  assert.equal(await external.getAttribute('href'), 'https://example.com/place')
  assert.ok((await external.getAttribute('rel')).includes('noopener'))
  assert.equal(await page.locator('.pl-write').count(), role === 'horizon' ? 1 : 0)
  assert.equal(await page.locator('.pl-delete').count(), role === 'horizon' ? 1 : 0)
  await layout(page, `${tag}/detail`)
  // Direct link, independent of index-page navigation / state.
  await page.goto(`${base}/places/trail`, { waitUntil: 'networkidle' })
  await page.locator('.pl-detail__title').waitFor()
  assert.equal(await page.locator('.pl-detail__title').innerText(), 'English place trail')
  assert.ok((await page.locator('.pl-attributes').innerText()).includes('3.5'))
  assert.equal(await page.locator('.pl-hero img').count(), 1)
  const detailLayout = await layout(page, `${tag}/trail-deep-link`)
  await page.screenshot({ path: path.join(out, `${tag}-detail.png`), fullPage: true })
  await page.goto(`${base}/places/missing`, { waitUntil: 'networkidle' })
  await page.getByText(T.notFound, { exact: true }).waitFor()
  assert.equal(await page.locator('.pl-write, .pl-delete').count(), 0)
  assert.equal(await page.locator('.pl-page a[href="/places"]').count(), 1)
  await layout(page, `${tag}/404`)
  if (role !== 'horizon') {
    await page.goto(`${base}/places/draft`, { waitUntil: 'networkidle' })
    await page.getByText(T.notFound, { exact: true }).waitFor()
  }
  if (role === 'horizon') {
    await page.locator('.pl-page a[href="/places"]').click()
    await page.locator('.pl-write').click()
    await page.locator('.pl-form').waitFor()
    assert.equal(await page.locator('.modal-lg').count(), 1)
    await page.locator('#pl-title').fill('Created English recommendation')
    await page.locator('#pl-category').selectOption('trail')
    assert.equal(await page.locator('#pl-cuisine').count(), 0)
    assert.equal(await page.locator('#pl-price_level').count(), 0)
    await page.locator('#pl-distance_km').fill('2.5')
    await page.locator('#pl-duration_min').fill('45')
    await page.locator('#pl-difficulty').selectOption('easy')
    await page.locator('#pl-category').selectOption('restaurant')
    await page.locator('#pl-cuisine').selectOption('japanese')
    assert.equal(await page.locator('#pl-title').inputValue(), 'Created English recommendation')
    await page.locator('#pl-category').selectOption('guide')
    assert.equal(await page.locator('#pl-cuisine, #pl-address, #pl-difficulty').count(), 0)
    await page.locator('#pl-category').selectOption('restaurant')
    await page.locator('#pl-rating').fill('4.5')
    await page.locator('#pl-price_level').fill('3')
    await page.locator('#pl-sort_order').fill('-1')
    await page.locator('#pl-link_url').fill('https://example.com/created')
    await layout(page, `${tag}/form`)
    await page.screenshot({ path: path.join(out, `${tag}-form.png`), fullPage: false })
    await page.locator('.pl-form button[type="submit"]').click()
    await page.waitForURL('**/places/created')
    await page.locator('.pl-detail__title').waitFor()
    const posted = JSON.parse(mocks.requests.find(r => r.method === 'POST' && !r.suffix).body)
    assert.equal(posted.cuisine, 'japanese')
    assert.equal(posted.rating, 4.5)
    assert.equal(posted.sort_order, -1)
    assert.equal(posted.distance_km, null)
    assert.equal(posted.duration_min, null)
    assert.equal(await page.locator('.pl-form').count(), 0)
    // Edit and deletion are each a single detail-header entry.
    await page.locator('.pl-write').click()
    await page.locator('#pl-title').fill('Edited English recommendation')
    if (lang === 'en' && width === 1440 && theme === 'light') {
      await page.locator('#pl-cover').setInputFiles({ name: 'wrong.gif', mimeType: 'image/gif', buffer: png })
      await page.getByText(T.coverWrongType, { exact: true }).waitFor()
      await page.locator('#pl-cover').setInputFiles({ name: 'cover.png', mimeType: 'image/png', buffer: png })
      // Every cover goes through the shared 16:9 crop step before it is kept.
      await page.locator('.crop-dialog .modal-footer .btn-primary').click()
      await page.locator('.crop-dialog').waitFor({ state: 'detached' })
      await page.locator('.pl-cover-preview img').waitFor()
      mocks.setCoverFails(true)
    }
    await page.locator('.pl-form button[type="submit"]').click()
    await page.locator('.pl-form').waitFor({ state: 'detached' })
    assert.equal(await page.locator('.pl-detail__title').innerText(), 'Edited English recommendation')
    if (lang === 'en' && width === 1440 && theme === 'light') {
      await page.getByText(T.coverFailed, { exact: true }).waitFor()
      mocks.setCoverFails(false)
    }
    await page.locator('.pl-delete').click()
    await page.locator('[role="dialog"]').waitFor()
    assert.equal(await page.locator('.pl-detail__title').innerText(), 'Edited English recommendation')
    await page.locator('[role="dialog"] .btn-danger').click()
    await page.waitForURL('**/places')
    await page.locator('.pl-card').first().waitFor()
    assert.equal(await page.locator('a[href="/places/created"]').count(), 0)
  }
  // Empty categories and all-empty state: one message, no empty headings.
  await context.route('**/api/places', route => route.fulfill({ contentType: 'application/json', body: JSON.stringify({ ok: true, categories, cuisines, places: [] }) }))
  await page.goto(`${base}/places`, { waitUntil: 'networkidle' })
  await page.getByText(T.empty, { exact: true }).waitFor()
  assert.equal(await page.locator('.pl-section').count(), 0)
  assert.equal(await page.locator('[role="dialog"]').count(), 0)
  assert.deepEqual(errors, [], `${tag}: page / console errors`)
  reports.push({ tag, heroWidth: detailLayout.heroWidth, detailWidth: detailLayout.detailWidth, indexColumns: indexLayout.columns, pageErrors: errors.length, consoleErrors: errors.length, status: 'PASS' })
  await context.close()
}

try {
  for (const theme of ['light', 'dark']) for (const lang of ['en', 'zh']) for (const width of [390, 1440]) for (const role of ['horizon', 'user']) {
    await run({ lang, width, role, theme })
    console.log(`PASS ${lang}/${width}/${role}/${theme}`)
  }
  await fs.writeFile(path.join(out, 'report.json'), JSON.stringify(reports, null, 2) + '\n')
  console.log(`Places UI: ${reports.length}/${reports.length} PASS; screenshots + contrast/layout/route/interaction report: ${out}`)
} finally { await browser.close(); await server.stop() }
