// Places bulk import: paste → preview → add, 390/1440 × zh/en × light/dark, API mocked.
// Env: see smoke-lib.mjs, plus SHOT_DIR (default: a temp folder; never in the repo).
import assert from 'node:assert/strict'
import fs from 'node:fs/promises'
import os from 'node:os'
import path from 'node:path'
import en from '../src/i18n/en.js'
import zh from '../src/i18n/zh.js'
import { USER, VIEWPORTS, collectErrors, ensureServer, json, launchBrowser, loadPlaywright, mockApi, quietInit } from './smoke-lib.mjs'

const TEXT = `Lulu Seafood | 中餐 | 8224 Olive Blvd, St. Louis, MO 63132
Nudo House ｜ 泰越 ｜ 11423 Olive Blvd, St. Louis, MO 63141
Pappy's Smokehouse | 美式 | 3106 Olive St, St. Louis, MO 63103
Mai Lee | 泰越 | 8396 Musick Memorial Dr, St. Louis, MO 63144
Drunken Fish | 寿司 | 1 Maryland Plaza, St. Louis, MO 63108
Blueprint Coffee | 早午餐咖啡 | 6225 Delmar Blvd, St. Louis, MO 63130`
const place = (id, title, cuisine, address) => ({ id, category: 'restaurant', cuisine, title, subtitle: '', summary: '', body: '',
  address, cover_url: null, top_dishes: [], score: null, rating: null, published: 1, created_at: '2026-12-10T12:00:00Z' })
const ENUMS = { ok: true, categories: ['restaurant', 'trail', 'guide'].map(slug => ({ slug })), cuisines: Object.keys(en.places.cuisine).map(slug => ({ slug })),
  rating_weights: { rating_value: 25, rating_taste: 50, rating_portion: 25 } }
const LISTED = place('listed', 'Mai Lee', 'thai_viet', '8396 Musick Memorial Dr, St. Louis, MO 63144')
// What the server answers for a text (tests/test_places_import.py covers the real rules).
const SLUGS = Object.fromEntries(Object.entries(zh.places.cuisine).map(([slug, label]) => [label, slug]))
const read = (text, places) => text.split('\n').filter(Boolean).map((line, n) => {
  const [title, label, address = ''] = line.split(/[|｜]/).map(part => part.trim()), cuisine = SLUGS[label]
  if (!cuisine) return { line: n + 1, text: line, status: 'error', code: 'BAD_CUISINE' }
  return { line: n + 1, text: line, title, cuisine, address, status: places.some(p => p.title === title) ? 'skipped' : 'new' }
})

const { chromium } = await loadPlaywright()
const server = await ensureServer({ port: 5203 })
const browser = await launchBrowser(chromium)
const out = process.env.SHOT_DIR || path.join(os.tmpdir(), 'places-import-check')
await fs.mkdir(out, { recursive: true })

async function run({ lang, width, theme, role = 'horizon' }) {
  const tag = `${lang}-${width}-${theme}`, T = (lang === 'zh' ? zh : en).places.import
  const context = await browser.newContext({ viewport: VIEWPORTS[width], hasTouch: width === 390, isMobile: width === 390 })
  const places = [LISTED]
  let saves = 0
  await mockApi(context, { user: { ...USER, role, lang } })
  await context.route('**/api/places', json(() => ({ ...ENUMS, places })))
  await context.route('**/api/places/import', json(route => {
    const { text, save } = route.request().postDataJSON(), results = read(text, places)
    if (save && !saves++) return { ok: false, code: 'BAD_IMPORT', params: { max: 200 } }
    if (save) places.push(...results.filter(r => r.status === 'new').map(r => place(`new-${places.length}-${r.line}`, r.title, r.cuisine, r.address)))
    return { ok: true, results }
  }))
  const page = await context.newPage(), errors = collectErrors(page)
  await quietInit(page, lang, theme)
  const shot = name => page.screenshot({ path: path.join(out, `${tag}-${name}.png`) })
  const button = name => page.getByRole('button', { name, exact: true })
  const headings = () => page.locator('.pl-import h3').allInnerTexts()
  // It adds restaurants: on the first page and theirs, not in the other sections.
  for (const [route, shown] of [['/places', 1], ['/places/c/trail', 0], ['/places/c/restaurant', 1]]) {
    await page.goto(server.base + route, { waitUntil: 'networkidle' })
    await page.locator('.pl-count, .pl-empty').first().waitFor()
    assert.equal(await button(T.open).count(), role === 'horizon' ? shown : 0, `${role} import on ${route}`)
    if (role === 'horizon' && route === '/places') await shot('0-sections')
  }
  await page.locator('.pl-card').first().waitFor()
  if (role !== 'horizon') return context.close()
  const fits = async step => assert.deepEqual(await page.evaluate(() => [...document.querySelectorAll('html, .pl-header, .modal-content, .pl-import, .pl-import li')]
    .filter(e => e.scrollWidth > e.clientWidth + 1).map(e => e.className || e.tagName)), [], `${tag}/${step}: overflow`)
  await fits('entry'); await shot('1-entry')
  await button(T.open).click()
  assert.ok(await button(T.preview).isDisabled())
  await page.locator('.pl-import textarea').fill(TEXT)
  await fits('text'); await shot('2-text')
  await button(T.preview).click()
  await page.locator('.pl-import h3').first().waitFor()
  assert.deepEqual(await headings(), [`${T.group.error} 1`, `${T.group.skipped} 1`, `${T.group.new} 4`])
  assert.ok((await page.locator('.pl-import__problem').innerText()).startsWith(T.line.replace('{n}', '5')))
  assert.equal(places.length, 1, 'a preview adds nothing')
  await fits('preview'); await shot('3-preview')
  // A failed save shows its error at the top and keeps the focus in the dialog.
  await button(T.create.replace('{n}', '4')).click()
  await page.locator('.pl-import .alert').waitFor()
  await page.waitForFunction(() => document.querySelector('.pl-import').scrollTop === 0 && document.querySelector('.pl-import').contains(document.activeElement))
  await button(T.create.replace('{n}', '4')).click()
  await button(T.done).waitFor()
  assert.deepEqual(await headings(), [`${T.group.added} 4`, `${T.group.error} 1`, `${T.group.skipped} 1`])
  await fits('result'); await shot('4-result')
  // Only the wrong line is left to fix.
  await button(T.edit).click()
  assert.equal(await page.locator('.pl-import textarea').inputValue(), TEXT.split('\n')[4])
  await page.locator('.modal .btn-close').click()
  await page.locator('.pl-card').nth(4).waitFor()
  assert.equal(await page.locator('.pl-card').count(), 5, 'the list shows the new ones')
  await fits('list'); await shot('5-list')
  assert.deepEqual([errors.pageerrors, errors.consoleErrors], [[], []], `${tag}: page / console errors`)
  await context.close()
}

try {
  const jobs = [{ lang: 'en', width: 390, theme: 'light', role: 'admin' }]
  for (const theme of ['light', 'dark']) for (const lang of ['zh', 'en']) for (const width of [390, 1440]) jobs.push({ lang, width, theme })
  const total = jobs.length
  await Promise.all(Array.from({ length: 3 }, async () => { for (let job; (job = jobs.shift());) await run(job) }))
  console.log(`Places import: ${total}/${total} PASS; screenshots: ${out}`)
} finally { await browser.close(); await server.stop() }
