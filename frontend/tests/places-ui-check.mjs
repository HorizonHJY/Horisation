// Places route + interaction smoke: full Chromium, 390/1440 × en/zh × role × theme.
// Starts isolated Vite with the shared fake socket. Env: CHROME_PATH, PLAYWRIGHT_MODULE, TEST_URL, and
// SHOT_DIR (default: a temp folder; screenshots go in the PR, never in the repo). Contexts run four at a time.
import assert from 'node:assert/strict'
import fs from 'node:fs/promises'
import os from 'node:os'
import path from 'node:path'
import { pathToFileURL } from 'node:url'
import en from '../src/i18n/en.js'
import zh from '../src/i18n/zh.js'
import { verdictTier, weightedScore } from '../src/lib/rating.js'
import { ensureServer } from './smoke-lib.mjs'

if (!process.env.CHROME_PATH || !process.env.PLAYWRIGHT_MODULE) {
  throw new Error('Set CHROME_PATH to full Chromium and PLAYWRIGHT_MODULE to the installed Playwright module')
}
const module = await import(path.isAbsolute(process.env.PLAYWRIGHT_MODULE) ? pathToFileURL(process.env.PLAYWRIGHT_MODULE).href : process.env.PLAYWRIGHT_MODULE)
const chromium = module.chromium ?? module.default?.chromium
const server = await ensureServer({ port: 5198 })
const base = server.base
const out = process.env.SHOT_DIR || path.join(os.tmpdir(), 'places-ui-check')
await fs.mkdir(out, { recursive: true })
const categories = ['restaurant', 'trail', 'guide'].map(slug => ({ slug }))
const cuisines = Object.keys(en.places.cuisine).map(slug => ({ slug }))
const rating_weights = { rating_value: 25, rating_taste: 50, rating_portion: 25 }
const cover = 'data:image/svg+xml,' + encodeURIComponent('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 800 450"><rect width="800" height="450" fill="#c9dccc"/><path d="M0 450 280 100 510 450M300 450 620 70 800 450" fill="#416550"/><path d="m300 450 120-180 60 180" fill="#e4d4b7"/></svg>')
const make = (id, category, extra = {}) => ({
  id, category, cuisine: category === 'restaurant' ? 'chinese' : null, title: `English place ${id}`,
  subtitle: 'St. Louis · An English-only recommendation', summary: 'An English summary.', body: 'First line\nSecond line',
  cover_url: null, address: '123 Main Street #4, St. Louis', price_per_person: null, top_dishes: [],
  rating: null, rating_value: null, rating_taste: null, rating_portion: null,
  distance_km: null, duration_min: null, difficulty: null, published: 1,
  created_at: '2026-12-10T12:00:00Z', comments: [], ...extra,
})
// Stands in for the server: the host's score counts as five people, each comment as one.
const serve = p => {
  const host_score = (p.category === 'restaurant' ? weightedScore(p, rating_weights) : null) ?? p.rating
  const { comments, ...place } = p, all = comments.map(c => c.score)
  return { ...place, host_score, comment_count: all.length,
    score: host_score == null ? null : (5 * host_score + all.reduce((a, b) => a + b, 0)) / (5 + all.length) }
}
// Likes first, then newest: the order the server sends.
const comment = (n, likes, extra = {}) => ({ id: `n${n}`, username: `member${n}`, display_name: `Member ${n}`, avatar_url: null, score: 5,
  text: `Comment ${n}`, created_at: '2026-12-10T12:00:00Z', updated_at: '2026-12-10T12:00:00Z', likes, dislikes: 0, my_vote: 0, ...extra })
const initial = [
  // Given out of order on purpose: the page sorts by total.
  make('c4', 'restaurant', { created_at: '2026-12-20T12:00:00Z' }),
  make('c3', 'restaurant', { rating_taste: 0 }),
  make('c2', 'restaurant', { title: 'The Old Market Street Hand-Pulled Noodle House', rating: 3.5, price_per_person: 12 }),
  make('c1', 'restaurant', { rating_value: 4.5, rating_taste: 5, rating_portion: 4, price_per_person: 1250 }),
  make('c0', 'restaurant', { rating_value: 4, rating_taste: 5, price_per_person: 25, cover_url: cover,
    comments: [comment(1, 3), comment(2, 2, { text: 'Two\nlines' }), comment(3, 1, { score: 4.5 }), comment(4, 0)],
    top_dishes: ['Soup dumplings', 'Dan dan noodles', 'A dish with a rather long English name that needs all sixty.'] }),
  make('j0', 'restaurant', { cuisine: 'japanese' }),
  make('draft', 'restaurant', { cuisine: 'other', published: 0 }),
  make('trail', 'trail', { cover_url: cover, distance_km: 3.5, duration_min: 60, difficulty: 'moderate', rating: 4.5 }),
  make('guide', 'guide', { title: 'A very long English guide title that still fits the eighty character title limit' }),
]
const png = Buffer.from('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+jv1sAAAAASUVORK5CYII=', 'base64')
const reports = []
const browser = await chromium.launch({ headless: true, executablePath: process.env.CHROME_PATH })

async function setup(context, { lang, role }) {
  let rows = structuredClone(initial)
  let coverFails = false
  const me = role === 'horizon' ? 'curator' : 'reader'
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
      ok: true, logged_in: true, local_dev: false, user: { username: me, display_name: 'Reader', role, lang },
    })
    if (pathname === '/api/friends/notifications') return reply(route, { ok: true, unread: { total: 0, by_friend: {} }, friend_requests: [], contact_requests: [] })
    if (pathname === '/api/moderation/reports') { requests.push({ method, suffix: pathname, body: req.postData() }); return reply(route, { ok: true }) }
    if (!pathname.startsWith('/api/places')) return reply(route, { ok: true })
    const suffix = pathname.slice('/api/places'.length)
    requests.push({ method, suffix, body: req.postData() })
    if (suffix === '/categories') return reply(route, { ok: true, categories, cuisines, rating_weights })
    if (!suffix && method === 'GET') return reply(route, { ok: true, categories, cuisines, rating_weights, places: rows.filter(p => role === 'horizon' || p.published).map(serve) })
    if (!suffix && method === 'POST') {
      const place = make('created', req.postDataJSON().category, req.postDataJSON())
      rows.push(place)
      return reply(route, { ok: true, place: serve(place) }, 201)
    }
    const [, id, action, sub] = suffix.split('/')
    if (id === 'comments') {
      const place = rows.find(p => p.comments.some(c => c.id === action)), c = place.comments.find(c => c.id === action)
      if (sub === 'votes') return reply(route, { ok: true, votes: [{ username: 'member2', display_name: 'Member 2', avatar_url: null, value: 1 }] })
      if (sub === 'vote') {
        const { value } = req.postDataJSON()
        c.likes += (value === 1) - (c.my_vote === 1); c.dislikes += (value === -1) - (c.my_vote === -1); c.my_vote = value
        return reply(route, { ok: true, comment: c })
      }
      place.comments = place.comments.filter(x => x !== c)
      return reply(route, { ok: true, place: serve(place), comments: place.comments })
    }
    const row = rows.find(p => p.id === id)
    if (!row || (!row.published && role !== 'horizon')) return reply(route, { ok: false, code: 'PLACE_NOT_FOUND' }, 404)
    if (action === 'cover') {
      if (coverFails) return reply(route, { ok: false, code: 'COVER_UPLOAD_FAILED' }, 502)
      row.cover_url = method === 'DELETE' ? null : cover
      return reply(route, { ok: true, place: serve(row) })
    }
    if (action === 'comment') {
      const mine = row.comments.find(c => c.username === me), sent = req.postDataJSON()
      if (row.category === 'restaurant') sent.score = weightedScore(sent, rating_weights) ?? mine.score
      if (mine) Object.assign(mine, sent)
      else row.comments.push(comment('mine', 0, { username: me, display_name: 'Reader', ...sent }))
      return reply(route, { ok: true, place: serve(row), comments: row.comments })
    }
    if (method === 'GET') return reply(route, { ok: true, place: serve(row), comments: row.comments })
    if (method === 'PUT') Object.assign(row, req.postDataJSON())
    if (method === 'DELETE') rows = rows.filter(p => p.id !== id)
    return reply(route, { ok: true, place: serve(row) })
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
    const text = [...document.querySelectorAll('.pl-page h1, .pl-page h2, .pl-count, .pl-filter .name, .pl-card__count, .pl-card__title, .pl-card__subtitle, .pl-card__badge, .pl-pill, .pl-subtitle, .pl-attributes, .pl-address, .stars__n, .star-input__n, .star-input__clear, .star-input small, .pl-rating__label, .pl-rating__parts li > span:first-child, .pl-rating__none, .pc h2 span, .pc b, .pc time, .pc p, .pc button, .pl-dishes li, .score-total__label, .score-total__none, .pl-form legend, .pl-dish label span, .pl-summary, .pl-body, .pl-form label, .pl-hint, .pl-page .btn, .pl-form .btn')]
      .filter(e => e.getClientRects().length && e.textContent.trim())
    // Stamps hang over the column's edge on purpose: into the page margin, never off the screen.
    const stamps = [...document.querySelectorAll('.verdict')]
    const offScreen = stamps.filter(e => e.getClientRects().length && (e.getBoundingClientRect().right > innerWidth || e.getBoundingClientRect().left < 0)).map(e => e.alt)
    const overflow = document.documentElement.scrollWidth > innerWidth + 1
    for (const e of stamps) e.style.display = 'none'
    const hero = document.querySelector('.pl-hero'), detail = document.querySelector('.pl-detail')
    const measured = {
      offScreen,
      heroWidth: hero?.getBoundingClientRect().width ?? null,
      detailWidth: detail?.clientWidth ?? null,
      root: !!document.querySelector('#root')?.textContent.trim(),
      overflow,
      clipped: [...document.querySelectorAll('.pl-page, .pl-form, .pl-card')].filter(e => {
        const r = e.getBoundingClientRect(); return r.left < -1 || r.right > innerWidth + 1 || e.scrollWidth > e.clientWidth + 1
      }).map(e => e.className),
      lowContrast: text.map(e => ({ text: e.textContent.trim().slice(0, 50), ratio: +contrast(e).toFixed(2) })).filter(e => e.ratio < 4.5),
      columns: document.querySelector('.pl-shelves') ? getComputedStyle(document.querySelector('.pl-shelves')).gridTemplateColumns.split(' ').length : null,
    }
    for (const e of stamps) e.style.display = ''
    return measured
  })
  assert.deepEqual(result.offScreen, [], `${label}: a stamp leaves the screen`)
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
  const tag = `${lang}-${width}-${role}-${theme}`, dict = lang === 'zh' ? zh : en, T = dict.places
  const aria = (label, n) => dict.rating.aria.replace('{label}', label).replace('{n}', n)
  const context = await browser.newContext({ viewport: { width, height: width === 390 ? 844 : 900 }, hasTouch: width === 390, serviceWorkers: 'block' })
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
  await page.locator('.fun-card').first().waitFor()
  assert.equal(await page.locator('[role="dialog"]').count(), 0, `${tag}: form starts closed`)
  assert.equal(await page.locator('.pl-write').count(), role === 'horizon' ? 1 : 0)
  assert.equal(await page.locator('.pl-delete, .pl-card').count(), 0)
  assert.deepEqual(await page.locator('.fun-card').evaluateAll(nodes => nodes.map(e => e.getAttribute('href'))), ['restaurant', 'trail', 'guide'].map(s => `/places/c/${s}`))
  assert.deepEqual((await page.locator('.fun-card').allInnerTexts()).map(s => s.replace(/\s+/g, ' ').trim()),
    [`${T.cat.restaurant} ${role === 'horizon' ? 7 : 6}`, `${T.cat.trail} 1`, `${T.cat.guide} 1`])
  assert.ok(await page.locator('.fun-card img').evaluateAll(nodes => nodes.every(e => e.naturalWidth === 960)), `${tag}: section pictures load`)
  await layout(page, `${tag}/landing`)
  await page.screenshot({ path: path.join(out, `${tag}-landing.png`), fullPage: true })
  // A section: restaurants by cuisine, all of them or one.
  await page.locator('a[href="/places/c/restaurant"]').click()
  await page.locator('.pl-card').first().waitFor()
  assert.equal(await page.locator('.pl-page h1').innerText(), T.cat.restaurant)
  const shelves = role === 'horizon' ? ['chinese', 'japanese', 'other'] : ['chinese', 'japanese']
  const shown = () => page.locator('[data-cuisine]').evaluateAll(nodes => nodes.map(e => e.dataset.cuisine))
  assert.deepEqual(await shown(), shelves)
  assert.deepEqual(await page.locator('.pl-filter label').allInnerTexts(), [T.all, ...shelves.map(c => T.cuisine[c])])
  assert.equal((await page.locator('[data-cuisine="chinese"] h2').innerText()).replace(/\s+/g, ' '), `${T.cuisine.chinese} 5`)
  await page.locator('.pl-filter label').nth(2).click()
  assert.deepEqual(await shown(), ['japanese'])
  assert.equal(new URL(page.url()).search, '?cuisine=japanese')
  await page.locator('.pl-filter label').first().click()
  assert.deepEqual(await shown(), shelves)
  // Best total first, unrated last; the number is rounded, the order is not.
  assert.deepEqual(await page.locator('[data-cuisine="chinese"] .pl-card').evaluateAll(nodes => nodes.map(e => e.getAttribute('href').split('/').pop())), ['c0', 'c1', 'c2', 'c3', 'c4'])
  assert.deepEqual(await page.locator('[data-cuisine="chinese"] .stars__n').allInnerTexts(), ['4.8', '4.6', '3.5', '0.0'])
  assert.deepEqual(await page.locator('.pl-card__count').allInnerTexts().then(a => a.map(s => s.trim().split(/\s+/).pop())), ['4'])
  assert.equal(await page.locator('a[href="/places/c0"] .pl-card__badge').innerText(), T.perPerson.replace('{n}', '25'))
  assert.equal(await page.locator('a[href="/places/c0"] .stars .visually-hidden').textContent(), aria(T.total, '4.8'))
  // The verdict is Chinese only.
  const stamps = scope => page.locator(`${scope} .verdict`).evaluateAll(nodes => nodes.map(e => [e.alt, e.complete && e.naturalWidth]))
  const words = (...scores) => lang === 'zh' ? scores.map(n => [T.verdict[verdictTier(n)], 384]) : []
  const covered = () => page.evaluate(() => {   // words or controls under a stamp, by the box of the words themselves
    const hit = []
    for (const stamp of document.querySelectorAll('.verdict')) {
      const s = stamp.getBoundingClientRect(), card = stamp.closest('.pl-card, .pl-rating, .pc li, .score-total')
      const inset = s.width * .14   // the corners of a tilted round stamp's box are empty
      for (const e of card.querySelectorAll('.pl-card__title, .pl-card__count, b, time, p, button, .stars__svg, .stars__n, .star-input__row, .score-total__label, .pl-rating__label, li > span:not(.stars)')) {
        const range = document.createRange(); range.selectNodeContents(e)
        for (const r of e.matches('button, svg') ? [e.getBoundingClientRect()] : range.getClientRects()) {
          if (r.width && r.right > s.left + inset && r.left < s.right - inset && r.bottom > s.top + inset && r.top < s.bottom - inset) hit.push(e.className || e.tagName)
        }
      }
    }
    return hit
  })
  // Every scored card has its stamp; a phone switches between two and one to a row, and remembers it.
  const listed = async columns => {
    await page.waitForFunction(() => [...document.querySelectorAll('.verdict')].every(e => e.naturalWidth))
    assert.equal((await layout(page, `${tag}/index-${columns}`)).columns, columns, `${tag}: expected ${columns} columns`)
    assert.deepEqual(await stamps('.pl-card'), words(4.8, 4.6, 3.5, 0))
    assert.deepEqual(await covered(), [], `${tag}: a stamp covers something in the list`)
  }
  const columnsButton = page.locator('.pl-columns')
  if (width === 390) {
    await listed(2)
    assert.equal(await columnsButton.innerText(), '')
    const box = await columnsButton.boundingBox()
    assert.ok(box.width >= 44 && box.height >= 44, `${tag}: column button too small`)
    await page.getByRole('button', { name: T.oneColumn, exact: true }).click()
    await listed(1)
    await page.screenshot({ path: path.join(out, `${tag}-index-one.png`), fullPage: true })
    await page.reload()
    await page.locator('.pl-card').first().waitFor()
    await listed(1)
    await page.getByRole('button', { name: T.twoColumns, exact: true }).click()
    await listed(2)
  } else {
    await listed(3)
    assert.equal(await columnsButton.isVisible(), false)
    for (const narrow of [660, 1024]) {   // no button either
      await page.setViewportSize({ width: narrow, height: 900 })
      await listed(narrow === 660 ? 2 : 3)
      assert.equal(await columnsButton.isVisible(), false)
    }
    await page.setViewportSize({ width, height: 900 })
  }
  await page.screenshot({ path: path.join(out, `${tag}-index.png`), fullPage: true })
  // Reader primary action: card navigation.
  await page.locator('a[href="/places/c0"]').click()
  await page.locator('.pl-detail__title').waitFor()
  assert.equal(new URL(page.url()).pathname, '/places/c0')
  assert.equal(await page.locator('.pl-detail__title').innerText(), 'English place c0')
  assert.ok((await page.locator('.pl-badges').innerText()).includes(T.perPerson.replace('{n}', '25')))
  const map = page.locator('.pl-attributes a')
  assert.equal(await map.count(), 1, 'the address is the only link: no external link')
  assert.equal(await map.getAttribute('href'), 'https://www.google.com/maps/search/?api=1&query=123%20Main%20Street%20%234%2C%20St.%20Louis')
  assert.equal(await map.getAttribute('target'), '_blank')
  assert.ok((await map.getAttribute('rel')).includes('noopener'))
  assert.ok((await map.boundingBox()).height >= 44)
  assert.deepEqual(await page.locator('.pl-rating .stars .visually-hidden').allTextContents(),
    [aria(T.total, '4.8'), aria(T.part.rating_value, '4.0'), aria(T.part.rating_taste, '5.0')])
  assert.equal(await page.locator('.pl-rating__none').innerText(), dict.rating.none)
  assert.equal(await page.locator('.pl-dishes li').count(), 3)
  await page.screenshot({ path: path.join(out, `${tag}-restaurant.png`), fullPage: true })
  if (width === 390) {   // phone on its side: between the phone and desktop rating layouts
    await page.setViewportSize({ width: 660, height: 390 })
    await layout(page, `${tag}/detail-660`)
    assert.deepEqual(await page.locator('.pl-rating__parts, .pl-rating__parts li').evaluateAll(nodes => nodes.filter(e => e.scrollWidth > e.clientWidth + 1 || e.getBoundingClientRect().right > e.closest('.pl-rating').getBoundingClientRect().right).map(e => e.className)), [], `${tag}: rating clipped at 660`)
    await page.setViewportSize({ width, height: 844 })
  }
  assert.equal(await page.locator('.pl-write').count(), role === 'horizon' ? 1 : 0)
  assert.equal(await page.locator('.pl-delete').count(), role === 'horizon' ? 1 : 0)
  await layout(page, `${tag}/detail`)
  await page.waitForFunction(() => [...document.querySelectorAll('.verdict')].every(e => e.naturalWidth))
  assert.deepEqual(await stamps('.pl-rating'), words(4.8))
  assert.deepEqual(await stamps('.pc li'), words(5, 5, 4.5))
  assert.deepEqual(await covered(), [], `${tag}: a stamp covers something`)
  // Comments: three show, the rest fold; one vote each way, then none.
  const items = page.locator('.pc li'), C = T.comments
  assert.equal(await items.count(), 3)
  await page.locator('.pc-fold').click()
  assert.equal(await items.count(), 4)
  await page.locator('.pc-fold').click()
  assert.equal(await items.count(), 3)
  const vote = n => items.first().locator('.pc-votes-row button').nth(n)
  const pressed = async () => [await vote(0).getAttribute('aria-pressed'), await vote(1).getAttribute('aria-pressed'), (await vote(0).innerText()).trim(), (await vote(1).innerText()).trim()]
  await vote(0).click(); await page.waitForFunction(() => document.querySelector('.pc li [aria-pressed="true"]'))
  assert.deepEqual(await pressed(), ['true', 'false', '4', ''])
  await vote(1).click(); await page.waitForFunction(() => document.querySelectorAll('.pc li:first-child .pc-votes-row button')[1].ariaPressed === 'true')
  assert.deepEqual(await pressed(), ['false', 'true', '3', '1'])
  await vote(1).click(); await page.waitForFunction(() => !document.querySelector('.pc li [aria-pressed="true"]'))
  assert.deepEqual(await pressed(), ['false', 'false', '3', ''])
  // Report: a reason, then done. Only the host sees who voted, and can delete.
  const open = async (item, icon) => { const more = item.locator('.fr-more__btn'); await more.evaluate(e => e.scrollIntoView({ block: 'center' })); await more.click(); await page.locator('.fr-menu__item').filter({ has: page.locator(icon) }).click() }
  await items.first().locator('.fr-more__btn').click()
  assert.equal(await page.locator('.fr-menu__item').count(), role === 'horizon' ? 3 : 1)
  await page.keyboard.press('Escape')
  await open(items.first(), '.fa-flag')
  await page.locator('[role="dialog"] input[type="radio"]').first().check()
  await page.locator('[role="dialog"] .btn-danger').click()
  await page.getByText(dict.moderation.report.done, { exact: true }).waitFor()
  assert.deepEqual(JSON.parse(mocks.requests.find(r => r.suffix === '/api/moderation/reports').body), { target_type: 'place_comment', target_id: 'n1', reason: 'spam' })
  if (role === 'horizon') {
    await open(items.first(), '.fa-users')
    await page.locator('.pc-votes p').waitFor()
    assert.ok((await page.locator('.pc-votes p').innerText()).endsWith('Member 2'))
    await page.locator('[role="dialog"] .btn-close').click()
  }
  // Write: a score and words are both needed; then the row edits it, and deleting frees it.
  await page.locator('.pc-write').click()
  const post = page.locator('.pc-form .btn-primary')
  await page.locator('.pc-form textarea').fill('Worth the trip')
  assert.ok(await post.isDisabled(), `${tag}: no score, no post`)
  await page.locator('#pc-rating_value').press('Home')
  await page.locator('#pc-rating_taste').press('End')
  assert.ok(await post.isDisabled(), `${tag}: a part is missing`)
  assert.deepEqual(await stamps('.pc-form'), [])
  await page.locator('#pc-rating_portion').press('End')
  assert.equal(await page.locator('.pc-form output .stars__n').innerText(), '3.8')
  // The press: at its largest it still fits the screen (or the page would jump sideways), and reduced motion has none.
  const press = () => page.locator('.pc-form .verdict').evaluateAll(nodes => nodes.map(e => {
    e.style.animation = 'none'; void e.offsetWidth; e.style.animation = ''
    const [a] = e.getAnimations(); if (!a) return 'still'
    a.pause(); a.currentTime = 0
    const fits = document.documentElement.scrollWidth <= innerWidth
    a.finish(); return fits ? 'fits' : 'too wide'
  }))
  assert.deepEqual(await press(), words(3.8).map(() => 'fits'), `${tag}: the press`)
  await page.emulateMedia({ reducedMotion: 'reduce' })
  assert.deepEqual(await press(), words(3.8).map(() => 'still'), `${tag}: the press, reduced motion`)
  await page.emulateMedia({ reducedMotion: 'no-preference' })
  await page.waitForFunction(() => [...document.querySelectorAll('.verdict')].every(e => e.naturalWidth))
  assert.deepEqual(await stamps('.pc-form'), words(3.8))
  await layout(page, `${tag}/comment-form`)
  assert.deepEqual(await covered(), [], `${tag}: the form's stamp covers something`)
  await post.click()
  await page.locator('.pc-write').waitFor()
  assert.ok((await page.locator('.pc-write').innerText()).trim().endsWith(C.editMine))
  assert.equal((await page.locator('.pc h2 span').innerText()), '5')
  const mine = items.filter({ hasText: 'Worth the trip' })
  assert.ok(await mine.locator('.pc-votes-row button').first().isDisabled(), `${tag}: no vote on your own`)
  const sent = JSON.parse(mocks.requests.find(r => r.suffix === '/c0/comment').body)
  assert.deepEqual([sent.rating_value, sent.rating_taste, sent.rating_portion], [0, 5, 5])
  assert.equal(await mine.locator('.stars__n').innerText(), '3.8')
  assert.deepEqual(await stamps('.pc li:last-child'), words(3.8))
  await page.screenshot({ path: path.join(out, `${tag}-comments.png`), fullPage: true })
  await open(mine, '.fa-trash')
  await page.locator('[role="dialog"] .btn-danger').click()
  await mine.waitFor({ state: 'detached' })
  assert.ok((await page.locator('.pc-write').innerText()).trim().endsWith(C.write))
  // Direct link, independent of index-page navigation / state.
  await page.goto(`${base}/places/c/trail`, { waitUntil: 'networkidle' })
  await page.locator('.pl-card').waitFor()
  assert.equal((await stamps('.pl-card')).length, words(4.5).length)
  assert.deepEqual(await covered(), [], `${tag}: a stamp covers something in the trails`)
  assert.equal(await columnsButton.count(), 0, 'only the restaurants switch columns')
  await page.goto(`${base}/places/trail`, { waitUntil: 'networkidle' })
  await page.locator('.pl-detail__title').waitFor()
  assert.equal(await page.locator('.pl-detail__title').innerText(), 'English place trail')
  assert.ok((await page.locator('.pl-attributes').innerText()).includes('3.5'))
  assert.equal(await page.locator('.pl-hero img').count(), 1)
  assert.equal(await page.locator('.pl-rating .stars .visually-hidden').textContent(), aria(T.total, '4.5'))
  assert.equal(await page.locator('.pl-rating__parts, .pl-dishes').count(), 0)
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
    await page.locator('.back-button, .pl-page a[href="/places"]:visible').click()
    await page.locator('.pl-write').click()
    await page.locator('.pl-form').waitFor()
    assert.equal(await page.locator('.modal-lg').count(), 1)
    await page.locator('#pl-title').fill('Created English recommendation')
    await page.locator('#pl-category').selectOption('trail')
    assert.equal(await page.locator('#pl-cuisine').count(), 0)
    const sections = () => page.locator('.pl-fieldset').evaluateAll(nodes => nodes.map(e => e.dataset.section))
    assert.deepEqual(await sections(), ['basics', 'route', 'rating', 'content', 'publish'])
    assert.equal(await page.locator('#pl-price_per_person, #pl-rating_taste, #pl-dish-0, #pl-link_url, #pl-sort_order').count(), 0)
    await page.locator('#pl-rating').press('ArrowRight')
    await page.locator('#pl-distance_km').fill('2.5')
    await page.locator('#pl-duration_min').fill('45')
    await page.locator('#pl-difficulty').selectOption('easy')
    await page.locator('#pl-category').selectOption('restaurant')
    await page.locator('#pl-cuisine').selectOption('japanese')
    assert.equal(await page.locator('#pl-title').inputValue(), 'Created English recommendation')
    await page.locator('#pl-category').selectOption('guide')
    assert.equal(await page.locator('#pl-cuisine, #pl-address, #pl-difficulty').count(), 0)
    assert.deepEqual(await sections(), ['basics', 'rating', 'content', 'publish'])
    await page.locator('#pl-category').selectOption('restaurant')
    assert.deepEqual(await sections(), ['basics', 'location', 'rating', 'dishes', 'content', 'publish'])
    assert.equal(await page.locator('#pl-link_url, #pl-sort_order, #pl-rating').count(), 0)
    await page.locator('#pl-address').fill('8 Olive Blvd')
    await page.locator('#pl-price_per_person').fill('30')
    const taste = page.locator('#pl-rating_taste'), total = page.locator('.score-total output')
    const stars = key => page.locator('.star-input__stars').filter({ has: page.locator(`#pl-${key}`) })
    const click = async (key, value) => {   // the middle of that half star
      const box = await stars(key).boundingBox()
      await stars(key).click({ position: { x: box.width * (value - .25) / 5, y: box.height / 2 } })
    }
    assert.equal(await taste.getAttribute('aria-valuetext'), dict.rating.none)
    assert.equal(await total.innerText(), dict.rating.none)
    // Pointer: halves, and a lone half star clicked again is 0.
    await click('rating_taste', 4.5)
    assert.equal(await taste.inputValue(), '4.5')
    assert.equal(await taste.getAttribute('aria-valuetext'), dict.rating.value.replace('{n}', '4.5'))
    await click('rating_taste', .5); await click('rating_taste', .5)
    assert.equal(await taste.inputValue(), '0')
    assert.equal(await total.locator('.stars__n').innerText(), '0.0')
    // Keyboard: arrows step by half, End is 5, Delete empties.
    await taste.press('End'); await taste.press('ArrowLeft')
    assert.equal(await taste.inputValue(), '4.5')
    await taste.press('Delete')
    assert.equal(await taste.getAttribute('aria-valuetext'), dict.rating.none)
    await taste.press('Home')
    assert.equal(await total.locator('.visually-hidden').textContent(), aria(T.score, '0.0'))
    await click('rating_taste', 5); await click('rating_value', 4)
    assert.equal(await total.locator('.stars__n').innerText(), '4.7')
    await click('rating_portion', 2)
    assert.equal(await total.locator('.stars__n').innerText(), '4.0')
    // The clear button empties one part and hands focus back to its stars.
    await page.getByRole('button', { name: dict.rating.clearAria.replace('{label}', T.part.rating_portion) }).click()
    assert.equal(await page.evaluate(() => document.activeElement.id), 'pl-rating_portion')
    assert.equal(await total.locator('.stars__n').innerText(), '4.7')
    await page.locator('#pl-dish-0').fill('Soup dumplings')
    await page.locator('#pl-dish-2').fill('Iced tea')
    await page.mouse.move(0, 0)
    await layout(page, `${tag}/form`)
    if (width === 390) {   // the narrowest phone still fits stars, number and Clear on one row
      await page.setViewportSize({ width: 320, height: 700 })
      await layout(page, `${tag}/form-320`)
      const row = await page.locator('.star-input__row').first().evaluate(e => [e.scrollWidth, e.clientWidth])
      assert.ok(row[0] <= row[1], `${tag}: rating row overflows at 320 ${row}`)
      await page.setViewportSize({ width, height: 844 })
    }
    await page.locator('.modal-body').evaluate(e => { e.scrollTop = 0 })
    await page.screenshot({ path: path.join(out, `${tag}-form.png`) })
    await page.locator('[data-section="rating"]').evaluate(e => e.scrollIntoView({ block: 'start' }))
    await page.screenshot({ path: path.join(out, `${tag}-form-rating.png`) })
    await page.locator('.pl-form button[type="submit"]').click()
    await page.waitForURL('**/places/created')
    await page.locator('.pl-detail__title').waitFor()
    const posted = JSON.parse(mocks.requests.find(r => r.method === 'POST' && !r.suffix).body)
    assert.equal(posted.cuisine, 'japanese')
    assert.deepEqual([posted.rating_value, posted.rating_taste, posted.rating_portion, posted.price_per_person], [4, 5, null, 30])
    assert.deepEqual(posted.top_dishes, ['Soup dumplings', 'Iced tea'])
    for (const key of ['rating', 'score', 'link_url', 'sort_order', 'price_level', 'dishes']) assert.ok(!(key in posted), `posted ${key}`)
    assert.equal(posted.distance_km, null)
    assert.equal(posted.duration_min, null)
    assert.equal(await page.locator('.pl-form').count(), 0)
    // Edit and deletion are each a single detail-header entry.
    await page.locator('.pl-write').click()
    assert.equal(await page.locator('.modal').evaluate(e => e.clientWidth), width, `${tag}: edit dialog backdrop covers the page`)
    assert.equal(await page.locator('#pl-rating_taste').inputValue(), '5')
    assert.equal(await page.locator('#pl-dish-1').inputValue(), 'Iced tea')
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
    await page.waitForURL('**/places/c/restaurant')
    await page.locator('.pl-card').first().waitFor()
    assert.equal(await page.locator('a[href="/places/created"]').count(), 0)
  }
  // Empty categories and all-empty state: one message, no empty headings.
  await context.route('**/api/places', route => route.fulfill({ contentType: 'application/json', body: JSON.stringify({ ok: true, categories, cuisines, places: [] }) }))
  await page.goto(`${base}/places`, { waitUntil: 'networkidle' })
  await page.getByText(T.empty, { exact: true }).waitFor()
  assert.equal(await page.locator('.fun-card').count(), 0)
  assert.equal(await page.locator('[role="dialog"]').count(), 0)
  assert.deepEqual(errors, [], `${tag}: page / console errors`)
  reports.push({ tag, heroWidth: detailLayout.heroWidth, detailWidth: detailLayout.detailWidth, pageErrors: errors.length, consoleErrors: errors.length, status: 'PASS' })
  await context.close()
}

try {
  const jobs = []
  for (const theme of ['light', 'dark']) for (const lang of ['en', 'zh']) for (const width of [390, 1440]) for (const role of ['horizon', 'user']) jobs.push({ lang, width, role, theme })
  await Promise.all(Array.from({ length: 4 }, async () => {
    for (let job; (job = jobs.shift());) { await run(job); console.log(`PASS ${job.lang}/${job.width}/${job.role}/${job.theme}`) }
  }))
  await fs.writeFile(path.join(out, 'report.json'), JSON.stringify(reports, null, 2) + '\n')
  console.log(`Places UI: ${reports.length}/${reports.length} PASS; screenshots + contrast/layout/route/interaction report: ${out}`)
} finally { await browser.close(); await server.stop() }
