// Desktop polish gate (mocked API): Places / Groups list width, the Message
// Board composer row, the MBTI retake path and the My Listings action bar.
// en/zh at 390, 1440 and 1920. Env: CHROME_PATH, PLAYWRIGHT_MODULE, TEST_URL,
// SHOT_DIR, and SHOTS_ONLY=1 to take the pictures without asserting (used
// for the "before" set on the old code).
import assert from 'node:assert/strict'
import fs from 'node:fs/promises'
import os from 'node:os'
import path from 'node:path'
import en from '../src/i18n/en.js'
import zh from '../src/i18n/zh.js'
import { ME, collectErrors, ensureServer, json, launchBrowser, loadPlaywright, mockApi, printTable, quietInit } from './smoke-lib.mjs'

const OUT = process.env.SHOT_DIR || path.join(os.tmpdir(), 'hz-desktop-polish-shots')
const ASSERT = !process.env.SHOTS_ONLY
await fs.mkdir(OUT, { recursive: true })
const DICT = { en, zh }
const SIZES = { 390: { width: 390, height: 844 }, 1440: { width: 1440, height: 900 }, 1920: { width: 1920, height: 1080 } }
const check = (cond, msg) => { if (ASSERT) assert.ok(cond, msg) }

const cover = (w, h, fill) => 'data:image/svg+xml,' + encodeURIComponent(
  `<svg xmlns="http://www.w3.org/2000/svg" width="${w}" height="${h}" viewBox="0 0 ${w} ${h}"><rect width="${w}" height="${h}" fill="${fill}"/><circle cx="${w / 2}" cy="${h / 2}" r="${Math.min(w, h) / 3}" fill="#416550"/></svg>`)
const place = (id, category, extra = {}) => ({
  id, category, cuisine: category === 'restaurant' ? 'chinese' : null, title: `Forest Park place ${id}`,
  subtitle: 'St. Louis · A short English line about it', summary: 'Summary.', body: 'Body', cover_url: null,
  address: '1 Main Street', price_per_person: 25, rating: 4.5, score: 4.5, top_dishes: [], distance_km: null, duration_min: null,
  difficulty: null, published: 1, created_at: '2026-12-10T12:00:00Z', ...extra,
})
const PLACES = [
  ...Array.from({ length: 7 }, (_, n) => place(`c${n}`, 'restaurant', n === 1 ? { cover_url: cover(1600, 900, '#c9dccc') } : n === 2 ? { cover_url: cover(900, 1200, '#e7d3c0') } : {})),
  place('trail', 'trail', { cover_url: cover(1200, 1200, '#cfd8e6'), difficulty: 'moderate' }),   // a lone card in its section
]
const group = (n, extra = {}) => ({
  id: `g${n}`, name: `Weekend walking club ${n}`, owner: 'mia', owner_display: 'Mia', category: 'sports',
  description: 'Saturday mornings around Forest Park, coffee afterwards. Everyone is welcome to join.',
  my_status: n === 0 ? 'member' : 'none', visibility: 'public', join_policy: 'open', member_count: 12 + n, max_members: 50,
  cover_url: null, ...extra,
})
const GROUPS = [group(0, { cover_url: cover(1600, 900, '#c9dccc') }), group(1, { cover_url: cover(900, 1200, '#e7d3c0') }), ...Array.from({ length: 5 }, (_, n) => group(n + 2))]
const now = new Date().toISOString()
const listing = n => ({
  id: String(n), seller_username: ME, seller_display: 'Horizon', seller_avatar: null, title: `Desk lamp ${n}`,
  description: 'Warm light', price: 20 + n, original_price: null, category: 'furniture', condition: 'good',
  negotiable: false, contact: 'dm', images: [], delivery_type: 'pickup', pickup_available: true,
  delivery_available: false, delivery_fee: null, status: 'active', reserved_for: null, view_count: 3,
  click_count: 0, created_at: now, updated_at: now,
})
const mbtiResult = type => ({
  result: { id: 1, type, mode: 'short', visibility: 'private', counts: { E: 2, I: 3, S: 1, N: 4, T: 2, F: 3, J: 4, P: 1 }, created_at: now },
  type_card: { nick: '调停者', nick_en: 'Mediator', tag: '理想主义', tag_en: 'Idealist', desc: '描述', desc_en: 'Description',
    strengths: ['共情'], strengths_en: ['Empathy'], blind: ['拖延'], blind_en: ['Delay'], match: ['ENFJ'] },
})
const QUESTIONS = Array.from({ length: 2 }, (_, n) => ({ id: n, statement: `题目 ${n}`, statement_en: `Statement ${n}`,
  choices: [{ label: '甲', label_en: 'One', pole: 'E' }, { label: '乙', label_en: 'Two', pole: 'I' }] }))

const { chromium } = await loadPlaywright()
const server = await ensureServer({ port: 5196 })
const browser = await launchBrowser(chromium)
const rows = []
const box = l => l.boundingBox()
const px = (l, prop) => l.evaluate((el, p) => parseFloat(getComputedStyle(el)[p]), prop)

async function open(width, lang, routes) {
  const context = await browser.newContext({ viewport: SIZES[width], deviceScaleFactor: 1 })
  await mockApi(context)
  await routes(context)
  const page = await context.newPage()
  const errors = collectErrors(page)
  await quietInit(page, lang)
  return { context, page, errors }
}
const shot = (page, name, opts = {}) => page.screenshot({ path: path.join(OUT, name + '.png'), ...opts })
// Lazy covers below the fold have not been measured yet: load them all first.
const loadCovers = async (page, sel, n) => {
  await page.evaluate(() => document.querySelectorAll('img[loading="lazy"]').forEach(i => { i.loading = 'eager' }))
  if (ASSERT) await page.waitForFunction(([s, n]) => document.querySelectorAll(s + ' img.framed-photo--fit').length >= n, [sel, n], { timeout: 5000 })
}
const noOverflow = async page => check(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth + 1), 'no horizontal overflow')

try {
  for (const lang of ['zh', 'en']) for (const width of [390, 1440, 1920]) {
    const tag = `${lang}-${width}`
    const t = DICT[lang]
    const desktop = width >= 992

    // ── 1a. Places ────────────────────────────────────────────────────────
    {
      const { context, page, errors } = await open(width, lang, async c => {
        await c.route('**/api/places*', json({ ok: true, places: PLACES, categories: ['restaurant', 'trail', 'guide'].map(slug => ({ slug })),
          cuisines: Object.keys(en.places.cuisine).map(slug => ({ slug })) }))
      })
      await page.goto(server.base + '/places', { waitUntil: 'networkidle' })
      await page.locator('.pl-card').first().waitFor()
      const card = await box(page.locator('.pl-card').first())
      const lone = await box(page.locator('[data-category="trail"] .pl-card'))
      const grid = await box(page.locator('[data-category="trail"] .pl-grid'))
      const title = await px(page.locator('.pl-card__title').first(), 'fontSize')
      if (desktop) {
        check(card.width >= 320, `places card ${card.width}`)
        check(title >= 18, `places title ${title}`)
        check(lone.width >= 320 && lone.width < grid.width * 0.6, `lone place card ${lone.width} of ${grid.width}`)
        check(grid.width > width * 0.85, `places grid uses the content area: ${grid.width}`)
      } else check(Math.abs(card.width - grid.width) < 1, 'phone places card is full width')
      // #42: a cover of another shape is still shown whole.
      await loadCovers(page, '.pl-card', 2)
      check(await page.locator('.pl-card img.framed-photo--fit').count() >= 2, 'portrait and square place covers shown whole')
      check(await page.locator('.pl-card img.framed-photo:not(.framed-photo--fit):not(.framed-photo__bg)').count() === 1, '16:9 place cover fills')
      await noOverflow(page)
      await shot(page, `places-${tag}`)
      check(!errors.pageerrors.length, errors.pageerrors.join('\n'))
      rows.push({ view: `places ${tag}`, card: Math.round(card.width), lone: Math.round(lone.width), grid: Math.round(grid.width), font: title })
      await context.close()
    }
    if (desktop) {   // detail keeps its reading width
      const { context, page } = await open(width, lang, async c => {
        await c.route('**/api/places/*', json({ ok: true, place: PLACES[1], categories: [{ slug: 'restaurant' }], cuisines: [{ slug: 'chinese' }] }))
      })
      await page.goto(server.base + '/places/c1', { waitUntil: 'networkidle' })
      const detail = await box(page.locator('.pl-detail'))
      check(detail.width <= 880, `place detail ${detail.width}`)
      await context.close()
    }

    // ── 1b. Groups ────────────────────────────────────────────────────────
    for (const many of [true, false]) {
      const list = many ? GROUPS : GROUPS.slice(0, 1)
      const { context, page, errors } = await open(width, lang, async c => {
        await c.route('**/api/groups/categories', json({ ok: true, categories: [{ slug: 'sports', label: 'Sports', label_zh: '运动' }] }))
        await c.route('**/api/groups/lobby*', json({ ok: true, groups: list }))
      })
      await page.goto(server.base + '/groups', { waitUntil: 'networkidle' })
      await page.locator('.gr-card').first().waitFor()
      const card = await box(page.locator('.gr-card').first())
      const grid = await box(page.locator('.gr-grid'))
      const title = await px(page.locator('.gr-card__title').first(), 'fontSize')
      const desc = await px(page.locator('.gr-card__desc').first(), 'fontSize')
      if (desktop) {
        check(card.width >= 320, `group card ${card.width}`)
        check(title >= 18 && desc >= 15, `group type ${title}/${desc}`)
        check(grid.width > width * 0.85, `groups grid uses the content area: ${grid.width}`)
        if (!many) check(card.width < grid.width * 0.6, `a lone group card is not stretched: ${card.width}`)
      } else check(Math.abs(card.width - grid.width) < 1, 'phone group card is full width')
      if (many) {
        await loadCovers(page, '.gr-card', 1)
        check(await page.locator('.gr-card img.framed-photo--fit').count() === 1, 'portrait group cover shown whole')
        check(await page.locator('.gr-card img.framed-photo:not(.framed-photo--fit):not(.framed-photo__bg)').count() === 1, '16:9 group cover fills')
      }
      await noOverflow(page)
      await shot(page, `groups-${many ? 'many' : 'one'}-${tag}`)
      check(!errors.pageerrors.length, errors.pageerrors.join('\n'))
      rows.push({ view: `groups ${many ? 'many' : 'one'} ${tag}`, card: Math.round(card.width), grid: Math.round(grid.width), font: title })
      await context.close()
    }

    // ── 4. Market → My Listings bar ───────────────────────────────────────
    {
      const { context, page, errors } = await open(width, lang, async c => {
        await c.route('**/api/market/my/funnel', json({ ok: true, funnels: {} }))
        await c.route('**/api/market/my', json({ ok: true, listings: [1, 2, 3].map(listing) }))
        await c.route('**/api/market/categories*', json({ ok: true, categories: [{ slug: 'furniture', label: 'Furniture', label_zh: '家具', icon: 'fa-couch' }] }))
      })
      await page.goto(server.base + '/market?tab=mylistings', { waitUntil: 'networkidle' })
      const actions = page.locator('.market-mine-bar__actions button')
      await actions.first().waitFor()
      const filter = await box(page.locator('.market-mine-bar__filter'))
      const sizes = []
      for (let i = 0; i < 3; i++) {
        const b = await box(actions.nth(i))
        const font = await px(actions.nth(i).locator('.market-mine-bar__lbl'), 'fontSize')
        const icon = await box(actions.nth(i).locator('i')), lbl = await box(actions.nth(i).locator('.market-mine-bar__lbl'))
        sizes.push({ h: b.height, font })
        if (desktop) {
          check(b.height >= 40 && font >= 14, `action ${i}: ${b.height}px / ${font}px`)
          check(Math.abs(b.height - filter.height) < 0.6 && Math.abs(b.y - filter.y) < 0.6, 'actions match the filter pill')
          check(lbl.x > icon.x + icon.width - 1 && Math.abs((icon.y + icon.height / 2) - (lbl.y + lbl.height / 2)) < 3, 'icon and label in one row')
        } else check(lbl.y >= icon.y + icon.height - 1, 'phone keeps the label under the icon')
      }
      check((await box(page.locator('.market-mine-bar'))).height < 60, 'bar stays on one row')
      await noOverflow(page)
      await shot(page, `mine-bar-${tag}`, { clip: { x: 0, y: 0, width, height: Math.min(520, SIZES[width].height) } })
      check(!errors.pageerrors.length, errors.pageerrors.join('\n'))
      rows.push({ view: `mine bar ${tag}`, card: `${Math.round(sizes[0].h)}px`, font: sizes[0].font })
      await context.close()
    }
    if (width === 1920) continue   // items 2 and 3 are checked at 390 and 1440

    // ── 2. Message Board composer ─────────────────────────────────────────
    {
      const { context, page, errors } = await open(width, lang, async c => {
        await c.route('**/api/feedback/**', json({ ok: true, messages: [], total: 0, page: 1, per_page: 5, can_color: true, anon_left: 1,
          colors: [{ key: 'default' }, { key: 'plum' }, { key: 'blue' }] }))
      })
      await page.goto(server.base + '/feedback', { waitUntil: 'networkidle' })
      const trigger = page.locator('.fb-palette__trigger'), toggle = page.locator('.fb-anon-toggle')
      await toggle.waitFor()
      const compare = async state => {
        const a = await box(trigger), b = await box(toggle)
        check(Math.abs(a.y - b.y) < 0.6 && Math.abs(a.height - b.height) < 0.6, `${state}: colour ${a.y}/${a.height} vs anonymous ${b.y}/${b.height}`)
        return `${a.height}=${b.height}`
      }
      const off = await compare('off')
      await shot(page, `board-off-${tag}`, { clip: { x: 0, y: 0, width, height: 520 } })
      await toggle.click()
      check(await toggle.getAttribute('aria-pressed') === 'true', 'pressed')
      await compare('on')
      if (ASSERT) {
        assert.equal(await page.locator('.fb-anon-preview').count(), 0, 'preview block is gone')
        const ids = (await toggle.getAttribute('aria-describedby')).split(' ')
        for (const id of ids) {   // read by screen readers, not drawn
          const b = await box(page.locator('#' + id).locator('..'))
          assert.ok(b.width <= 1 && b.height <= 1, `#${id} is visually hidden`)
        }
        assert.equal((await page.locator('#' + ids[0]).textContent()).trim(), t.board.anonHint)
        assert.equal((await page.locator('#' + ids[1]).textContent()).trim(), t.board.anonColorHint)
        assert.ok(await page.locator('#' + (await trigger.getAttribute('aria-describedby'))).count(), 'disabled colour button still described')
        const [bg, surface] = await toggle.evaluate(el => [getComputedStyle(el).backgroundColor, getComputedStyle(el.closest('.card')).backgroundColor])
        assert.notEqual(bg, surface, 'pressed state is filled')
        assert.equal(await page.getByText(t.board.anonLeft_one ? t.board.anonLeft_one.replace('{count}', '1') : t.board.anonLeft.replace('{count}', '1'), { exact: true }).count(), 1, 'remaining count kept')
      }
      await shot(page, `board-on-${tag}`, { clip: { x: 0, y: 0, width, height: 520 } })
      check(!errors.pageerrors.length, errors.pageerrors.join('\n'))
      rows.push({ view: `board ${tag}`, card: off })
      await context.close()
    }

    // ── 3. MBTI retake ────────────────────────────────────────────────────
    {
      let submits = 0
      const { context, page, errors } = await open(width, lang, async c => {
        await c.route('**/api/mbti/me', json({ ok: true, ...mbtiResult('INFP'), history: [] }))
        await c.route('**/api/mbti/questions*', json({ ok: true, mode: 'short', questions: QUESTIONS }))
        await c.route('**/api/mbti/submit', json(() => { submits++; return { ok: true, ...mbtiResult('ENTJ') } }))
      })
      await page.goto(server.base + '/mbti', { waitUntil: 'networkidle' })
      const badge = page.locator('.mbti-result .mbti-badge--xl')
      await badge.waitFor()
      const retake = page.getByRole('button', { name: t.mbti.retake, exact: true })
      await retake.click()
      await page.locator('.mbti-intro').waitFor()
      await shot(page, `mbti-intro-${tag}`)
      if (ASSERT) {
        const back = page.getByRole('button', { name: t.mbti.backToResult })
        // start page → result
        await back.click()
        assert.equal(await badge.innerText(), 'INFP')
        // mid-quiz → result, nothing submitted
        await retake.click()
        await page.locator('.mbti-mode__card').first().click()
        await page.locator('.mbti-choice').first().click()
        await shot(page, `mbti-quiz-${tag}`)
        await back.click()
        assert.equal(await badge.innerText(), 'INFP')
        // quit → start page still offers the result
        await retake.click()
        await page.locator('.mbti-mode__card').first().click()
        await page.getByRole('button', { name: t.mbti.quit, exact: true }).click()
        assert.equal(await page.locator('.mbti-existing .mbti-badge').innerText(), 'INFP')
        assert.equal(submits, 0)
        // handing in replaces it
        await page.locator('.mbti-mode__card').first().click()
        for (let i = 0; i < QUESTIONS.length; i++) await page.locator('.mbti-choice').first().click()
        await badge.waitFor()
        assert.equal(await badge.innerText(), 'ENTJ')
        assert.equal(submits, 1)
        await retake.click()
        assert.equal(await page.locator('.mbti-existing .mbti-badge').innerText(), 'ENTJ')
      }
      check(!errors.pageerrors.length, errors.pageerrors.join('\n'))
      rows.push({ view: `mbti ${tag}`, card: 'ok' })
      await context.close()
    }
  }
  printTable(rows, ['view', 'card', 'lone', 'grid', 'font'])
  console.log(ASSERT ? 'PASS desktop polish' : 'shots only')
} finally {
  await browser.close()
  await server.stop()
}
