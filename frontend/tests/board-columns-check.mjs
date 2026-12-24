// Message Board columns: mocked API, en/zh at 390 and 1440, light and dark.
// Pass = a phone shows one column in the order the server sent; a desktop
// shows two equal columns dealt left, right (newest two in the first row),
// the compose box spans both, a long thread grows only its own column, the
// page count follows `per_page`, nothing overflows sideways and the console
// stays clean. A desktop window too narrow for two cards falls back to one.
//
//   PLAYWRIGHT_MODULE=… CHROME_PATH=… node tests/board-columns-check.mjs
//
// Screenshots go to Doc/fix-shots/20261224-board-two-columns/ (or SHOTS_DIR).
import assert from 'node:assert/strict'
import { mkdirSync } from 'node:fs'
import path from 'node:path'
import en from '../src/i18n/en.js'
import zh from '../src/i18n/zh.js'
import { REPO, USER, VIEWPORTS, collectErrors, ensureServer, launchBrowser, loadPlaywright, mockApi, quietInit } from './smoke-lib.mjs'

const SHOTS = path.resolve(REPO, process.env.SHOTS_DIR || 'Doc/fix-shots/20261224-board-two-columns')
mkdirSync(SHOTS, { recursive: true })

const person = (username, display_name, extra = {}) => ({
  username, display_name, is_anonymous: false, is_mine: false, avatar_url: null,
  mbti_type: null, mbti_label: null, zodiac: null, ...extra,
})
const msg = (id, who, content, extra = {}) => ({
  id, ...who, content, color_key: 'default', created_at: '2026-12-22T16:00:00',
  like_count: 0, liked_by_me: false, reply_count: 0, top_replies: [], reply_to: null, ...extra,
})
const MIA = person('mia', 'Mia', { mbti_type: 'INFP', mbti_label: 'INFP-T' })
const LEO = person('leo', 'Leo Chen')
const ANON = { username: null, display_name: '', is_anonymous: true, is_mine: false, avatar_url: null, mbti_type: null, mbti_label: null, zodiac: null }
const TEXT = {
  en: ['Anyone driving to the airport on Friday morning? Happy to split gas.',
    'The new ramen place on Delmar is worth the wait. Go before six.',
    'Selling my desk next week, details in Market.',
    'Thanks to whoever returned my keys to the front desk!',
    'Looking for a badminton partner, weekday evenings.',
    'Reminder: the building turns the water off on Tuesday from nine to noon, so fill a kettle the night before and plan showers around it.'],
  zh: ['周五早上有人开车去机场吗？可以平摊油费。',
    'Delmar 新开的拉面店值得排队，六点前去。',
    '下周出书桌，详情见集市。',
    '谢谢把钥匙送回前台的朋友！',
    '找羽毛球搭子，工作日晚上。',
    '提醒：周二上午九点到十二点楼里停水，前一晚记得烧好水，洗澡也安排一下。'],
}
const rowsFor = lang => {
  const s = TEXT[lang]
  return [
    msg('m1', MIA, s[0], { color_key: 'blue', like_count: 3, liked_by_me: true, reply_count: 3,
      top_replies: [msg('r1', LEO, s[3]), msg('r2', ANON, s[4], { is_anonymous: true })] }),
    msg('m2', LEO, s[1], { color_key: 'amber', like_count: 1 }),
    msg('m3', ANON, s[2]),
    msg('m4', person('horizon', 'Horizon', { is_mine: true }), s[5], { color_key: 'plum', like_count: 5 }),
    msg('m5', MIA, s[4], { color_key: 'green' }),
    msg('m6', LEO, s[3], { color_key: 'rose', reply_count: 1, top_replies: [msg('r3', MIA, s[1])] }),
  ]
}

const { chromium } = await loadPlaywright()
const server = await ensureServer()
const browser = await launchBrowser(chromium)

async function open(viewport, lang, theme, { total = 14, perPage = 6 } = {}) {
  const context = await browser.newContext({ viewport })
  await mockApi(context, { user: { ...USER, role: 'user', role_info: { name: 'user', permissions: [] } } })
  const rows = rowsFor(lang)
  await context.route('**/api/feedback/**', route => {
    const url = new URL(route.request().url())
    const send = body => route.fulfill({ contentType: 'application/json', body: JSON.stringify(body) })
    if (url.pathname.endsWith('/replies')) {
      const parent = rows.find(r => url.pathname.includes('/' + r.id + '/'))
      return send({ ok: true, anon_left: 3, replies: [...parent.top_replies, msg('r9', LEO, TEXT[lang][5]), msg('r10', MIA, TEXT[lang][0]), msg('r11', LEO, TEXT[lang][2])] })
    }
    return send({ ok: true, messages: rows, total, page: Number(url.searchParams.get('page') || 1), per_page: perPage,
      can_color: true, anon_left: 3, colors: ['default', 'blue', 'green', 'clay', 'plum', 'rose', 'teal', 'amber'].map(key => ({ key })) })
  })
  const page = await context.newPage()
  const errors = collectErrors(page)
  await quietInit(page, lang, theme)
  await page.goto(server.base + '/feedback', { waitUntil: 'networkidle' })
  await page.locator('.fb-list .fb-card').first().waitFor()
  return { context, page, errors }
}

const boxes = (page, sel) => page.locator(sel).evaluateAll(els => els.map(e => { const r = e.getBoundingClientRect(); return { x: r.x, y: r.y, w: r.width, h: r.height, right: r.right, bottom: r.bottom } }))
const noOverflow = async page => assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), 'horizontal overflow')
const cardOrder = page => page.locator('.fb-list .fb-card').evaluateAll(els =>
  els.map(e => ({ text: e.querySelector('p')?.textContent || '', x: e.getBoundingClientRect().x, y: e.getBoundingClientRect().y })))

const results = []
try {
  for (const width of [390, 1440]) for (const [lang, dict] of Object.entries({ en, zh })) for (const theme of ['light', 'dark']) {
    const label = `${width} ${lang} ${theme}`
    const { context, page, errors } = await open(VIEWPORTS[width], lang, theme)
    const want = TEXT[lang]
    const sent = [want[0], want[1], want[2], want[5], want[4], want[3]]
    const list = page.locator('.fb-list')
    const cols = await boxes(page, '.fb-list__col')
    const cards = await cardOrder(page)
    const [compose] = await boxes(page, '.fb-card--compose')
    const [title] = await boxes(page, '.page-title')

    if (width === 390) {
      assert.equal(await list.getAttribute('data-columns'), '1')
      assert.equal(cols.length, 1)
      assert.deepEqual(cards.map(c => c.text), sent, 'phone keeps the server order')
      for (let i = 1; i < cards.length; i++) assert.ok(cards[i].y > cards[i - 1].y, 'cards stack')
      assert.ok(Math.abs(cols[0].w - compose.w) < 1, 'list as wide as the compose box')
    } else {
      assert.equal(await list.getAttribute('data-columns'), '2')
      assert.equal(cols.length, 2)
      assert.ok(Math.abs(cols[0].w - cols[1].w) < 1, `equal columns: ${cols[0].w} / ${cols[1].w}`)
      assert.ok(cols[0].w >= 480 && cols[0].w <= 560, `column width ${cols[0].w}`)
      assert.ok(Math.abs(cols[0].y - cols[1].y) < 1, 'columns start level')
      // DOM order is left column then right; on screen the first row is the newest two.
      assert.deepEqual(cards.map(c => c.text), [sent[0], sent[2], sent[4], sent[1], sent[3], sent[5]])
      assert.ok(Math.abs(cards[0].y - cards[3].y) < 1 && cards[3].x > cards[0].x, 'newest two share the first row')
      assert.ok(Math.abs(compose.x - cols[0].x) < 1 && Math.abs(compose.right - cols[1].right) < 1, 'compose spans both columns')
      assert.ok(title.x < compose.x, 'title stays at the page edge, left of the centred body')
      // Opening a thread grows its own column and leaves the other alone.
      const before = await boxes(page, '.fb-list__col')
      const rightTops = (await cardOrder(page)).slice(3).map(c => c.y)
      await page.locator('.fb-list__col').first().locator('.fb-card').first().locator('button.btn-link.text-muted').last().click()
      await page.waitForFunction(() => document.querySelectorAll('.fb-list__col:first-child .fb-card:first-child .fb-reply').length === 5)
      const after = await boxes(page, '.fb-list__col')
      assert.ok(after[0].h > before[0].h + 100, 'left column grew')
      assert.ok(Math.abs(after[1].h - before[1].h) < 1, 'right column unchanged')
      assert.deepEqual((await cardOrder(page)).slice(3).map(c => c.y), rightTops, 'right cards did not move')
      await page.locator('.fb-list__col').first().locator('.fb-card').first().locator('button.btn-link.text-muted').last().click()
      await page.waitForFunction(() => document.querySelectorAll('.fb-list__col:first-child .fb-card:first-child .fb-reply').length === 2)
    }
    // 14 messages at 6 a page: three page buttons plus previous / next.
    assert.equal(await page.locator('nav[aria-label] button[aria-label]').count(), 5)
    // Every card keeps its text inside itself.
    const clipped = await page.locator('.fb-list .fb-card').evaluateAll(els => els.filter(e => e.scrollWidth > e.clientWidth + 1).length)
    assert.equal(clipped, 0, 'no card is wider than its column')
    await noOverflow(page)
    await page.evaluate(() => scrollTo(0, 0))
    await page.screenshot({ path: path.join(SHOTS, `after-board-${lang}-${width}${theme === 'dark' ? '-dark' : ''}.png`), fullPage: true })
    assert.deepEqual([...errors.pageerrors, ...errors.consoleErrors], [], 'console errors')
    await context.close()
    results.push(label)
    console.log('ok ' + label)
  }

  // A page size the page did not expect (an older server): the count follows it.
  {
    const { context, page } = await open(VIEWPORTS[1440], 'en', 'light', { total: 11, perPage: 5 })
    // 11 at 5 a page is 3 pages (5 buttons with previous / next); at the built-in 6 it would be 2.
    assert.equal(await page.locator('nav[aria-label] button[aria-label]').count(), 5)
    await context.close()
    const two = await open(VIEWPORTS[1440], 'en', 'light', { total: 6, perPage: 6 })
    assert.equal(await two.page.locator('nav[aria-label] button[aria-label]').count(), 0, 'one page: no pager')
    await two.context.close()
    console.log('ok page size')
  }

  // Desktop widths between: 1024 still fits two cards, 740 does not; resizing
  // a live page moves between them, and the sidebar opening at 1440 keeps two.
  {
    const { context, page, errors } = await open({ width: 1024, height: 800 }, 'zh', 'light')
    assert.equal(await page.locator('.fb-list').getAttribute('data-columns'), '2')
    await noOverflow(page)
    await page.setViewportSize({ width: 740, height: 800 })
    await page.waitForFunction(() => document.querySelector('.fb-list').dataset.columns === '1')
    assert.deepEqual((await cardOrder(page)).map(c => c.text), [0, 1, 2, 5, 4, 3].map(i => TEXT.zh[i]), 'one column is in server order again')
    await noOverflow(page)
    await page.setViewportSize(VIEWPORTS[1440])
    await page.waitForFunction(() => document.querySelector('.fb-list').dataset.columns === '2')
    await page.keyboard.press('[')
    // Wait for the sidebar to finish sliding in: the list stops moving.
    await page.waitForFunction(() => { const x = document.querySelector('.fb-list').getBoundingClientRect().left; const same = window.__fbX === x; window.__fbX = x; return same && x > 250 }, null, { polling: 250 })
    assert.equal(await page.locator('.fb-list').getAttribute('data-columns'), '2', 'two columns with the sidebar open')
    await noOverflow(page)
    await page.screenshot({ path: path.join(SHOTS, 'after-board-zh-1440-sidebar-open.png'), fullPage: true })
    assert.deepEqual([...errors.pageerrors, ...errors.consoleErrors], [], 'console errors')
    await context.close()
    console.log('ok widths between')
  }

  // A phone on its side is wide enough for two columns and still gets one.
  for (const viewport of [{ width: 844, height: 390 }, { width: 932, height: 430 }]) {
    const { context, page } = await open(viewport, 'zh', 'light')
    assert.equal(await page.locator('.fb-list').getAttribute('data-columns'), '1', `${viewport.width}×${viewport.height}`)
    assert.deepEqual((await cardOrder(page)).map(c => c.text), [0, 1, 2, 5, 4, 3].map(i => TEXT.zh[i]))
    await noOverflow(page)
    await context.close()
  }
  {
    const { context, page } = await open({ width: 1024, height: 768 }, 'zh', 'light')
    assert.equal(await page.locator('.fb-list').getAttribute('data-columns'), '2', 'a tablet on its side keeps two')
    await context.close()
    console.log('ok phone on its side')
  }
  console.log(`board-columns-check: ${results.length}/8 layouts passed, plus page size and widths between`)
} finally {
  await browser.close()
  await server.stop()
}
