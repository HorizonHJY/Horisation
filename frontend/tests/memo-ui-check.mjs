// Memo (备忘录) page check — 390 + 1440, zh + en, light + dark, mocked API.
// The outside (today / tomorrow / week / all, important dates, shopping,
// projects) and its counts, a view opened from it (sections, tag filter, the
// finished fold), a memo from before this page (its type shows as a tag and an
// edit sends every field back), the add bar (date, time, repeat, priority,
// tags, project) and what it POSTs, tick, delete, a project's own page, text
// contrast >= 4.5:1, 44px targets, and nothing wider than the screen.
//
// Env: PLAYWRIGHT_MODULE, CHROME_PATH, TEST_URL (default :5195), SHOT_DIR,
//      PREFIX (default memo), ONLY (one pass: zh/dark@390), CHROME_ARGS, BOOTSTRAP_CSS (a local copy, where
//      the CDN can't be reached). SHOT_DIR defaults to a temp folder:
//      screenshots go in the PR, not in the repo.
//   npx vite --host 127.0.0.1 --port 5195
import fs from 'node:fs/promises'
import os from 'node:os'
import path from 'node:path'

const PW = process.env.PLAYWRIGHT_MODULE
const EXE = process.env.CHROME_PATH
if (!PW || !EXE) { console.error('Set PLAYWRIGHT_MODULE and CHROME_PATH'); process.exit(2) }
const pwMod = await import(PW)
const chromium = pwMod.chromium ?? pwMod.default?.chromium
const BASE = process.env.TEST_URL || 'http://127.0.0.1:5195'
const OUT = process.env.SHOT_DIR || path.join(os.tmpdir(), 'memo-ui-check')
const PREFIX = process.env.PREFIX || 'memo'
await fs.mkdir(OUT, { recursive: true })

const USER = { id: 1, username: 'horizon', display_name: 'Horizon', role: 'horizon', lang: 'zh', avatar_url: null }
const localISO = (d) => `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, '0')}-${String(d.getDate()).padStart(2, '0')}`
const shift = (n) => { const d = new Date(); d.setDate(d.getDate() + n); return localISO(d) }
const ts = new Date().toISOString()
const memo = (id, content, extra = {}) => ({
  id, content, type: 'general', priority: 'normal', status: 'active', tags: [], due_date: null, due_time: null,
  list_id: null, list_name: null, repeat_kind: 'none', repeat_interval: 1, repeat_days: null,
  completed_at: null, created_at: ts, updated_at: ts, ...extra,
})
// All: overdue m1, today m2 m6, tomorrow m3, later m7, no date m4; m5 is finished.
const MEMOS = [
  memo('m1', '交房租', { due_date: shift(-2), due_time: '09:00', priority: 'high', type: 'bill' }),
  memo('m2', '健身 45 分钟', { due_date: shift(0), type: 'fitness', repeat_kind: 'weekdays', repeat_interval: 1, repeat_days: [1, 3, 5] }),
  memo('m3', '去 Schnucks 买牛奶、鸡蛋、面包、香蕉、酸奶、咖啡豆，顺便看看有没有打折的洗衣液和厨房纸巾，再帮室友带一瓶酱油', { due_date: shift(1), due_time: '18:45', type: 'errand', priority: 'low' }),
  memo('m4', 'Read the Vite 6 migration guide and note anything that touches the dev proxy or the build output path', { type: 'idea', tags: ['vite'], list_id: 'l1', list_name: 'Apartment' }),
  memo('m5', '续签 lease', { type: 'work', status: 'completed', completed_at: ts }),
  memo('m6', '浇花', { due_date: shift(0), type: 'reminder', repeat_kind: 'days', repeat_interval: 2 }),
  memo('m7', '复习 Flask 蓝图', { due_date: shift(20), type: 'study' }),
]
const GROCERIES = [
  memo('g1', '牛奶 2 盒', { type: 'grocery', priority: 'high', due_date: shift(0) }),
  memo('g2', '鸡蛋', { type: 'grocery', priority: 'high' }),
  memo('g3', '洗衣液', { type: 'grocery', priority: 'low' }),
  memo('g4', '香蕉、酸奶、咖啡豆', { type: 'grocery' }),
]
const LISTS = [
  { id: 'l1', name: 'Apartment', color: '#d97706', sort_order: 0, created_at: ts },
  { id: 'l2', name: 'A project with a very long name that must not stretch the row', color: '#2563eb', sort_order: 1, created_at: ts },
]
const TEXT = {
  zh: { title: '备忘录', all: '全部待办', groups: ['已过期 1', '今天 2', '明天 1', '以后 1', '没有日期 1'], weekly: '每周一、周三、周五', every2: '每 2 天', bill: '账单', idea: '想法', custom: '每 3 天' },
  en: { title: 'Memo', all: 'All to-dos', groups: ['Overdue 1', 'Today 2', 'Tomorrow 1', 'Later 1', 'No date 1'], weekly: 'Weekly: Mon, Wed, Fri', every2: 'Every 2 days', bill: 'Bill', idea: 'Idea', custom: 'Every 3 days' },
}

/** A small server: what is POSTed, PUT, ticked or deleted is in the next GET. */
async function mock(context, lang) {
  let memos = [...MEMOS, ...GROCERIES], lists = [...LISTS]
  const sent = []
  if (process.env.BOOTSTRAP_CSS) {
    await context.route(/^https:/, r => r.fulfill({ status: 200, body: '' }))
    await context.route('https://cdn.jsdelivr.net/npm/bootstrap@*/dist/css/bootstrap.min.css', r => r.fulfill({ status: 200, contentType: 'text/css', path: process.env.BOOTSTRAP_CSS }))
  }
  await context.route('**/api/**', (r) => {
    const q = r.request(), { pathname } = new URL(q.url()), method = q.method()
    const send = (body) => r.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify({ ok: true, ...body }) })
    const body = method === 'POST' || method === 'PUT' ? q.postDataJSON?.() : null
    // The server-side language wins over localStorage, so the mocked user carries the run's language.
    if (pathname.endsWith('/auth/check-session')) return send({ logged_in: true, local_dev: false, user: { ...USER, lang } })
    if (pathname.endsWith('/friends/notifications')) return send({ unread: { total: 0, by_friend: {} }, friend_requests: [], contact_requests: [] })
    if (pathname === '/api/birthdays') return send({ birthdays: [] })
    if (!pathname.startsWith('/api/memos')) return send({})
    if (method !== 'GET') sent.push({ method, pathname, body })
    const [, id, act] = pathname.slice('/api/memos'.length).split('/')
    if (id === 'lists') {
      if (method === 'POST') lists = [...lists, { id: 'l9', sort_order: 9, created_at: ts, ...body }]
      return send({ lists })
    }
    if (method === 'POST' && act === 'complete') memos = memos.map(m => (m.id === id ? { ...m, status: 'completed', completed_at: new Date().toISOString() } : m))
    else if (method === 'POST') memos = [memo(`n${memos.length}`, '', body), ...memos]
    else if (method === 'PUT') memos = memos.map(m => (m.id === id ? { ...m, ...body } : m))
    else if (method === 'DELETE') memos = memos.filter(m => m.id !== id)
    return send({ memos, total_count: memos.length })
  })
  return sent
}

const browser = await chromium.launch({ headless: true, executablePath: EXE, args: (process.env.CHROME_ARGS || '').split(' ').filter(Boolean) })
const failures = []

// Contrast helpers run in the page: text colour vs the first opaque ancestor background.
const CONTRAST_FN = `
  const parse = (c) => { const m = c.match(/[\\d.]+/g).map(Number); return { r: m[0], g: m[1], b: m[2], a: m.length > 3 ? m[3] : 1 } }
  const lum = ({ r, g, b }) => { const f = (v) => { v /= 255; return v <= 0.03928 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4 }; return 0.2126 * f(r) + 0.7152 * f(g) + 0.0722 * f(b) }
  const blend = (fg, bg) => ({ r: fg.r * fg.a + bg.r * (1 - fg.a), g: fg.g * fg.a + bg.g * (1 - fg.a), b: fg.b * fg.a + bg.b * (1 - fg.a), a: 1 })
  const bgOf = (el) => { let bg = { r: 255, g: 255, b: 255, a: 1 }; const chain = []; for (let n = el; n; n = n.parentElement) chain.push(n); for (const n of chain.reverse()) { const c = parse(getComputedStyle(n).backgroundColor); if (c.a > 0) bg = blend(c, bg) } return bg }
  const ratio = (el) => { const fg = parse(getComputedStyle(el).color); const bg = bgOf(el); const c = blend(fg, bg); const [l1, l2] = [lum(c), lum(bg)].sort((a, b) => b - a); return +((l1 + 0.05) / (l2 + 0.05)).toFixed(2) }
`

async function run({ lang, width, theme }) {
  const tag = `${lang}/${theme}@${width}`
  const T = TEXT[lang]
  const phone = width === 390
  const check = (cond, msg) => { if (!cond) failures.push(`${tag}: ${msg}`) }
  const same = (got, want, what) => check(JSON.stringify(got) === JSON.stringify(want), `${what}: ${JSON.stringify(got)}, not ${JSON.stringify(want)}`)
  // The app's service worker would answer before the mock does.
  const context = await browser.newContext({ viewport: { width, height: phone ? 844 : 900 }, hasTouch: phone, serviceWorkers: 'block' })
  const sent = await mock(context, lang)
  const page = await context.newPage()
  page.setDefaultTimeout(8_000)
  const errors = []
  page.on('console', m => { if (m.type() === 'error' && !/Failed to load resource/.test(m.text())) errors.push(m.text()) })
  page.on('pageerror', e => errors.push(String(e)))
  await page.addInitScript(({ lang, theme }) => {
    localStorage.setItem('archbay.lang', lang)
    localStorage.setItem('theme', theme)
    localStorage.setItem('archbay.nav', 'closed')
  }, { lang, theme })

  const look = async (name, scope = '.hm-page') => {
    await page.waitForTimeout(350)
    const m = await page.evaluate(({ CONTRAST_FN, scope }) => {
      const { ratio } = new Function(CONTRAST_FN + '; return { ratio }')()
      const seen = [...document.querySelectorAll(`${scope} *`)].filter(e => e.getClientRects().length && !e.closest('.visually-hidden, [disabled], [aria-hidden="true"], .hm-today'))
      const words = seen.filter(e => [...e.childNodes].some(n => n.nodeType === 3 && n.data.trim()))
      return {
        wide: document.documentElement.scrollWidth - document.documentElement.clientWidth,
        pale: words.map(e => [e.textContent.trim().slice(0, 16), ratio(e)]).filter(([, r]) => r < 4.5),
      }
    }, { CONTRAST_FN, scope })
    check(m.wide <= 0, `${name} is ${m.wide}px wider than the screen`)
    same(m.pale, [], `${name}, contrast`)
    await page.screenshot({ path: path.join(OUT, `${PREFIX}-${lang}-${theme}-${width}-${name}.png`) })
  }
  const last = () => sent[sent.length - 1]
  const row = (id) => page.locator(`.hm-row[data-id="${id}"]`)
  const texts = (sel) => page.$$eval(sel, els => els.map(e => e.textContent.trim()))
  const saved = async () => { await page.click('.hm-sheet__ok'); await page.waitForSelector('.hm-sheet', { state: 'detached' }) }

  // The outside.
  await page.goto(`${BASE}/hormemo`)
  await page.waitForSelector('.hm-proj')
  same(await texts('.hm-home .hm-num'), ['4', '1', '5', '6'], 'today (a dated shopping item too) / tomorrow / week / all')
  same(await texts('.hm-pair .hm-count'), ['0', '4'], 'dates / shopping')
  same(await texts('.hm-proj .hm-count'), ['1', '0'], 'projects')
  same(await texts('h1'), [T.title], 'page title')
  check(await page.locator('.hm-open').count() === (phone ? 0 : 1), 'a phone shows one level at a time, a computer both')
  await look('home')

  // All, opened: sections, old types as tags, repeat words, priorities.
  await page.click('.hm-home a[href="/hormemo/all"]')
  await page.waitForSelector('.hm-tags')
  same(await texts(phone ? 'h1' : '.hm-open .page-title'), [T.all], 'view title')
  same(await texts('.hm-group'), T.groups, 'sections')
  same(await texts('.hm-row[data-id="m1"] .hm-tag'), [T.bill], 'an old type shows as a tag')
  same(await texts('.hm-row[data-id="m4"] .hm-tag'), [T.idea, 'vite'], 'an old type beside its tags')
  check((await row('m2').textContent()).includes(T.weekly) && (await row('m6').textContent()).includes(T.every2), 'repeat words')
  same(await page.$$eval('.hm-row', els => [...new Set(els.map(e => getComputedStyle(e).backgroundColor))].length), 3, 'high / normal / low fills')
  const small = await page.$$eval('.hm-page :is(.hm-add, .hm-fold, .hm-text)', els => els.map(e => Math.round(e.getBoundingClientRect().height)).filter(h => h < 24))
  same(small, [], 'targets too small')
  await look('all')
  await page.click(`.hm-tags .cat-chip:text-is("${T.bill}")`)
  same(await page.locator('.hm-row').count(), 1, 'rows with the bill tag')
  await page.click('.hm-tags .cat-chip >> nth=0')
  await page.click('.hm-fold')
  check(await row('m5').isVisible(), 'the finished memo is in the fold')

  // An old memo edited: only the words change.
  await row('m2').locator('.hm-text').click()
  await page.waitForSelector('.hm-sheet')
  await page.fill('.hm-sheet textarea', '健身 60 分钟')
  await saved()
  same(last(), { method: 'PUT', pathname: '/api/memos/m2', body: {
    content: '健身 60 分钟', priority: 'normal', type: 'fitness', tags: [], due_date: shift(0), due_time: null, list_id: null,
    repeat_kind: 'weekdays', repeat_interval: 1, repeat_days: [1, 3, 5],
  } }, 'an edit of the words')

  // The add bar: everything it can set, in one memo.
  await page.click('.hm-add')
  await page.waitForSelector('.hm-sheet')
  check(await page.evaluate(() => document.activeElement?.tagName) === 'TEXTAREA', 'the add bar does not start in its text field')
  check(await page.isDisabled('.hm-sheet__ok'), 'an empty memo can be saved')
  await page.keyboard.type('Pick up the coat')
  await page.click('.hm-tool--priority')
  await look('priority', '.hm-sheet')
  await page.click('.hm-sheet .cat-chip.is-high')
  await page.click('.hm-tool--tags')
  await page.click('.hm-sheet .cat-chip:text-is("vite")')
  await page.fill('.hm-newtag input', '洗衣')
  await page.keyboard.press('Enter')
  await look('tags', '.hm-sheet')
  await page.click('.hm-tool--list')
  await page.click('.hm-sheet__opts .cat-chip >> nth=2')
  await page.click('.hm-tool--date')
  await page.click('.hm-date__quick .cat-chip >> nth=1')
  await page.fill('.hm-when input', '15:30')
  await page.click('.hm-when__rules button >> nth=3')
  await look('date', '.hm-sheet')
  const box = await page.locator('.hm-sheet .modal-content').boundingBox()
  check(box.x >= 0 && box.y >= 0 && box.x + box.width <= width && box.y + box.height <= (phone ? 844 : 900) + 1, `the bar leaves the screen: ${JSON.stringify(box)}`)
  await saved()
  same(last().body, {
    content: 'Pick up the coat', priority: 'high', type: 'general', tags: ['vite', '洗衣'], due_date: shift(1), due_time: '15:30', list_id: 'l2',
    repeat_kind: 'months', repeat_interval: 1, repeat_days: [],
  }, 'the new memo')
  await page.waitForSelector('.hm-row:has-text("Pick up the coat")')

  // A custom rule has its own dialog over the bar; Escape closes one at a time.
  await page.click('.hm-add')
  await page.click('.hm-tool--date')
  await page.click('.hm-when__rules button >> nth=5')
  await page.waitForSelector('.hm-repeat-modal')
  await page.keyboard.press('Escape')
  await page.waitForSelector('.hm-repeat-modal', { state: 'detached' })
  check(await page.isVisible('.hm-sheet'), 'Escape closed both dialogs')
  await page.click('.hm-when__rules button >> nth=5')
  await page.fill('.hm-repeat__n', '3')
  await look('repeat', '.hm-repeat-modal')
  await page.click('.hm-repeat-modal .btn-primary')
  await page.waitForSelector('.hm-repeat-modal', { state: 'detached' })
  same((await texts('.hm-when__rules .is-on')), [T.custom], 'the custom rule in the bar')
  await page.fill('.hm-sheet textarea', 'Water the plants')
  await page.waitForTimeout(50)
  await page.keyboard.press('Escape')
  await page.waitForSelector('.hm-sheet', { state: 'detached' })
  // What was typed is still there; one weekday alone is kept, and the date moves on to it.
  await page.click('.hm-add')
  same(await page.inputValue('.hm-sheet textarea'), 'Water the plants', 'what was typed and not saved')
  await page.click('.hm-tool--date')
  await page.click('.hm-when__rules button >> nth=5')
  await page.click('.hm-repeat-modal input[value="weekdays"]')
  for (const day of await page.locator('.hm-repeat__day.is-on').all()) await day.click()
  await page.click('.hm-repeat__day >> nth=6')
  await page.click('.hm-repeat-modal .btn-primary')
  await saved()
  same([last().body.repeat_days, new Date(`${last().body.due_date}T12:00`).getDay()], [[7], 0], 'every Sunday')

  // Tick: the row leaves for the fold. Delete: asks first, names the memo.
  await row('m4').locator('.hm-check').click()
  await page.waitForFunction(() => document.querySelector('[data-id="m4"]')?.classList.contains('is-done') && document.querySelector('[data-id="m4"]').closest('.hm-section').querySelector('.hm-fold'))
  same(last().pathname, '/api/memos/m4/complete', 'tick')
  await row('m1').locator('.hm-text').click()
  await page.click('.hm-sheet__text button')
  await page.waitForSelector('.modal .btn-danger')
  check((await page.textContent('.modal .modal-body')).includes('交房租'), 'the delete dialog does not name the memo')
  await look('delete', '.modal')
  const before = sent.length
  await page.click('.modal .btn-secondary')
  await page.waitForSelector('.modal', { state: 'detached' })
  same(sent.length, before, 'requests after Cancel')
  check(await row('m1').locator('.hm-text').evaluate(e => e === document.activeElement), 'Cancel does not give the focus back to the row')
  await row('m1').locator('.hm-text').click()
  await page.click('.hm-sheet__text button')
  await page.click('.modal .btn-danger')
  await page.waitForSelector('[data-id="m1"]', { state: 'detached' })
  same([last().method, last().pathname], ['DELETE', '/api/memos/m1'], 'delete')

  // Shopping adds to shopping; a project adds to itself.
  await page.goto(`${BASE}/hormemo/shopping`)
  await page.waitForSelector('.hm-row')
  await look('shopping')
  await page.click('.hm-add')
  check(await page.locator('.hm-tool--list').count() === 0, 'shopping offers a project')
  await page.keyboard.type('酱油')
  await page.keyboard.press('Enter')
  await page.waitForSelector('.hm-sheet', { state: 'detached' })
  same([last().body.type, last().body.list_id], ['grocery', null], 'a shopping item')
  await page.goto(`${BASE}/hormemo`)
  await page.click('.hm-sub button')
  await page.waitForSelector('.hm-sheet')
  await page.keyboard.type('Spring trip')
  await look('project', '.hm-sheet')
  await saved()
  await page.click('.hm-proj:has-text("Spring trip")')
  await page.waitForSelector('.hm-edit')
  await look('empty')
  await page.click('.hm-open .hm-add, .hm-page .hm-add')
  await page.keyboard.type('Passport photo')
  await saved()
  same(last().body.list_id, 'l9', 'a memo added inside a project')
  await page.goto(`${BASE}/hormemo/no-such-project`)
  await page.waitForURL(u => u.pathname === '/hormemo')

  // A tablet has neither the phone's back button nor the two panes.
  if (phone) {
    await page.setViewportSize({ width: 820, height: 1100 })
    await page.goto(`${BASE}/hormemo/all`)
    await page.click('.hm-page a.back-on-desktop')
    await page.waitForSelector('.hm-home')
    await page.setViewportSize({ width, height: 844 })
  }
  // Nothing can be added before the memos are here.
  await context.route('**/api/memos/?*', r => r.fulfill({ status: 500, json: { ok: false } }))
  await page.goto(`${BASE}/hormemo`)
  await page.waitForSelector('[role="alert"]')
  same(await page.locator('.hm-add').count(), 0, 'add buttons without the memos')

  same(errors, [], 'console errors')
  await context.close()
}

for (const lang of ['zh', 'en']) for (const width of [390, 1440]) for (const theme of ['light', 'dark']) {
  if (process.env.ONLY && process.env.ONLY !== `${lang}/${theme}@${width}`) continue
  try { await run({ lang, width, theme }) } catch (e) { failures.push(`${lang}/${theme}@${width}: ${String(e).split('\n').slice(0, 3).join(' ')}`) }
}
await browser.close()
if (failures.length) { console.error(`${failures.length} failure(s)\n${failures.join('\n')}`); process.exit(1) }
console.log(`memo page OK, screenshots in ${OUT}`)
