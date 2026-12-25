// Memo (备忘录) page layout check — 390 + 1440, zh + en, mocked API.
// Covers the v2 release: due chip (visible label, today/tomorrow/clear
// shortcuts), repeat chip + summary, priority colour on the check ring plus
// High / Low chips (three distinct colours, text contrast >= 4.5:1 in light
// and dark), type chip (icon-only at 390, icon + text at 1440, title set),
// type filter (request carries type=), date sections in Inbox but not in
// Today, the ConfirmDialog on delete, no Refresh button, Enter / Esc in the
// edit row, and that nothing overflows the page at either width. STRICT=1
// also fails on the alignment checks (rail / heading / add row / task rows).
// Also: the four titled nav sections (one line each when stacked, sideways
// scroll, selected chip kept in sight), the tinted High / Low boxes (three
// distinct fills, gaps between boxes, every text in a box >= 4.5:1) and the
// shopping list (view=grocery, POST type=grocery, no type controls).
//
// Env: PLAYWRIGHT_MODULE, CHROME_PATH, TEST_URL (default :5195), SHOT_DIR,
//      PREFIX (default memo-v2), STRICT=1. SHOT_DIR defaults to a temp folder:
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
const PREFIX = process.env.PREFIX || 'memo-v2'
const STRICT = process.env.STRICT === '1'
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
// Sections expected in Inbox: overdue (m1), today (m2, m6), tomorrow (m3), later (m7), no date (m4, m5).
const MEMOS = [
  memo('m1', '交房租', { due_date: shift(-2), due_time: '09:00', priority: 'high', type: 'bill' }),
  memo('m2', '健身 45 分钟', { due_date: shift(0), type: 'fitness', repeat_kind: 'weekdays', repeat_interval: 1, repeat_days: [1, 3, 5] }),
  memo('m3', '去 Schnucks 买牛奶、鸡蛋、面包、香蕉、酸奶、咖啡豆，顺便看看有没有打折的洗衣液和厨房纸巾，再帮室友带一瓶酱油', { due_date: shift(1), due_time: '18:45', type: 'errand', priority: 'low' }),
  memo('m4', 'Read the Vite 6 migration guide and note anything that touches the dev proxy or the build output path', { type: 'idea' }),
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
  zh: { due: '截止', today: '今天', weekly: '每周一、周三、周五', every2: '每 2 天', completed: '已完成', inbox: '收件箱', high: '高', low: '低', typeStudy: '学习', filterAll: '全部类型', sections: ['任务', '重要日子', '采买', '项目'], shopping: '购物清单' },
  en: { due: 'Due', today: 'Today', weekly: 'Weekly: Mon, Wed, Fri', every2: 'Every 2 days', completed: 'Completed', inbox: 'Inbox', high: 'High', low: 'Low', typeStudy: 'Study', filterAll: 'All types', sections: ['Tasks', 'Important dates', 'Shopping', 'Projects'], shopping: 'Shopping list' },
}

async function mock(context, lang) {
  const json = (body) => (r) => r.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify(body) })
  await context.route('**/api/**', json({ ok: true }))
  // The server-side language wins over localStorage, so the mocked user carries the run's language.
  await context.route('**/api/auth/check-session', json({ ok: true, logged_in: true, local_dev: false, user: { ...USER, lang } }))
  await context.route('**/api/friends/notifications', json({ ok: true, unread: { total: 0, by_friend: {} }, friend_requests: [], contact_requests: [] }))
  await context.route('**/api/memos/lists', json({ ok: true, lists: LISTS }))
  await context.route('**/api/memos/?**', (r) => {
    if (r.request().method() !== 'GET') return r.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify({ ok: true, memo_id: 'new' }) })
    const url = r.request().url()
    let rows = MEMOS
    if (url.includes('view=completed')) rows = []
    else if (url.includes('view=grocery')) rows = GROCERIES
    else if (url.includes('view=today')) rows = MEMOS.filter(m => m.due_date && m.due_date <= shift(0) && m.status !== 'completed')
    if (/[?&]type=/.test(url)) { const ty = new URL(url).searchParams.get('type'); rows = rows.filter(m => m.type === ty) }
    return r.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify({ ok: true, memos: rows, total_count: rows.length }) })
  })
  // Registered last so it beats the generic memos route above ('?**' also matches 'm6/complete').
  await context.route('**/api/memos/m*/complete', json({ ok: true, next_memo: { ...MEMOS[5], id: 'next', due_date: shift(2) } }))
}

const browser = await chromium.launch({ headless: true, executablePath: EXE })
const failures = []
const report = []
const near = (a, b, tol = 1.5) => Math.abs(a - b) <= tol

// Contrast helpers run in the page: text colour vs the first opaque ancestor background.
const CONTRAST_FN = `
  const parse = (c) => { const m = c.match(/[\\d.]+/g).map(Number); return { r: m[0], g: m[1], b: m[2], a: m.length > 3 ? m[3] : 1 } }
  const lum = ({ r, g, b }) => { const f = (v) => { v /= 255; return v <= 0.03928 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4 }; return 0.2126 * f(r) + 0.7152 * f(g) + 0.0722 * f(b) }
  const blend = (fg, bg) => ({ r: fg.r * fg.a + bg.r * (1 - fg.a), g: fg.g * fg.a + bg.g * (1 - fg.a), b: fg.b * fg.a + bg.b * (1 - fg.a), a: 1 })
  const bgOf = (el) => { let bg = { r: 255, g: 255, b: 255, a: 1 }; const chain = []; for (let n = el; n; n = n.parentElement) chain.push(n); for (const n of chain.reverse()) { const c = parse(getComputedStyle(n).backgroundColor); if (c.a > 0) bg = blend(c, bg) } return bg }
  const ratio = (el) => { const fg = parse(getComputedStyle(el).color); const bg = bgOf(el); const c = blend(fg, bg); const [l1, l2] = [lum(c), lum(bg)].sort((a, b) => b - a); return +((l1 + 0.05) / (l2 + 0.05)).toFixed(2) }
`

// Nav sections, priority boxes and the shopping list. Runs in every pass.
async function checkSections(page, { T, width, check, shot }) {
  const nav = () => page.evaluate(() => [...document.querySelectorAll('.hm-nav__group')].map(g => {
    const label = g.querySelector('.hm-nav__group-label'), strip = g.querySelector('.hm-nav__items')
    const chips = [...strip.querySelectorAll('.hm-nav__item')].filter(c => c.offsetParent)
    const b = (el) => { const r = el.getBoundingClientRect(); return { t: r.top, b: r.bottom, l: r.left, r: r.right } }
    return { label: label.textContent, labelled: g.getAttribute('aria-labelledby') === label.id, lb: b(label), sb: b(strip),
      tops: new Set(chips.map(c => Math.round(b(c).t))).size, n: chips.length, first: b(chips[0]),
      scrolls: strip.scrollWidth > strip.clientWidth, left: strip.scrollLeft }
  }))
  const s = await nav()
  check(JSON.stringify(s.map(x => x.label)) === JSON.stringify(T.sections), `section titles ${s.map(x => x.label).join(' | ')}`)
  check(s.every(x => x.labelled && x.lb.b <= x.first.t + 0.5), 'a section title is not above its items')
  if (width === 390) {
    check(s.every(x => x.tops === 1), `a section wraps: rows ${s.map(x => x.tops)}`)
    check(s[0].scrolls, 'the task chips do not scroll sideways at 390')
    check(s[1].lb.t > s[0].sb.b && s[3].lb.t > s[1].sb.b && s[3].lb.t > s[2].sb.b, 'dates / shopping are not clear of the rows above and below')
    await page.click(`.hm-nav__item:has-text("${T.completed}")`)
    await page.waitForSelector('.hm-empty')
    await page.waitForFunction(() => { const c = document.querySelector('.hm-nav__item.is-active').getBoundingClientRect(); return c.left >= 0 && c.right <= innerWidth }, null, { timeout: 3_000 })
    await page.click(`.hm-nav__item:has-text("${T.inbox}")`)
    await page.waitForSelector('.hm-task')
    await page.waitForFunction(() => document.querySelector('.hm-nav__items').scrollLeft < 1, null, { timeout: 3_000 })
  }
  const boxes = () => page.evaluate((fn) => {
    const { ratio } = new Function(fn + '; return { ratio }')()
    const rows = [...document.querySelectorAll('.hm-task')]
    const pick = (p) => { const el = document.querySelector(`.hm-task--${p}:not(.is-done)`); const cs = getComputedStyle(el); return { bg: cs.backgroundColor, line: cs.boxShadow, x: +el.querySelector('.hm-task__content').getBoundingClientRect().left.toFixed(1) } }
    const texts = rows.filter(r => /--(high|low)/.test(r.className)).flatMap(r => [...r.querySelectorAll('.hm-task__content, .hm-task__type, .hm-task__prio, .hm-task__due, .hm-task__repeat, .hm-task__act')])
    const gaps = rows.slice(1).map((r, i) => r.parentElement === rows[i].parentElement && /--(high|low)/.test(r.className) && /--(high|low)/.test(rows[i].className) ? r.getBoundingClientRect().top - rows[i].getBoundingClientRect().bottom : null).filter(g => g !== null)
    return { high: pick('high'), low: pick('low'), normal: pick('normal'), contrasts: texts.map(t => [t.className.split(' ').pop(), ratio(t)]), gaps,
      nav: [...document.querySelectorAll('.hm-nav__item.is-active, .hm-nav__group-label, .hm-group-h')].map(t => [t.className, ratio(t)]) }
  }, CONTRAST_FN)
  const verify = (p, where) => {
    check(new Set([p.high.bg, p.low.bg, p.normal.bg]).size === 3 && p.normal.bg === 'rgba(0, 0, 0, 0)', `${where}: fills ${p.high.bg} / ${p.low.bg} / ${p.normal.bg}`)
    check(p.high.line !== 'none' && p.low.line !== 'none' && p.high.line !== p.low.line && p.normal.line === 'none', `${where}: outlines`)
    check(near(p.high.x, p.normal.x) && near(p.low.x, p.normal.x), `${where}: text edge ${p.high.x} / ${p.low.x} / ${p.normal.x}`)
    const badNav = p.nav.filter(([, r]) => r < 4.5)
    check(badNav.length === 0, `${where}: nav / section title contrast ${JSON.stringify(badNav)}`)
    const bad = p.contrasts.filter(([, r]) => r < 4.5)
    check(p.contrasts.length > 0 && bad.length === 0, `${where}: contrast ${JSON.stringify(bad)}`)
    check(p.gaps.every(g => g >= 4), `${where}: boxes touch, gaps ${p.gaps}`)
    return Math.min(...p.contrasts.map(c => c[1]))
  }
  const minInbox = verify(await boxes(), 'inbox')

  const asked = page.waitForRequest(r => /view=grocery/.test(r.url()))
  await page.click(`.hm-nav__item:has-text("${T.shopping}")`)
  await asked
  await page.waitForFunction((n) => document.querySelectorAll('.hm-task').length === n, GROCERIES.length)
  check(await page.textContent('.hm-head__title') === T.shopping, 'shopping heading')
  check(await page.$('.hm-add__type') === null && await page.$('.hm-type-filter') === null, 'the shopping list still offers a type')
  const minShop = verify(await boxes(), 'shopping')
  const wide = await page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth)
  check(wide <= 0, `shopping overflows by ${wide}`)
  await shot('shopping')
  await page.fill('.hm-add__input', '酱油')
  const sent = page.waitForRequest(r => r.method() === 'POST' && /\/api\/memos\/?$/.test(r.url()))
  await page.click('.hm-add__circle')
  const body = (await sent).postDataJSON()
  check(body.type === 'grocery' && !('list_id' in body), `shopping POST ${JSON.stringify(body)}`)
  await page.waitForFunction(() => document.querySelector('.hm-add__input')?.value === '')
  await page.waitForSelector('.app-toast', { state: 'detached', timeout: 5_000 })
  await page.click(`.hm-nav__item:has-text("${T.inbox}")`)
  await page.waitForFunction((n) => document.querySelectorAll('.hm-task').length === n, MEMOS.length)
  return { minInbox, minShop, railBottom: await page.evaluate(() => Math.round(document.querySelector('.hm-rail').getBoundingClientRect().bottom)) }
}

async function run({ lang, width, theme }) {
  const tag = `${lang}/${theme}@${width}`
  const T = TEXT[lang]
  const check = (cond, msg) => { if (!cond) failures.push(`${tag}: ${msg}`) }
  const soft = (cond, msg) => { if (!cond) (STRICT ? failures : report).push(STRICT ? `${tag}: ${msg}` : { tag, align: msg }) }
  const context = await browser.newContext({ viewport: { width, height: width === 390 ? 844 : 900 }, hasTouch: width === 390 })
  await mock(context, lang)
  const page = await context.newPage()
  const errors = []
  page.on('console', m => { if (m.type() === 'error' && !/Failed to load resource/.test(m.text())) errors.push(m.text()) })
  page.on('pageerror', e => errors.push(String(e)))
  await page.addInitScript(({ lang, theme }) => {
    localStorage.setItem('archbay.lang', lang)
    localStorage.setItem('theme', theme)
    localStorage.setItem('archbay.nav', 'closed')
  }, { lang, theme })
  await page.goto(`${BASE}/hormemo`, { waitUntil: 'networkidle' })
  await page.waitForSelector('.hm-task', { timeout: 10_000 })
  await page.waitForTimeout(300)

  const measure = () => page.evaluate((CONTRAST_FN) => {
    // Module code is strict, so declarations inside eval() stay local; build the helper instead.
    const { ratio } = new Function(CONTRAST_FN + '; return { ratio }')()
    const box = (sel, root = document) => { const el = root.querySelector(sel); if (!el) return null; const r = el.getBoundingClientRect(); return { x: +r.left.toFixed(1), y: +(r.top + window.scrollY).toFixed(1), w: +r.width.toFixed(1), h: +r.height.toFixed(1), r: +r.right.toFixed(1) } }
    const main = document.querySelector('.hm-main')
    const mr = main.getBoundingClientRect()
    const tasks = [...document.querySelectorAll('.hm-task')]
    const overflowing = [...document.querySelectorAll('.hm-main *')].filter(el => { const r = el.getBoundingClientRect(); return r.width > 0 && (r.right > mr.right + 0.5 || r.left < mr.left - 0.5) }).map(el => el.className.toString().split(' ')[0]).slice(0, 8)
    const ring = (sel) => getComputedStyle(document.querySelector(sel)).borderColor
    const prioHigh = document.querySelector('.hm-task__prio--high'), prioLow = document.querySelector('.hm-task__prio--low')
    const typeText = document.querySelector('.hm-task__type .hm-task__type-text')
    return {
      theme: document.documentElement.getAttribute('data-theme'),
      title: document.title,
      railTitle: document.querySelector('.hm-rail__title')?.textContent ?? null,
      refreshBtn: !!document.querySelector('.hm-rail__refresh'),
      rail: box('.hm-rail'), railBrand: box('.hm-rail__brand'), navLabel: box('.hm-nav__group-label'), navFirst: box('.hm-nav__item'),
      main: { x: +mr.left.toFixed(1), r: +mr.right.toFixed(1) },
      head: box('.hm-head'), headTitle: box('.hm-head__title'),
      add: box('.hm-add'), addCircle: box('.hm-add__circle'), addInput: box('.hm-add__input'),
      dueChip: box('.hm-add .hm-due-chip'), dueChipText: document.querySelector('.hm-add .hm-due-chip')?.textContent.trim() ?? null,
      repeatChip: box('.hm-add .hm-repeat-chip'), repeatChipText: document.querySelector('.hm-add .hm-repeat-chip')?.textContent.trim() ?? null,
      addTime: box('.hm-add input[type="time"]'),
      typeOptions: [...document.querySelectorAll('.hm-add__type option')].map(o => o.value),
      filterOptions: [...document.querySelectorAll('.hm-type-filter option')].map(o => o.textContent),
      task: box('.hm-task'), check: box('.hm-task__check'), content: box('.hm-task__content'),
      dueTexts: [...document.querySelectorAll('.hm-task__due')].map(e => e.textContent.trim()),
      groups: [...document.querySelectorAll('.hm-group-h')].map(e => e.textContent.trim()),
      groupCounts: [...document.querySelectorAll('.hm-group')].map(g => g.querySelectorAll('.hm-task').length),
      repeatTitles: [...document.querySelectorAll('.hm-task__repeat')].map(e => e.getAttribute('title')),
      rings: { high: ring('.hm-task--high .hm-task__check'), normal: ring('.hm-task--normal .hm-task__check'), low: ring('.hm-task--low .hm-task__check') },
      prioChips: { high: prioHigh?.textContent.trim(), low: prioLow?.textContent.trim(), highContrast: prioHigh ? ratio(prioHigh) : null, lowContrast: prioLow ? ratio(prioLow) : null },
      typeTitles: [...document.querySelectorAll('.hm-task__type')].map(e => e.getAttribute('title')),
      typeTextVisible: typeText ? getComputedStyle(typeText).display !== 'none' : null,
      typeChipW: box('.hm-task__type')?.w,
      taskCount: tasks.length,
      docScrollW: document.documentElement.scrollWidth, docClientW: document.documentElement.clientWidth,
      mainScrollW: main.scrollWidth, mainClientW: main.clientWidth,
      overflowing,
    }
  }, CONTRAST_FN)

  const m = await measure()
  check(m.theme === theme, `data-theme is ${m.theme}`)
  check(m.docScrollW <= m.docClientW, `page overflows: ${m.docScrollW} > ${m.docClientW}`)
  check(m.mainScrollW <= m.mainClientW, `.hm-main overflows: ${m.mainScrollW} > ${m.mainClientW}`)
  check(m.overflowing.length === 0, `elements outside .hm-main: ${m.overflowing.join(', ')}`)
  check(m.taskCount === MEMOS.length, `expected ${MEMOS.length} tasks, got ${m.taskCount}`)
  check(!m.refreshBtn, 'rail still has the Refresh button')
  // Due chip visible with its label when unset; repeat chip beside it; time input still there.
  check(m.dueChip && m.dueChip.w >= 60 && m.dueChip.h >= 36, `due chip box ${JSON.stringify(m.dueChip)}`)
  check(m.dueChipText === T.due, `due chip says "${m.dueChipText}"`)
  check(m.repeatChip && m.repeatChip.h >= 36, `repeat chip box ${JSON.stringify(m.repeatChip)}`)
  check(m.addTime && m.addTime.w >= 90, `add time input is ${m.addTime?.w}px wide`)
  check(near(m.dueChip.y, m.addTime.y), `due chip y ${m.dueChip.y} vs time y ${m.addTime.y}`)
  check(m.typeOptions.length === 11 && m.typeOptions.includes('grocery') && m.typeOptions[0] === 'general' && m.typeOptions.includes('study') && m.typeOptions.includes('bill'), `type options ${m.typeOptions.join(',')}`)
  check(m.filterOptions[0] === T.filterAll && m.filterOptions.length === 11, `filter options ${m.filterOptions.slice(0, 3).join('|')} (${m.filterOptions.length})`)
  // Inbox sections: overdue / today / tomorrow / later / no date (no "week" bucket in the mock).
  check(m.groups.length === 5, `inbox sections: ${m.groups.join(' | ')}`)
  check(JSON.stringify(m.groupCounts) === JSON.stringify([1, 2, 1, 1, 2]), `section sizes ${JSON.stringify(m.groupCounts)}`)
  // Repeat summaries on the rows (title of the repeat icon).
  check(m.repeatTitles.includes(T.weekly), `weekday summary missing: ${m.repeatTitles.join(' | ')}`)
  check(m.repeatTitles.includes(T.every2), `every-2-days summary missing: ${m.repeatTitles.join(' | ')}`)
  check(m.repeatChipText.length > 0, 'repeat chip has no text')
  // Priority: three distinct ring colours; High / Low chips readable.
  check(new Set(Object.values(m.rings)).size === 3, `ring colours not distinct: ${JSON.stringify(m.rings)}`)
  check(m.prioChips.high === T.high && m.prioChips.low === T.low, `priority chips ${JSON.stringify(m.prioChips)}`)
  check(m.prioChips.highContrast >= 4.5, `High chip contrast ${m.prioChips.highContrast}`)
  check(m.prioChips.lowContrast >= 4.5, `Low chip contrast ${m.prioChips.lowContrast}`)
  // Type chip: title always; text hidden at 390, visible at 1440.
  check(m.typeTitles.every(Boolean), 'a type chip has no title')
  check(m.typeTextVisible === (width === 1440), `type text visible=${m.typeTextVisible} at ${width}`)
  // Alignment (soft unless STRICT).
  soft(m.addInput.w >= 160, `add text input is ${m.addInput.w}px wide`)
  soft(near(m.addInput.x, m.content.x), `add input x ${m.addInput.x} vs task content x ${m.content.x}`)
  soft(near(m.addCircle.x, m.check.x), `add circle x ${m.addCircle.x} vs check x ${m.check.x}`)
  soft(near(m.headTitle.x, m.addCircle.x), `heading x ${m.headTitle.x} vs add circle x ${m.addCircle.x}`)
  if (width === 1440) {
    soft(near(m.navLabel.y, m.add.y), `first section title top ${m.navLabel.y} vs add row top ${m.add.y}`)
    soft(near(m.railBrand.y, m.head.y), `rail brand top ${m.railBrand.y} vs heading top ${m.head.y}`)
  } else {
    soft(near(m.navFirst.x, m.headTitle.x), `first chip x ${m.navFirst.x} vs heading x ${m.headTitle.x}`)
  }
  await page.screenshot({ path: path.join(OUT, `${PREFIX}-${lang}-${theme}-${width}-list.png`), fullPage: true })
  const sections = await checkSections(page, { T, width, check, shot: (name) => page.screenshot({ path: path.join(OUT, `${PREFIX}-${lang}-${theme}-${width}-${name}.png`), fullPage: true }) })

  if (theme === 'dark') { report.push({ tag, ...m, sections, errors }); check(errors.length === 0, `console errors: ${errors.join(' | ')}`); await context.close(); return }

  // Due chip: open the popover, pick Today; the chip relabels and the POST carries today's date.
  await page.click('.hm-add .hm-due-chip')
  await page.waitForSelector('.hm-add .hm-pop', { timeout: 3_000 })
  const popInside = await page.evaluate(() => { const p = document.querySelector('.hm-pop').getBoundingClientRect(); return p.left >= 0 && p.right <= document.documentElement.clientWidth })
  check(popInside, 'due popover leaves the viewport')
  const popBtns = await page.$$eval('.hm-pop__btn', els => els.map(e => e.textContent.trim()))
  check(popBtns.length === 3, `popover shortcuts: ${popBtns.join(',')}`)
  await page.screenshot({ path: path.join(OUT, `${PREFIX}-${lang}-${theme}-${width}-due.png`), fullPage: false })
  await page.click('.hm-pop__btn:nth-child(1)')
  await page.waitForSelector('.hm-add .hm-pop', { state: 'detached', timeout: 3_000 })
  const chipAfter = await page.$eval('.hm-add .hm-due-chip', e => e.textContent.trim())
  check(chipAfter === T.today, `due chip after Today says "${chipAfter}"`)
  await page.fill('.hm-add__input', '明天下午三点交电费')
  await page.fill('.hm-add input[type="time"]', '15:00')
  const posted = page.waitForRequest(r => r.method() === 'POST' && /\/api\/memos\/?(\?|$)/.test(r.url()))
  const reloadA = page.waitForResponse(r => r.request().method() === 'GET' && /\/api\/memos\/\?/.test(r.url()))
  await page.focus('.hm-add__input')
  await page.keyboard.press('Enter')   // Enter in the add input submits
  const body = (await posted).postDataJSON()
  check(body.due_date === shift(0) && body.due_time === '15:00' && body.repeat_kind === 'none' && body.type === 'general', `POST body ${JSON.stringify(body)}`)
  await reloadA
  await page.waitForFunction(() => document.querySelector('.hm-add__input')?.value === '')
  const focused = await page.evaluate(() => document.activeElement?.className)
  check(/hm-add__input/.test(focused || ''), `focus after add is on "${focused}"`)

  // Repeat chip opens the modal; weekly + Mon/Wed/Fri; summary shows on the chip and the next POST carries it.
  await page.click('.hm-add .hm-repeat-chip')
  await page.waitForSelector('.hm-repeat-modal', { timeout: 3_000 })
  const dayBtns = await page.$$eval('.hm-repeat__day', els => els.length)
  check(dayBtns === 0, 'weekday toggles shown before Weekly is picked')
  await page.click('.hm-repeat__opt:nth-child(4)')
  await page.waitForSelector('.hm-repeat__day', { timeout: 3_000 })
  const preTicked = await page.$$eval('.hm-repeat__day.is-on', els => els.length)
  check(preTicked === 1, `weekday pre-ticked count ${preTicked}`)
  for (const d of [1, 3, 5]) { const on = await page.$eval(`.hm-repeat__day:nth-child(${d})`, e => e.classList.contains('is-on')); if (!on) await page.click(`.hm-repeat__day:nth-child(${d})`) }
  await page.screenshot({ path: path.join(OUT, `${PREFIX}-${lang}-${theme}-${width}-repeat.png`), fullPage: false })
  await page.click('.hm-repeat-modal .btn-primary')
  await page.waitForSelector('.hm-repeat-modal', { state: 'detached', timeout: 3_000 })
  const repeatChipText = await page.$eval('.hm-add .hm-repeat-chip', e => e.textContent.trim())
  check(repeatChipText.includes(lang === 'zh' ? '周一' : 'Mon'), `repeat chip after save: "${repeatChipText}"`)
  await page.fill('.hm-add__input', '每周三次')
  const posted2 = page.waitForRequest(r => r.method() === 'POST' && /\/api\/memos\/?(\?|$)/.test(r.url()))
  await page.click('.hm-add__circle')
  const body2 = (await posted2).postDataJSON()
  check(body2.repeat_kind === 'weekdays' && Array.isArray(body2.repeat_days) && body2.repeat_days.includes(1) && body2.repeat_days.includes(3) && body2.repeat_days.includes(5) && body2.due_date, `POST body with repeat ${JSON.stringify(body2)}`)
  await page.waitForFunction(() => document.querySelector('.hm-add__input')?.value === '')
  await page.waitForSelector('.hm-task', { timeout: 10_000 })

  // Type filter: picking a type sends type= and the heading shows Clear.
  const filtered = page.waitForRequest(r => r.method() === 'GET' && /\/api\/memos\/\?.*type=study/.test(r.url()))
  await page.selectOption('.hm-type-filter', 'study')
  await filtered
  await page.waitForSelector('.hm-head__clear', { timeout: 3_000 })
  await page.waitForFunction(() => document.querySelectorAll('.hm-task').length === 1)
  await page.click('.hm-head__clear')
  await page.waitForFunction((n) => document.querySelectorAll('.hm-task').length === n, MEMOS.length)

  // Edit row: Esc cancels, Enter saves with the repeat fields; focus returns to the edit button.
  await page.click('#hm-edit-m3')
  await page.waitForSelector('.hm-task__edit', { timeout: 5_000 })
  const e = await page.evaluate(() => {
    const mr = document.querySelector('.hm-main').getBoundingClientRect()
    const edit = document.querySelector('.hm-task__edit')
    const ctrls = [...edit.querySelectorAll('input, select, button')].map(el => { const r = el.getBoundingClientRect(); return { tag: el.tagName.toLowerCase(), type: el.type, w: +r.width.toFixed(1), h: +r.height.toFixed(1), l: +r.left.toFixed(1), r: +r.right.toFixed(1) } })
    return {
      hasDueChip: !!edit.querySelector('.hm-due-chip'), hasRepeatChip: !!edit.querySelector('.hm-repeat-chip'),
      hasType: !!edit.querySelector('select'), timeVal: edit.querySelector('input[type="time"]')?.value ?? null,
      inside: ctrls.every(c => c.l >= mr.left - 0.5 && c.r <= mr.right + 0.5), minH: Math.min(...ctrls.map(c => c.h)),
      docScrollW: document.documentElement.scrollWidth, docClientW: document.documentElement.clientWidth,
    }
  })
  check(e.inside, 'edit controls leave .hm-main')
  check(e.docScrollW <= e.docClientW, `page overflows while editing: ${e.docScrollW} > ${e.docClientW}`)
  check(e.hasDueChip && e.hasRepeatChip && e.hasType, `edit row controls ${JSON.stringify(e)}`)
  check(e.timeVal === '18:45', `edit time input preloaded with "${e.timeVal}"`)
  soft(e.minH >= 30, `smallest edit control is ${e.minH}px tall`)
  await page.screenshot({ path: path.join(OUT, `${PREFIX}-${lang}-${theme}-${width}-edit.png`), fullPage: false })
  await page.keyboard.press('Escape')
  await page.waitForSelector('.hm-task__edit', { state: 'detached', timeout: 3_000 })
  const focusedAfterEsc = await page.evaluate(() => document.activeElement?.id)
  check(focusedAfterEsc === 'hm-edit-m3', `focus after Esc is on "${focusedAfterEsc}"`)
  await page.click('#hm-edit-m3')
  await page.waitForSelector('.hm-task__edit', { timeout: 5_000 })
  await page.fill('.hm-task__edit input[type="time"]', '08:15')
  const put1 = page.waitForRequest(r => r.method() === 'PUT' && /\/api\/memos\/m3/.test(r.url()))
  await page.focus('.hm-task__edit-text')
  await page.keyboard.press('Enter')
  const putBody = (await put1).postDataJSON()
  check(putBody.due_time === '08:15' && putBody.due_date === shift(1) && putBody.repeat_kind === 'none' && putBody.type === 'errand' && putBody.priority === 'low', `PUT body ${JSON.stringify(putBody)}`)
  await page.waitForSelector('.hm-task__edit', { state: 'detached', timeout: 10_000 })

  // Delete opens the ConfirmDialog (no window.confirm); cancel keeps the row.
  await page.click('.hm-task:has(#hm-edit-m1) .hm-task__act:last-child')
  await page.waitForSelector('.modal [role="dialog"]', { timeout: 3_000 })
  const dlg = await page.$eval('.modal .modal-body', e => e.textContent)
  check(dlg.includes('交房租'), `confirm dialog names the memo: "${dlg.trim().slice(0, 40)}"`)
  await page.screenshot({ path: path.join(OUT, `${PREFIX}-${lang}-${theme}-${width}-confirm.png`), fullPage: false })
  await page.click('.modal .btn-secondary')
  await page.waitForSelector('.modal', { state: 'detached', timeout: 3_000 })
  check((await page.$$('.hm-task')).length === MEMOS.length, 'cancelling the confirm removed a row')

  // Complete a repeating row: toast names the next date.
  await page.waitForSelector('.app-toast', { state: 'detached', timeout: 5_000 })
  await page.click('.hm-task:has(#hm-edit-m6) .hm-task__check')
  await page.waitForSelector('.app-toast', { timeout: 3_000 })
  const toast = await page.$eval('.app-toast', e => e.textContent.trim())
  check(toast.includes(shift(2).slice(5)), `complete toast "${toast}"`)

  // Today view: no sections. Completed view: empty state copy.
  await page.click(`.hm-nav__item:has-text("${T.today}")`)
  await page.waitForFunction(() => document.querySelectorAll('.hm-task').length === 3)
  const todayGroups = await page.$$eval('.hm-group-h', els => els.length)
  check(todayGroups === 0, `today view has ${todayGroups} section headers`)
  await page.click(`.hm-nav__item:has-text("${T.completed}")`)
  await page.waitForSelector('.hm-empty', { timeout: 5_000 })
  await page.screenshot({ path: path.join(OUT, `${PREFIX}-${lang}-${theme}-${width}-empty.png`), fullPage: false })

  check(errors.length === 0, `console errors: ${errors.join(' | ')}`)
  report.push({ tag, ...m, sections, edit: e, errors })
  await context.close()
}

// Each run has its own browser context, so they can go side by side.
await Promise.all([
  ...['zh', 'en'].flatMap(lang => [390, 1440].map(width => ({ lang, width, theme: 'light' }))),
  ...[390, 1440].map(width => ({ lang: 'zh', width, theme: 'dark' })),
].map(o => run(o).catch(e => failures.push(`${o.lang}/${o.theme}@${o.width}: ${e.message.split('\n').slice(0, 3).join(' ')}`))))

await browser.close()
for (const r of report) console.log(JSON.stringify(r))
if (failures.length) { console.error('FAIL\n' + failures.join('\n')); process.exit(1) }
console.log('ok')
