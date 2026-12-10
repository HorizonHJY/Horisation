// Memo (备忘录) page layout check — 390 + 1440, zh, mocked API.
// Measures how the left rail, the heading, the add row and the task rows line
// up, that the add/edit rows carry due-date + due-time controls, that a memo
// with due_time shows "MM-DD HH:MM" in its row, and that nothing overflows
// the page at either width. Writes screenshots for the list (long
// text + completed + overdue/today/tomorrow due), the edit row, and the empty
// state. PREFIX names the files (memo-ui-before-* / memo-ui-after-*).
//
// Env: PLAYWRIGHT_MODULE, CHROME_PATH, TEST_URL (default :5195), SHOT_DIR,
//      PREFIX (default memo-ui), STRICT=1 to fail on the alignment checks
//   npx vite --host 127.0.0.1 --port 5195
import fs from 'node:fs/promises'
import path from 'node:path'
import { fileURLToPath } from 'node:url'

const PW = process.env.PLAYWRIGHT_MODULE
const EXE = process.env.CHROME_PATH
if (!PW || !EXE) { console.error('Set PLAYWRIGHT_MODULE and CHROME_PATH'); process.exit(2) }
const { chromium } = await import(PW)
const HERE = path.dirname(fileURLToPath(import.meta.url))
const BASE = process.env.TEST_URL || 'http://127.0.0.1:5195'
const OUT = process.env.SHOT_DIR || path.resolve(HERE, '../../Doc/fix-shots/20261210')
const PREFIX = process.env.PREFIX || 'memo-ui'
const STRICT = process.env.STRICT === '1'
await fs.mkdir(OUT, { recursive: true })

const USER = { id: 1, username: 'horizon', display_name: 'Horizon', role: 'horizon', lang: 'zh', avatar_url: null }
const localISO = (d) => `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, '0')}-${String(d.getDate()).padStart(2, '0')}`
const shift = (n) => { const d = new Date(); d.setDate(d.getDate() + n); return localISO(d) }
const ts = new Date().toISOString()
const memo = (id, content, extra = {}) => ({
  id, content, type: 'todo', priority: 'normal', status: 'active', tags: [], due_date: null, due_time: null,
  list_id: null, list_name: null, completed_at: null, created_at: ts, updated_at: ts, ...extra,
})
const MEMOS = [
  memo('m1', '交房租', { due_date: shift(-2), due_time: '09:00', priority: 'high' }),
  memo('m2', '给妈妈打电话', { due_date: shift(0), due_time: '15:30', type: 'reminder' }),
  memo('m3', '去 Schnucks 买牛奶、鸡蛋、面包、香蕉、酸奶、咖啡豆，顺便看看有没有打折的洗衣液和厨房纸巾，再帮室友带一瓶酱油', { due_date: shift(1), due_time: '18:45' }),
  memo('m4', 'Read the Vite 6 migration guide and note anything that touches the dev proxy or the build output path', { type: 'idea' }),
  memo('m5', '续签 lease', { due_date: shift(-5), status: 'completed', completed_at: ts }),
]
const LISTS = [{ id: 'l1', name: 'Apartment', color: '#d97706', sort_order: 0, created_at: ts }]

async function mock(context) {
  const json = (body) => (r) => r.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify(body) })
  await context.route('**/api/**', json({ ok: true }))
  await context.route('**/api/auth/check-session', json({ ok: true, logged_in: true, local_dev: false, user: USER }))
  await context.route('**/api/friends/notifications', json({ ok: true, unread: { total: 0, by_friend: {} }, friend_requests: [], contact_requests: [] }))
  await context.route('**/api/memos/statistics', json({ ok: true, statistics: { status_stats: { active: 4, completed: 1 } } }))
  await context.route('**/api/memos/lists', json({ ok: true, lists: LISTS }))
  await context.route('**/api/memos/?**', (r) => {
    if (r.request().method() !== 'GET') return r.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify({ ok: true, memo_id: 'new' }) })
    const empty = r.request().url().includes('view=completed')
    return r.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify({ ok: true, memos: empty ? [] : MEMOS, total_count: empty ? 0 : MEMOS.length }) })
  })
}

const browser = await chromium.launch({ headless: true, executablePath: EXE })
const failures = []
const report = []
const near = (a, b, tol = 1.5) => Math.abs(a - b) <= tol

for (const width of [390, 1440]) {
  const tag = `zh@${width}`
  const check = (cond, msg) => { if (!cond) failures.push(`${tag}: ${msg}`) }
  const soft = (cond, msg) => { if (!cond) (STRICT ? failures : report).push(STRICT ? `${tag}: ${msg}` : { tag, align: msg }) }
  const context = await browser.newContext({ viewport: { width, height: width === 390 ? 844 : 900 }, hasTouch: width === 390 })
  await mock(context)
  const page = await context.newPage()
  const errors = []
  page.on('console', m => { if (m.type() === 'error' && !/Failed to load resource/.test(m.text())) errors.push(m.text()) })
  page.on('pageerror', e => errors.push(String(e)))
  await page.addInitScript(() => {
    localStorage.setItem('archbay.lang', 'zh')
    localStorage.setItem('theme', 'light')
    localStorage.setItem('archbay.nav', 'closed')
  })
  await page.goto(`${BASE}/hormemo`, { waitUntil: 'networkidle' })
  await page.waitForSelector('.hm-task', { timeout: 10_000 })
  await page.waitForTimeout(300)

  const measure = () => page.evaluate(() => {
    const box = (sel, root = document) => { const el = root.querySelector(sel); if (!el) return null; const r = el.getBoundingClientRect(); return { x: +r.left.toFixed(1), y: +(r.top + window.scrollY).toFixed(1), w: +r.width.toFixed(1), h: +r.height.toFixed(1), r: +r.right.toFixed(1) } }
    const main = document.querySelector('.hm-main')
    const mr = main.getBoundingClientRect()
    const tasks = [...document.querySelectorAll('.hm-task')]
    const overflowing = [...document.querySelectorAll('.hm-main *')].filter(el => { const r = el.getBoundingClientRect(); return r.width > 0 && (r.right > mr.right + 0.5 || r.left < mr.left - 0.5) }).map(el => el.className.toString().split(' ')[0]).slice(0, 8)
    return {
      title: document.title,
      railTitle: document.querySelector('.hm-rail__title')?.textContent ?? null,
      railAria: document.querySelector('.hm-rail')?.getAttribute('aria-label') ?? null,
      shellCols: getComputedStyle(document.querySelector('.hm-shell')).gridTemplateColumns,
      rail: box('.hm-rail'), railBrand: box('.hm-rail__brand'), navFirst: box('.hm-nav__item'),
      main: { x: +mr.left.toFixed(1), r: +mr.right.toFixed(1) },
      head: box('.hm-head'), headTitle: box('.hm-head__title'),
      add: box('.hm-add'), addCircle: box('.hm-add__circle'), addInput: box('.hm-add__input'),
      addDue: box('.hm-add input[type="date"]'), addTime: box('.hm-add input[type="time"]'), addSel: box('.hm-add select'),
      task: box('.hm-task'), check: box('.hm-task__check'), content: box('.hm-task__content'),
      due: box('.hm-task__due'), dueTexts: [...document.querySelectorAll('.hm-task__due')].map(e => e.textContent.trim()),
      dueTitles: [...document.querySelectorAll('.hm-task__due')].map(e => e.getAttribute('title')),
      addLabels: [...document.querySelectorAll('.hm-add input[type="date"], .hm-add input[type="time"]')].map(e => e.getAttribute('aria-label')),
      doneRow: box('.hm-task.is-done'), taskCount: tasks.length,
      docScrollW: document.documentElement.scrollWidth, docClientW: document.documentElement.clientWidth,
      mainScrollW: main.scrollWidth, mainClientW: main.clientWidth,
      overflowing,
    }
  })

  const m = await measure()
  check(m.docScrollW <= m.docClientW, `page overflows: ${m.docScrollW} > ${m.docClientW}`)
  check(m.mainScrollW <= m.mainClientW, `.hm-main overflows: ${m.mainScrollW} > ${m.mainClientW}`)
  check(m.overflowing.length === 0, `elements outside .hm-main: ${m.overflowing.join(', ')}`)
  check(m.taskCount === 5, `expected 5 tasks, got ${m.taskCount}`)
  // Rename + due control + alignment (soft unless STRICT so the baseline run still reports).
  soft(m.railTitle === '备忘录', `rail brand is "${m.railTitle}"`)
  soft(/^备忘录/.test(m.title), `document.title is "${m.title}"`)
  soft(!!m.addDue, 'add row has no due-date input')
  soft(m.addDue && m.addDue.w >= 120, `add due input is ${m.addDue?.w}px wide`)
  check(!!m.addTime, 'add row has no due-time input')
  check(m.addTime && m.addTime.w >= 90, `add time input is ${m.addTime?.w}px wide`)
  check(m.addTime && m.addTime.h >= 36, `add time input is ${m.addTime?.h}px tall`)
  check(m.addDue && m.addTime && near(m.addDue.y, m.addTime.y), `date y ${m.addDue?.y} vs time y ${m.addTime?.y}`)
  check(m.addLabels[1] === '截止时间', `time aria-label is "${m.addLabels[1]}"`)
  // Row label: overdue "MM-DD 09:00", today "Today 15:30", tomorrow "Tomorrow 18:45"; title carries the full value.
  check(/ 09:00$/.test(m.dueTexts[0]), `overdue row label is "${m.dueTexts[0]}"`)
  check(m.dueTexts[1] === 'Today 15:30', `today row label is "${m.dueTexts[1]}"`)
  check(m.dueTexts[2] === 'Tomorrow 18:45', `tomorrow row label is "${m.dueTexts[2]}"`)
  check(m.dueTitles[1] === `${shift(0)} 15:30`, `today row title is "${m.dueTitles[1]}"`)
  check(/^\d{4}-\d{2}-\d{2}$/.test(m.dueTitles[3] || ''), `untimed row title is "${m.dueTitles[3]}"`)
  soft(m.addInput.w >= 160, `add text input is ${m.addInput.w}px wide`)
  soft(near(m.addInput.x, m.content.x), `add input x ${m.addInput.x} vs task content x ${m.content.x}`)
  soft(near(m.addCircle.x, m.check.x), `add circle x ${m.addCircle.x} vs check x ${m.check.x}`)
  soft(near(m.headTitle.x, m.addCircle.x), `heading x ${m.headTitle.x} vs add circle x ${m.addCircle.x}`)
  if (width === 1440) {
    soft(near(m.navFirst.y, m.add.y), `first rail item top ${m.navFirst.y} vs add row top ${m.add.y}`)
    soft(near(m.railBrand.y, m.head.y), `rail brand top ${m.railBrand.y} vs heading top ${m.head.y}`)
  } else {
    soft(near(m.navFirst.x, m.headTitle.x), `first chip x ${m.navFirst.x} vs heading x ${m.headTitle.x}`)
  }
  await page.screenshot({ path: path.join(OUT, `${PREFIX}-${width}-list.png`), fullPage: true })

  // Add row: type text + set a due date, screenshot the filled controls.
  await page.fill('.hm-add__input', '明天下午三点交电费')
  if (m.addDue) await page.fill('.hm-add input[type="date"]', shift(1))
  await page.fill('.hm-add input[type="time"]', '15:00')
  // The POST carries due_time only when set; capture the body the page sends.
  const posted = page.waitForRequest(r => r.method() === 'POST' && /\/api\/memos\/?(\?|$)/.test(r.url()))
  const reloadA = page.waitForResponse(r => r.request().method() === 'GET' && /\/api\/memos\/\?/.test(r.url()))
  await page.click('.hm-add__circle')
  const body = (await posted).postDataJSON()
  check(body.due_date === shift(1) && body.due_time === '15:00', `POST body ${JSON.stringify(body)}`)
  // createMemo resets the form after the POST resolves; wait for that reset
  // (the list reload follows it) before typing again, or the reset eats the text.
  await reloadA
  await page.waitForFunction(() => document.querySelector('.hm-add__input')?.value === '')
  await page.fill('.hm-add__input', '明天下午三点交电费')
  await page.fill('.hm-add input[type="date"]', shift(1))
  await page.fill('.hm-add input[type="time"]', '15:00')
  await page.screenshot({ path: path.join(OUT, `${PREFIX}-${width}-add.png`), fullPage: false })
  // Clearing both and posting again: neither key is present.
  await page.fill('.hm-add input[type="date"]', '')
  await page.fill('.hm-add input[type="time"]', '')
  const posted2 = page.waitForRequest(r => r.method() === 'POST' && /\/api\/memos\/?(\?|$)/.test(r.url()))
  const reloadB = page.waitForResponse(r => r.request().method() === 'GET' && /\/api\/memos\/\?/.test(r.url()))
  await page.click('.hm-add__circle')
  const body2 = (await posted2).postDataJSON()
  check(!('due_date' in body2) && !('due_time' in body2), `POST body without due ${JSON.stringify(body2)}`)
  await reloadB
  await page.waitForSelector('.hm-task', { timeout: 10_000 })
  await page.waitForTimeout(300)

  // Edit row on the long task.
  await page.click('.hm-task:nth-child(3) .hm-task__act[aria-label]')
  await page.waitForSelector('.hm-task__edit', { timeout: 5_000 })
  const e = await page.evaluate(() => {
    const mr = document.querySelector('.hm-main').getBoundingClientRect()
    const edit = document.querySelector('.hm-task__edit')
    const ctrls = [...edit.querySelectorAll('input, select, button')].map(el => { const r = el.getBoundingClientRect(); return { tag: el.tagName.toLowerCase(), type: el.type, w: +r.width.toFixed(1), h: +r.height.toFixed(1), l: +r.left.toFixed(1), r: +r.right.toFixed(1) } })
    const text = edit.querySelector('input:not([type="date"])')
    return {
      hasDue: !!edit.querySelector('input[type="date"]'),
      hasTime: !!edit.querySelector('input[type="time"]'),
      timeVal: edit.querySelector('input[type="time"]')?.value ?? null,
      timeW: +(edit.querySelector('input[type="time"]')?.getBoundingClientRect().width ?? 0).toFixed(1),
      ctrls, textW: text ? +text.getBoundingClientRect().width.toFixed(1) : null,
      inside: ctrls.every(c => c.l >= mr.left - 0.5 && c.r <= mr.right + 0.5),
      minH: Math.min(...ctrls.map(c => c.h)),
      docScrollW: document.documentElement.scrollWidth, docClientW: document.documentElement.clientWidth,
    }
  })
  check(e.inside, 'edit controls leave .hm-main')
  check(e.docScrollW <= e.docClientW, `page overflows while editing: ${e.docScrollW} > ${e.docClientW}`)
  soft(e.hasDue, 'edit row has no due-date input')
  check(e.hasTime, 'edit row has no due-time input')
  check(e.timeVal === '18:45', `edit time input preloaded with "${e.timeVal}"`)
  check(e.timeW >= 90, `edit time input is ${e.timeW}px wide`)
  soft(e.textW >= 160, `edit text input is ${e.textW}px wide`)
  soft(e.minH >= 30, `smallest edit control is ${e.minH}px tall`)
  await page.screenshot({ path: path.join(OUT, `${PREFIX}-${width}-edit.png`), fullPage: false })
  // Change the time and save: PUT carries the new HH:MM. Then clear it: PUT carries null.
  await page.fill('.hm-task__edit input[type="time"]', '08:15')
  const put1 = page.waitForRequest(r => r.method() === 'PUT' && /\/api\/memos\/m3/.test(r.url()))
  await page.click('.hm-task__edit .btn-success')
  const reload1 = page.waitForResponse(r => r.request().method() === 'GET' && /\/api\/memos\/\?/.test(r.url()))
  const putBody = (await put1).postDataJSON()
  check(putBody.due_time === '08:15' && putBody.due_date === shift(1), `PUT body ${JSON.stringify(putBody)}`)
  // saveEdit closes the row and reloads the list; wait for that GET so the
  // reopen below is not undone by the pending setEditing(null).
  await reload1
  await page.waitForSelector('.hm-task__edit', { state: 'detached', timeout: 10_000 })
  await page.waitForSelector('.hm-task', { timeout: 10_000 })
  await page.waitForTimeout(300)
  await page.click('.hm-task:nth-child(3) .hm-task__act[aria-label="Edit"]')
  await page.waitForSelector('.hm-task__edit', { timeout: 5_000 })
  await page.fill('.hm-task__edit input[type="time"]', '')
  const put2 = page.waitForRequest(r => r.method() === 'PUT' && /\/api\/memos\/m3/.test(r.url()))
  await page.click('.hm-task__edit .btn-success')
  const putBody2 = (await put2).postDataJSON()
  check(putBody2.due_time === null, `PUT body after clearing ${JSON.stringify(putBody2)}`)
  await page.waitForSelector('.hm-task', { timeout: 10_000 })

  // Empty state: the Completed view returns nothing in the mock.
  await page.click('.hm-nav__item:has-text("Completed")')
  await page.waitForSelector('.hm-empty', { timeout: 5_000 })
  await page.screenshot({ path: path.join(OUT, `${PREFIX}-${width}-empty.png`), fullPage: false })

  check(errors.length === 0, `console errors: ${errors.join(' | ')}`)
  report.push({ tag, ...m, edit: e, errors })
  await context.close()
}

await browser.close()
for (const r of report) console.log(JSON.stringify(r))
if (failures.length) { console.error('FAIL\n' + failures.join('\n')); process.exit(1) }
console.log('ok')
