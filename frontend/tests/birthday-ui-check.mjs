// Full Chromium: 390/1440 × en/zh × light/dark, mocked API + real app DOM.
// Set CHROME_PATH and PLAYWRIGHT_MODULE; optionally TEST_URL / SHOT_DIR.
import assert from 'node:assert/strict'
import fs from 'node:fs/promises'
import path from 'node:path'
import en from '../src/i18n/en.js'
import zh from '../src/i18n/zh.js'
import { ensureServer } from './smoke-lib.mjs'

if (!process.env.CHROME_PATH || !process.env.PLAYWRIGHT_MODULE || /headless.shell/i.test(process.env.CHROME_PATH)) {
  throw new Error('Set CHROME_PATH to full Chromium and PLAYWRIGHT_MODULE to the installed Playwright module')
}
const module = await import(process.env.PLAYWRIGHT_MODULE)
const chromium = module.chromium ?? module.default?.chromium
const server = await ensureServer({ port: 5199 })
const base = server.base, out = process.env.SHOT_DIR || '/tmp/hz-birthday-ui'
await fs.mkdir(out, { recursive: true })
const browser = await chromium.launch({ headless: true, executablePath: process.env.CHROME_PATH })
const reports = []
const make = (id, extra = {}) => ({
  id, name: id, calendar: 'solar', solar_month: 12, solar_day: 19, solar_year: 1996,
  lunar_month: 11, lunar_day: 11, lunar_year: 1996, lunar_leap: 0, linked_username: null, note: null,
  next_date: '2026-12-19', days_until: 0, turning_age: 30, solar_label: '12-19',
  lunar_label_zh: '冬月十一', lunar_label_en: '11/11', convertible: true, ...extra,
})
const FRIEND = 'hidden_friend_handle', NAMELESS_FRIEND = 'hidden_nameless_handle', STALE_FRIEND = 'hidden_stale_handle'
const initial = [
  make('today', { name: 'Alice', linked_username: FRIEND }),
  make('leap', { name: 'Lunar friend', calendar: 'lunar', solar_year: 2000, lunar_year: 2000,
    next_date: '2025-08-08', solar_label: '08-08', lunar_month: 6, lunar_day: 15, lunar_leap: 1,
    lunar_label_zh: '闰六月十五', lunar_label_en: '6/15 (leap)', days_until: 3, turning_age: 25 }),
  make('month', { name: 'Yearless solar', solar_year: null, lunar_year: null, lunar_month: null, lunar_day: null,
    lunar_label_zh: null, lunar_label_en: null, next_date: '2027-01-08', solar_label: '01-08', days_until: 20, turning_age: null }),
  make('later', { name: 'Later birthday', days_until: 80, linked_username: STALE_FRIEND }),
  make('unavailable', { name: 'Unavailable', calendar: 'lunar', days_until: null, next_date: null,
    convertible: false, turning_age: null, solar_label: null, lunar_label_zh: null, lunar_label_en: null }),
]

async function setup(context, lang) {
  let rows = structuredClone(initial), failSave = false, failLoad = false
  const requests = [], expectedFailures = new Set()
  const reply = (route, data, status = 200) => route.fulfill({ status, contentType: 'application/json', body: JSON.stringify(data) })
  await context.route('**/api/**', async route => {
    const req = route.request(), url = new URL(req.url()), method = req.method(), pathname = url.pathname
    if (pathname === '/api/auth/check-session') return reply(route, { ok: true, logged_in: true, local_dev: false, user: { username: 'reader', display_name: 'Reader', role: 'user', lang } })
    if (pathname === '/api/friends/notifications') return reply(route, { ok: true, unread: { total: 0, by_friend: {} }, friend_requests: [], contact_requests: [] })
    if (pathname === '/api/friends/list') return reply(route, { friends: [{ username: FRIEND, display_name: 'Friend Name' }, { username: NAMELESS_FRIEND, display_name: null }] })
    if (pathname === '/api/memos/lists') return reply(route, { lists: [{ id: 'project', name: 'Project', color: null }] })
    if (pathname.startsWith('/api/memos')) {
      requests.push({ method, path: pathname + url.search }); return reply(route, { memos: [] })
    }
    if (!pathname.startsWith('/api/birthdays')) return reply(route, { ok: true })
    requests.push({ method, path: pathname, body: req.postData() ? req.postDataJSON() : null })
    if (pathname.startsWith('/api/birthdays/lunar-year/')) {
      const year = Number(pathname.split('/').at(-1))
      if (year === 2023) await new Promise(resolve => setTimeout(resolve, 180))
      return reply(route, { leap_month: year === 2025 ? 6 : year === 2023 ? 2 : 0 })
    }
    if (pathname === '/api/birthdays' && method === 'GET') {
      if (failLoad) { expectedFailures.add(pathname); return reply(route, { ok: false, code: 'BAD_BIRTHDAY' }, 400) }
      return reply(route, { birthdays: rows })
    }
    if (method === 'POST' || method === 'PUT') {
      if (failSave) { expectedFailures.add(pathname); return reply(route, { ok: false, code: 'BAD_LUNAR_DATE' }, 400) }
      const id = method === 'POST' ? 'created' : pathname.split('/').at(-1)
      const birthday = make(id, { ...req.postDataJSON(), days_until: 6,
        lunar_label_zh: '闰六月十五', lunar_label_en: '6/15 (leap)', solar_label: '08-08', next_date: '2025-08-08' })
      rows = method === 'POST' ? [...rows, birthday] : rows.map(b => b.id === id ? birthday : b)
      return reply(route, { birthday }, method === 'POST' ? 201 : 200)
    }
    if (method === 'DELETE') { rows = rows.filter(b => b.id !== pathname.split('/').at(-1)); return reply(route, { ok: true }) }
    return reply(route, { ok: true })
  })
  return { requests, expectedFailures, setFailSave: v => { failSave = v }, setFailLoad: v => { failLoad = v }, clear: () => { rows = [] } }
}

async function assertNoUsernames(page, label) {
  const text = (await page.locator('.hm-bday-pane, [role="dialog"]').allTextContents()).join('\n')
  for (const username of [FRIEND, NAMELESS_FRIEND, STALE_FRIEND]) {
    assert.ok(!text.includes(username), `${label}: username must not appear in birthday text: ${username}`)
  }
}

async function layout(page, label) {
  await assertNoUsernames(page, label)
  const result = await page.evaluate(() => {
    const rgb = color => { const n = color.match(/[\d.]+/g)?.map(Number) || [0, 0, 0]; return [...n.slice(0, 3), n[3] ?? 1] }
    const blend = (a, b) => [...a.slice(0, 3).map((v, i) => v * a[3] + b[i] * (1 - a[3])), 1]
    const luminance = c => c.slice(0, 3).map(v => v / 255).map(v => v <= .04045 ? v / 12.92 : ((v + .055) / 1.055) ** 2.4).reduce((sum, v, i) => sum + v * [.2126, .7152, .0722][i], 0)
    const contrast = el => {
      const chain = []; for (let n = el; n; n = n.parentElement) chain.unshift(n)
      const bg = chain.reduce((acc, n) => blend(rgb(getComputedStyle(n).backgroundColor), acc), [255, 255, 255, 1])
      const fg = blend(rgb(getComputedStyle(el).color), bg)
      return (Math.max(luminance(fg), luminance(bg)) + .05) / (Math.min(luminance(fg), luminance(bg)) + .05)
    }
    const text = [...document.querySelectorAll('.hm-bday-name, .hm-bday-primary, .hm-bday-secondary, .hm-bday-note, .hm-bday-countdown span, .hm-bday-countdown small, .hm-bday-pane h1, .hm-bday-pane h2, .hm-bday-import, .hm-bday-actions a, .hm-bday-actions button, .hm-bday-tools .btn, .hm-bday-form label, .hm-bday-form legend, .hm-bday-form small, .hm-bday-form .btn')].filter(e => e.getClientRects().length && e.textContent.trim())
    return {
      root: !!document.querySelector('#root')?.textContent.trim(), theme: document.documentElement.dataset.theme, overflow: document.documentElement.scrollWidth > innerWidth + 1,
      clipped: [...document.querySelectorAll('.hm-bday-pane, .hm-bday-row, .hm-bday-form, .hm-bday-field')].filter(e => {
        const r = e.getBoundingClientRect(); return r.left < -1 || r.right > innerWidth + 1 || e.scrollWidth > e.clientWidth + 1
      }).map(e => e.className),
      minContrast: Math.min(...text.map(contrast)),
      lowContrast: text.map(e => ({ text: e.textContent.trim().slice(0, 50), ratio: +contrast(e).toFixed(2) })).filter(e => e.ratio < 4.5),
    }
  })
  assert.ok(result.root && !result.overflow, `${label}: root/overflow ${JSON.stringify(result)}`)
  assert.deepEqual(result.clipped, [], `${label}: clipped components`)
  assert.deepEqual(result.lowContrast, [], `${label}: text contrast below 4.5:1`)
  return result
}

async function run({ lang, width, theme }) {
  const tag = `${lang}-${width}-${theme}`, dictionary = lang === 'zh' ? zh : en, T = dictionary.birthday
  const context = await browser.newContext({ viewport: { width, height: width === 390 ? 844 : 1000 }, hasTouch: width === 390, timezoneId: 'Asia/Tokyo' })
  const mock = await setup(context, lang)
  await context.addInitScript(({ lang, theme }) => {
    localStorage.setItem('archbay.lang', lang); localStorage.setItem('theme', theme); localStorage.setItem('archbay.nav', 'closed')
  }, { lang, theme })
  const page = await context.newPage(), errors = []
  page.on('pageerror', error => errors.push(String(error)))
  page.on('console', message => {
    if (message.type() !== 'error') return
    const url = message.location().url
    if (/Failed to load resource/.test(message.text()) && url?.startsWith('http') && mock.expectedFailures.has(new URL(url).pathname)) return
    errors.push(message.text())
  })
  await page.goto(`${base}/hormemo/birthdays`, { waitUntil: 'networkidle' })
  await page.locator('.hm-bday-row').first().waitFor()
  assert.equal(await page.locator('[role="dialog"]').count(), 0, `${tag}: modal starts closed`)
  assert.equal(await page.locator('.hm-bday-pane h1').innerText(), T.title)
  assert.deepEqual(await page.locator('.hm-bday-section').evaluateAll(nodes => nodes.map(e => e.dataset.section)), ['today', 'week', 'month', 'later'])
  const leap = page.locator('[data-id="leap"]')
  assert.ok((await leap.locator('.hm-bday-primary').innerText()).startsWith(T.lunarLabel.replace('{text}', lang === 'zh' ? '闰六月十五' : '6/15 (leap)')))
  assert.ok((await leap.locator('.hm-bday-secondary').innerText()).startsWith(lang === 'zh' ? '公历 8月8日' : 'Solar Aug 8'))
  assert.equal(await page.locator('[data-id="month"] .hm-bday-secondary').count(), 0)
  assert.equal(await page.locator('[data-id="today"] .hm-bday-countdown span').innerText(), T.today)
  assert.equal(await page.locator('[data-id="today"] .hm-bday-countdown small').innerText(), T.turning.replace('{age}', '30'))
  assert.equal(await page.locator('[data-id="today"] .hm-bday-name a').getAttribute('href'), `/u/${FRIEND}`)
  assert.equal(await page.locator('[data-id="today"] .hm-bday-name a').innerText(), 'Alice')
  assert.equal(await page.locator('a[href="/api/birthdays.ics"][download]').count(), 1)
  assert.equal(await leap.locator('a[download]').getAttribute('href'), '/api/birthdays/leap.ics')
  assert.equal(await page.locator('[data-id="unavailable"] a[download]').count(), 0)
  assert.equal(await page.locator('[data-id="unavailable"] .hm-bday-countdown span').innerText(), T.cannotConvert)
  const indexLayout = await layout(page, `${tag}/list`)
  assert.equal(indexLayout.theme, theme)
  await page.screenshot({ path: path.join(out, `${tag}-list.png`), fullPage: true })

  await page.locator('[data-id="later"] button').first().click()
  await page.locator(`#hm-bday-friend option[value="${FRIEND}"]`).waitFor({ state: 'attached' })
  assert.equal(await page.locator('#hm-bday-friend').inputValue(), STALE_FRIEND)
  assert.equal(await page.locator('#hm-bday-friend option:checked').textContent(), dictionary.common.member)
  await assertNoUsernames(page, `${tag}/stale-friend`)
  await page.locator('.hm-bday-form button[type="submit"]').click()
  await page.locator('.hm-bday-form').waitFor({ state: 'detached' })
  assert.equal(mock.requests.findLast(r => r.method === 'PUT').body.linked_username, STALE_FRIEND)

  await page.locator('.hm-bday-add').click()
  await page.locator('.hm-bday-form').waitFor()
  await page.keyboard.press('Escape')
  assert.equal(await page.locator('[role="dialog"]').count(), 0)
  assert.ok(await page.locator('.hm-bday-add').evaluate(el => el === document.activeElement))
  await page.locator('.hm-bday-add').click()
  await page.locator('#hm-bday-name').fill('New Lunar')
  await page.locator(`#hm-bday-friend option[value="${NAMELESS_FRIEND}"]`).waitFor({ state: 'attached' })
  assert.equal(await page.locator(`#hm-bday-friend option[value="${FRIEND}"]`).textContent(), 'Friend Name')
  await page.locator('#hm-bday-friend').selectOption(NAMELESS_FRIEND)
  assert.equal(await page.locator('#hm-bday-friend option:checked').textContent(), dictionary.common.member)
  await assertNoUsernames(page, `${tag}/nameless-friend`)
  await page.locator('#hm-bday-day').selectOption('31')
  await page.locator('#hm-bday-month').selectOption('4')
  assert.equal(await page.locator('#hm-bday-day').inputValue(), '30')
  await page.locator('#hm-bday-month').selectOption('2')
  assert.equal(await page.locator('#hm-bday-day').inputValue(), '29')
  await page.locator('#hm-bday-year').fill('1991')
  await page.locator('#hm-bday-month').selectOption('1')
  await page.locator('#hm-bday-day').selectOption('31')
  await page.locator('#hm-bday-month').selectOption('2')
  assert.equal(await page.locator('#hm-bday-day').inputValue(), '28')
  await page.locator('#hm-bday-month').selectOption('7')
  await page.locator('#hm-bday-day').selectOption('20')
  await page.locator('#hm-bday-year').fill('1991')
  await page.locator('#hm-bday-note').fill('A private note')
  await page.locator('#hm-bday-friend').selectOption(FRIEND)
  await page.locator('#hm-bday-lunar').check()
  assert.equal(await page.locator('#hm-bday-year').inputValue(), '')
  await page.locator('#hm-bday-month').selectOption('6')
  await page.locator('#hm-bday-day').selectOption('15')
  if (lang === 'zh') assert.equal(await page.locator('#hm-bday-day option:checked').innerText(), '十五')
  await page.locator('#hm-bday-leap').check()
  await page.locator('#hm-bday-solar').check()
  assert.equal(await page.locator('#hm-bday-month').inputValue(), '7')
  assert.equal(await page.locator('#hm-bday-day').inputValue(), '20')
  assert.equal(await page.locator('#hm-bday-year').inputValue(), '1991')
  await page.locator('#hm-bday-lunar').check()
  assert.equal(await page.locator('#hm-bday-month').inputValue(), '6')
  assert.equal(await page.locator('#hm-bday-day').inputValue(), '15')
  assert.ok(await page.locator('#hm-bday-leap').isChecked())
  assert.equal(await page.locator('#hm-bday-note').inputValue(), 'A private note')
  assert.equal(await page.locator('#hm-bday-friend').inputValue(), FRIEND)

  await page.locator('#hm-bday-year').fill('2025')
  await page.locator('#hm-bday-month option[value="-6"]').waitFor({ state: 'attached' })
  assert.equal(await page.locator('#hm-bday-month').inputValue(), '-6')
  assert.equal(await page.locator('#hm-bday-leap').count(), 0)
  await Promise.all([page.waitForResponse(r => r.url().endsWith('/api/birthdays/lunar-year/2026')), page.locator('#hm-bday-year').fill('2026')])
  assert.equal(await page.locator('#hm-bday-month option[value^="-"]').count(), 0)
  assert.equal(await page.locator('#hm-bday-month').inputValue(), '6')
  // Reject stale leap-month results after a rapid year change.
  const staleResponse = page.waitForResponse(r => r.url().endsWith('/api/birthdays/lunar-year/2023'))
  await Promise.all([page.waitForRequest(r => r.url().endsWith('/api/birthdays/lunar-year/2023')), page.locator('#hm-bday-year').fill('2023')])
  await page.locator('#hm-bday-year').fill('2025')
  await page.locator('#hm-bday-month option[value="-6"]').waitFor({ state: 'attached' })
  await page.locator('#hm-bday-month').selectOption('-6')
  await staleResponse
  assert.equal(await page.locator('#hm-bday-month').inputValue(), '-6')
  assert.equal(await page.locator('#hm-bday-month option[value="-2"]').count(), 0)
  const formLayout = await layout(page, `${tag}/form`)
  await page.screenshot({ path: path.join(out, `${tag}-form.png`), fullPage: true })

  mock.setFailSave(true)
  await page.locator('.hm-bday-form button[type="submit"]').click()
  await page.locator('.hm-bday-form [role="alert"]').waitFor()
  assert.equal(await page.locator('.hm-bday-form [role="alert"]').innerText(), dictionary.errors.BAD_LUNAR_DATE)
  assert.equal(await page.locator('#hm-bday-name').inputValue(), 'New Lunar')
  mock.setFailSave(false)
  await page.locator('.hm-bday-form button[type="submit"]').click()
  await page.locator('[data-id="created"]').waitFor()
  assert.equal(await page.locator('[role="dialog"]').count(), 0)
  const created = mock.requests.findLast(r => r.method === 'POST')
  assert.equal(created.body.lunar_year, 2025)
  assert.equal(created.body.solar_year, null)
  assert.equal(created.body.lunar_leap, true)
  assert.equal(created.body.linked_username, FRIEND)
  assert.equal(created.body.note, 'A private note')
  await page.locator('[data-id="created"] button').first().click()
  assert.equal(await page.locator('#hm-bday-year').inputValue(), '2025')
  await page.locator('#hm-bday-name').fill('Updated Lunar')
  await page.locator('.hm-bday-form button[type="submit"]').click()
  await page.getByText('Updated Lunar', { exact: true }).waitFor()
  assert.equal(mock.requests.findLast(r => r.method === 'PUT').body.lunar_year, 2025)
  await page.locator('[data-id="created"] button').last().click()
  assert.ok((await page.locator('[role="dialog"]').innerText()).includes('Updated Lunar'))
  await assertNoUsernames(page, `${tag}/delete-confirmation`)
  await page.locator('[role="dialog"] .btn-secondary').click()
  assert.equal(mock.requests.filter(r => r.method === 'DELETE').length, 0)
  await page.locator('[data-id="created"] button').last().click()
  await page.locator('[role="dialog"] .btn-danger').click()
  await page.locator('[data-id="created"]').waitFor({ state: 'detached' })
  assert.equal(mock.requests.filter(r => r.method === 'DELETE').length, 1)

  await page.locator('[data-id="leap"] button').first().click()
  await page.locator('#hm-bday-solar').check()
  await page.locator('#hm-bday-year').fill('1999')
  await page.locator('.hm-bday-form button[type="submit"]').click()
  await page.locator('.hm-bday-form').waitFor({ state: 'detached' })
  assert.equal(mock.requests.findLast(r => r.method === 'PUT').body.solar_year, 1999)
  assert.equal(mock.requests.findLast(r => r.method === 'PUT').body.lunar_year, null)
  await page.locator('.hm-nav__item').filter({ hasText: dictionary.memo.view.inbox }).click()
  await page.locator('.hm-add').waitFor()
  assert.equal(new URL(page.url()).pathname, '/hormemo')
  assert.equal(await page.locator('.hm-bday-pane').count(), 0)
  await page.locator('.hm-nav__item').filter({ hasText: T.title }).click()
  await page.locator('.hm-bday-row').first().waitFor()
  assert.equal(new URL(page.url()).pathname, '/hormemo/birthdays')
  await page.locator('.hm-nav__item--project').click()
  await page.locator('.hm-add').waitFor()
  assert.equal(await page.locator('.hm-head__title').innerText(), 'Project')
  assert.ok(mock.requests.some(r => r.path.includes('list_id=project')))
  assert.ok(!mock.requests.some(r => r.path.includes('view=birthdays')))
  await page.locator('.hm-nav__item').filter({ hasText: T.title }).click()
  await page.locator('.hm-bday-row').first().waitFor()
  mock.clear()
  await page.reload({ waitUntil: 'networkidle' })
  await page.getByText(T.empty, { exact: true }).waitFor()
  assert.equal(await page.locator('a[download]').count(), 0)
  await layout(page, `${tag}/empty`)
  mock.setFailLoad(true)
  await page.reload({ waitUntil: 'networkidle' })
  await page.locator('.hm-bday-pane [role="alert"]').waitFor()
  mock.setFailLoad(false)
  await page.locator('.hm-bday-pane [role="alert"] button').click()
  await page.getByText(T.empty, { exact: true }).waitFor()
  assert.deepEqual(errors, [], `${tag}: page/console errors`)
  reports.push({ tag, indexLayout, formLayout, errors })
  await context.close()
}

try {
  for (const lang of ['en', 'zh']) for (const width of [390, 1440]) for (const theme of ['light', 'dark']) await run({ lang, width, theme })
  await fs.writeFile(path.join(out, 'report.json'), JSON.stringify(reports, null, 2))
  console.log(`PASS: ${reports.length} birthday cases; screenshots and contrast report: ${out}`)
} finally { await browser.close(); await server.stop() }
