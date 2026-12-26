// User Management → Invite Codes → Extend, at 390 and 1440 in English and
// Chinese, against a mocked API: the +30 result for a live and an expired
// code, the line under the date, what blocks Save, the request that is sent,
// a server refusal inside the dialog, and that an admin sees no codes at all.
//
//   PLAYWRIGHT_MODULE=/abs/playwright-core/index.mjs CHROME_PATH=/abs/chrome \
//     SHOT_DIR=/abs/outside/the/repo node tests/invite-extend-check.mjs
//
// Screenshots are written only when SHOT_DIR is set. Exits 1 on any FAIL.
import { mkdirSync } from 'node:fs'
import path from 'node:path'
import {
  USER, VIEWPORTS, collectErrors, ensureServer, json, launchBrowser, loadPlaywright,
  mockApi, printTable, quietInit,
} from './smoke-lib.mjs'
import { translate } from '../src/i18n/dict.js'
import { EXTEND_DAYS, addDays, utcToday } from '../src/lib/inviteDates.js'

const SHOTS = process.env.SHOT_DIR
if (SHOTS) mkdirSync(SHOTS, { recursive: true })

const TODAY = utcToday()
const row = (id, code, from, to) => ({
  id, code, valid_from: addDays(TODAY, from), valid_to: addDays(TODAY, to),
  created_by: 'horizon', created_at: '2026-01-01T00:00:00',
})
const CODES = [row(1, 'TEST-ACTIVE', -20, 10), row(2, 'TEST-EXPIRED', -90, -60), row(3, 'TEST-UPCOMING', 5, 35)]

const rows = []
const { chromium } = await loadPlaywright()
const server = await ensureServer()
const browser = await launchBrowser(chromium)

async function run(width, lang, theme) {
  const t = (key, params) => translate(lang, key, params)
  const out = { case: `${width} ${lang} ${theme}`, checks: 0, fail: [] }
  const check = (name, ok, detail = '') => {
    out.checks += 1
    if (!ok) out.fail.push(name + (detail ? ` (${detail})` : ''))
  }
  const context = await browser.newContext({ viewport: VIEWPORTS[width], deviceScaleFactor: 2 })
  await mockApi(context)
  let codes = CODES.map(c => ({ ...c }))
  const sent = []
  let refuse = null
  await context.route('**/api/auth/invite-codes', (route) => json({ ok: true, codes })(route))
  await context.route('**/api/auth/invite-codes/*', (route) => {
    const id = Number(route.request().url().split('/').pop())
    const body = route.request().postDataJSON()
    sent.push([route.request().method(), id, body])
    if (refuse) return json({ ok: false, code: refuse, error: 'x' }, 404)(route)
    codes = codes.map(c => (c.id === id ? { ...c, ...body } : c))
    return json({ ok: true, invite_code: codes.find(c => c.id === id) })(route)
  })
  const page = await context.newPage()
  await quietInit(page, lang, theme)
  const errors = collectErrors(page)
  await page.goto(`${server.base}/admin`, { waitUntil: 'networkidle' })
  const shot = (name) => SHOTS && page.screenshot({ path: path.join(SHOTS, `${name}-${width}-${lang}-${theme}.png`) })
  const extend = (code) => page.getByRole('button', { name: t('admin.codes.extendLabel', { code }), exact: true })
  const dialog = page.getByRole('dialog')
  const date = page.locator('#extend-date')
  const note = page.locator('#extend-note')
  const save = dialog.getByRole('button', { name: t('admin.codes.extendSave'), exact: true })
  const result = (d) => t('admin.codes.extendResult', { date: d })

  // 1. The list: one Extend per code, on screen without scrolling sideways.
  await extend('TEST-ACTIVE').scrollIntoViewIfNeeded()
  for (const c of CODES) check(`extend button ${c.code}`, await extend(c.code).count() === 1)
  await page.locator('#invite-codes').evaluate(el => el.scrollIntoView())
  await page.locator('#invite-codes .table-responsive').evaluate(el => { el.scrollLeft = 0 })
  const box = await extend('TEST-EXPIRED').boundingBox()
  check('extend button inside the screen', box.x >= 0 && box.x + box.width <= width, JSON.stringify(box))
  const table = await page.locator('#invite-codes .table-responsive').evaluate(el => el.scrollWidth - el.clientWidth)
  check('every column and both buttons on screen', table <= 0, `${table}px hidden`)
  await shot('list')

  // 2. A live code: +30 from its own end, Save sends exactly that.
  await extend('TEST-ACTIVE').click()
  const activeEnd = CODES[0].valid_to
  const activePlus = addDays(activeEnd, EXTEND_DAYS)
  check('opens on +30 from the end', await date.inputValue() === activePlus)
  check('final date in words', (await note.innerText()).trim() === result(activePlus))
  check('says what +30 counts from', (await page.locator('#extend-base').innerText()) === t('admin.codes.extendFromEnd', { n: EXTEND_DAYS }))
  const fits = await dialog.evaluate(el => el.scrollWidth <= el.clientWidth + 1 && el.getBoundingClientRect().right <= window.innerWidth)
  check('dialog fits', fits)
  await shot('active')

  // 3. What each picked date does.
  await date.fill(addDays(CODES[0].valid_from, -1))
  check('before the start is refused', (await note.innerText()).trim() === t('errors.INVITE_DATE_ORDER') && await save.isDisabled())
  await shot('before-start')
  await date.fill('')
  check('empty date is refused', (await note.innerText()).trim() === t('errors.INVITE_DATE_INVALID') && await save.isDisabled())
  await date.fill(activeEnd)
  check('unchanged date cannot be saved', await save.isDisabled())
  await date.fill(addDays(TODAY, -1))
  check('a past date is called out', (await note.innerText()).trim() === t('admin.codes.extendStillExpired') && await save.isEnabled())
  await date.fill(TODAY)
  check('an earlier end is called out', (await note.innerText()).includes(t('admin.codes.extendShorter')))
  await dialog.getByRole('button', { name: t('admin.codes.extendPlus', { n: EXTEND_DAYS }) }).click()
  check('+30 does not stack', await date.inputValue() === activePlus)
  check('nothing sent yet', sent.length === 0)

  // 4. A refusal stays inside the dialog.
  refuse = 'INVITE_CODE_NOT_FOUND'
  await save.click()
  await page.locator('[data-extend-error]').waitFor({ timeout: 5000 })
  check('server refusal is translated', (await page.locator('[data-extend-error]').innerText()).trim() === t('errors.INVITE_CODE_NOT_FOUND'))
  refuse = null
  await page.keyboard.press('Escape')
  check('Escape closes', await dialog.count() === 0)

  // 5. An expired code: +30 from today, and the row turns active.
  await extend('TEST-EXPIRED').click()
  const expiredPlus = addDays(TODAY, EXTEND_DAYS)
  check('expired: +30 from today', await date.inputValue() === expiredPlus)
  check('expired: says so', (await page.locator('#extend-base').innerText()) === t('admin.codes.extendFromToday', { n: EXTEND_DAYS }))
  await shot('expired')
  sent.length = 0
  await save.click()
  await dialog.waitFor({ state: 'detached', timeout: 5000 })
  check('request', JSON.stringify(sent) === JSON.stringify([['PATCH', 2, { valid_to: expiredPlus }]]), JSON.stringify(sent))
  const tr = page.locator('#invite-codes tbody tr', { hasText: 'TEST-EXPIRED' })
  check('row shows the new end', (await tr.innerText()).includes(expiredPlus))
  check('row is active again', (await tr.innerText()).includes(t('admin.codes.statusActive')))
  check('start date unchanged', (await tr.innerText()).includes(CODES[1].valid_from))
  check('confirmation shown', (await page.locator('body').innerText()).includes(t('admin.codes.extended', { code: 'TEST-EXPIRED', date: expiredPlus })))
  await shot('saved')

  const overflow = await page.evaluate(() => document.scrollingElement.scrollWidth - window.innerWidth)
  check('no horizontal page scroll', overflow <= 0, `${overflow}px`)
  check('no page errors', errors.pageerrors.length + errors.consoleErrors.length === 0, [...errors.pageerrors, ...errors.consoleErrors].join(' | ').slice(0, 300))
  await context.close()
  rows.push(out)
}

async function adminSeesNothing() {
  const out = { case: 'admin role', checks: 1, fail: [] }
  const context = await browser.newContext({ viewport: VIEWPORTS[1440] })
  await mockApi(context, { user: { ...USER, username: 'boss', role: 'admin' } })
  const page = await context.newPage()
  await quietInit(page)
  await page.goto(`${server.base}/admin`, { waitUntil: 'networkidle' })
  if (await page.locator('.page-title').count() !== 1 || await page.locator('#invite-codes').count() !== 0) out.fail.push('codes hidden from admin')
  await context.close()
  rows.push(out)
}

try {
  await Promise.all([
    ...[390, 1440].flatMap(w => ['en', 'zh'].map(l => run(w, l, 'light'))),
    run(390, 'zh', 'dark'),
    adminSeesNothing(),
  ])
} finally {
  await browser.close()
  await server.stop()
}
printTable(rows.map(r => ({ case: r.case, checks: r.checks, result: r.fail.length ? 'FAIL ' + r.fail.join('; ') : 'ok' })), ['case', 'checks', 'result'])
process.exit(rows.some(r => r.fail.length) ? 1 : 0)
