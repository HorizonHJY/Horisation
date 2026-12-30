// Register page: the username rule, the live "is it free" line and the
// display-name note, at 390 and 1440 in English and Chinese, against a mocked
// API. Takes the screenshots for the three states (available / taken / not
// allowed) and asserts what each state says.
//
//   PLAYWRIGHT_MODULE=/abs/playwright-core/index.mjs CHROME_PATH=/abs/chrome \
//     node tests/register-username-check.mjs
//
// Starts Vite itself unless TEST_URL is set. Exits 1 on any FAIL.
import { mkdirSync, writeFileSync } from 'node:fs'
import path from 'node:path'
import {
  FRONTEND, VIEWPORTS, collectErrors, ensureServer, json, launchBrowser, loadPlaywright,
  mockApi, printTable, quietInit,
} from './smoke-lib.mjs'
import { translate } from '../src/i18n/dict.js'
import { USERNAME_MIN, USERNAME_MAX } from '../src/lib/username.js'

const SHOTS = path.resolve(FRONTEND, '../Doc/fix-shots/2026-12-24-username-rules')
mkdirSync(SHOTS, { recursive: true })

const INVITE = 'WELCOME2026'
const TAKEN = 'horizon'                       // stored spelling in the mock
const ZH_NAME = '\u5c0f\u660e\u540c\u5b66'    // four Chinese characters
const limits = { min: USERNAME_MIN, max: USERNAME_MAX }

/* The mocked server, with the real route's order: invite, rule, taken. */
function availability(calls) {
  return (route) => {
    const body = route.request().postDataJSON() || {}
    calls.push(body)
    if (body.invite_code !== INVITE) {
      return { status: 403, body: { ok: false, code: 'INVITE_INVALID', error: 'Invalid or expired invite code' } }
    }
    if (!/^[A-Za-z0-9_]+$/.test(body.username || '')) return { body: { ok: true, available: false, code: 'USERNAME_INVALID_CHARS' } }
    if (String(body.username).toLowerCase() === TAKEN) return { body: { ok: true, available: false, code: 'USERNAME_TAKEN' } }
    return { body: { ok: true, available: true } }
  }
}

const rows = []
const report = []
let failed = false

function check(row, name, ok, detail = '') {
  row.checks += 1
  if (!ok) {
    row.fail.push(name + (detail ? ` (${detail})` : ''))
    failed = true
  }
}

async function layout(page) {
  return page.evaluate(() => {
    const doc = document.scrollingElement
    const clipped = []
    for (const id of ['reg-username-rule', 'reg-username-status', 'reg-display_name-hint']) {
      const el = document.getElementById(id)
      if (!el) { clipped.push(id + ':missing'); continue }
      const r = el.getBoundingClientRect()
      if (r.left < 0 || r.right > window.innerWidth + 0.5 || el.scrollWidth > el.clientWidth + 1) clipped.push(id)
    }
    return { overflow: doc.scrollWidth - window.innerWidth, clipped }
  })
}

const { chromium } = await loadPlaywright()
const server = await ensureServer()
const browser = await launchBrowser(chromium)

try {
  for (const width of [390, 1440]) {
    for (const lang of ['en', 'zh']) {
      const t = (key, params) => translate(lang, key, params)
      const other = lang === 'en' ? 'zh' : 'en'
      const row = { case: `${width} ${lang}`, checks: 0, fail: [] }
      const context = await browser.newContext({ viewport: VIEWPORTS[width], deviceScaleFactor: 2 })
      await mockApi(context, { loggedIn: false })
      const calls = []
      await context.route('**/api/auth/username-available', (route) => {
        const { status = 200, body } = availability(calls)(route)
        return json(body, status)(route)
      })
      await context.route('**/api/auth/signup', json({ ok: false, code: 'USERNAME_TAKEN', error: 'Username already exists' }, 409))
      const page = await context.newPage()
      await quietInit(page, lang)
      const errors = collectErrors(page)
      let loads = 0
      page.on('load', () => { loads += 1 })
      await page.goto(`${server.base}/register`, { waitUntil: 'networkidle' })

      const status = page.locator('#reg-username-status')
      const username = page.locator('#reg-username')
      const shot = (name) => page.screenshot({ path: path.join(SHOTS, `register-${width}-${lang}-${name}.png`), fullPage: true })
      const tone = () => status.getAttribute('data-tone')

      // 1. Before anything is typed: the rule and the display-name note.
      check(row, 'rule shown', (await page.locator('#reg-username-rule').innerText()) === t('auth.usernameRule', limits))
      check(row, 'display-name note shown', (await page.locator('#reg-display_name-hint').innerText()) === t('auth.displayNameHint'))
      check(row, 'no verdict yet', (await status.innerText()).trim() === '' && (await tone()) === null)
      check(row, 'invite code is the first field', (await page.locator('form input').first().getAttribute('id')) === 'reg-invite_code')

      // 2. A good name without an invite code is not looked up.
      await username.fill('new_friend')
      await page.waitForTimeout(900)
      check(row, 'asks for the invite code first', (await status.innerText()).trim() === t('auth.usernameNeedsInvite'))
      check(row, 'no lookup without an invite code', calls.length === 0, `${calls.length} calls`)

      // 3. Available.
      await page.locator('#reg-invite_code').fill(INVITE)
      await page.locator('#reg-display_name').fill(lang === 'zh' ? '\u5c0f\u660e' : 'Ming')
      await page.locator('#reg-username-status[data-tone="ok"]').waitFor({ timeout: 5000 })
      check(row, 'available text', (await status.innerText()).trim() === t('auth.usernameAvailable'))
      check(row, 'lookup carried name + invite', calls.length === 1 && calls[0].username === 'new_friend' && calls[0].invite_code === INVITE, JSON.stringify(calls))
      check(row, 'field not marked invalid', (await username.getAttribute('aria-invalid')) === null)
      await shot('available')

      // 4. Taken, in a different letter case from the stored name.
      await username.fill('Horizon')
      await page.locator('#reg-username-status[data-tone="bad"]').waitFor({ timeout: 5000 })
      check(row, 'taken text', (await status.innerText()).trim() === t('errors.USERNAME_TAKEN'))
      check(row, 'field marked invalid', (await username.getAttribute('aria-invalid')) === 'true')
      await shot('taken')

      // 5. Not allowed: said at once, and never sent to the server.
      const before = calls.length
      await username.fill(ZH_NAME)
      check(row, 'invalid said at once', (await status.innerText()).trim() === t('errors.USERNAME_INVALID_CHARS') && (await tone()) === 'bad')
      await page.waitForTimeout(900)
      check(row, 'invalid name is not looked up', calls.length === before, `${calls.length - before} extra calls`)
      await shot('invalid')
      await username.fill('ab')
      check(row, 'too short', (await status.innerText()).trim() === t('errors.USERNAME_TOO_SHORT', limits))
      await username.fill('a'.repeat(USERNAME_MAX + 1))
      check(row, 'too long', (await status.innerText()).trim() === t('errors.USERNAME_TOO_LONG', limits))
      await username.fill('two words')
      check(row, 'space refused', (await status.innerText()).trim() === t('errors.USERNAME_INVALID_CHARS'))

      const box = await layout(page)
      check(row, 'no horizontal overflow', box.overflow <= 0, `${box.overflow}px`)
      check(row, 'hints not clipped', box.clipped.length === 0, box.clipped.join(','))

      // 6. Switching language re-renders every line without a reload.
      await username.fill(ZH_NAME)
      const loadsBefore = loads
      await page.locator('.lang-switch-btn').click()
      await page.locator(`[role="menuitemradio"]`).nth(other === 'zh' ? 0 : 1).click()
      await page.waitForFunction((want) => document.getElementById('reg-username-status')?.innerText.trim() === want,
        translate(other, 'errors.USERNAME_INVALID_CHARS'), { timeout: 5000 }).catch(() => {})
      check(row, 'verdict follows the language', (await status.innerText()).trim() === translate(other, 'errors.USERNAME_INVALID_CHARS'))
      check(row, 'rule follows the language', (await page.locator('#reg-username-rule').innerText()) === translate(other, 'auth.usernameRule', limits))
      check(row, 'no reload on language switch', loads === loadsBefore && (await username.inputValue()) === ZH_NAME)
      await page.locator('.lang-switch-btn').click()
      await page.locator(`[role="menuitemradio"]`).nth(lang === 'zh' ? 0 : 1).click()

      // 7. A wrong invite code: the name is not judged either way.
      await username.fill('new_friend')
      await page.locator('#reg-invite_code').fill('WRONG')
      await page.waitForFunction((want) => document.getElementById('reg-username-status')?.innerText.trim() === want,
        t('auth.usernameNeedsValidInvite'), { timeout: 5000 }).catch(() => {})
      check(row, 'wrong invite code says so', (await status.innerText()).trim() === t('auth.usernameNeedsValidInvite'))

      // 8. Submit: the client stops a bad name; the server's TAKEN is translated.
      await page.locator('#reg-invite_code').fill(INVITE)
      await page.locator('#reg-password').fill('Str0ngPassword')
      await page.locator('#reg-confirm').fill('Str0ngPassword')
      await username.fill('ab')
      await page.locator('form button[type="submit"]').click()
      check(row, 'submit blocked for a bad name', (await page.locator('[role="alert"]').innerText()).trim() === t('errors.USERNAME_TOO_SHORT', limits))
      await username.fill('Horizon')
      await page.locator('#reg-agree').check()
      await page.locator('form button[type="submit"]').click()
      await page.waitForFunction((want) => document.querySelector('[role="alert"]')?.innerText.trim() === want,
        t('errors.USERNAME_TAKEN'), { timeout: 5000 }).catch(() => {})
      check(row, 'server TAKEN is translated', (await page.locator('[role="alert"]').innerText()).trim() === t('errors.USERNAME_TAKEN'))
      check(row, 'still on /register', new URL(page.url()).pathname === '/register')

      check(row, 'no page errors', errors.pageerrors.length === 0, errors.pageerrors[0])
      check(row, 'no console errors', errors.consoleErrors.length === 0, errors.consoleErrors[0])
      rows.push({ case: row.case, checks: row.checks, result: row.fail.length ? 'FAIL' : 'PASS', detail: row.fail.join('; ') })
      report.push({ ...row, overflow: box.overflow, lookups: calls.length })
      await context.close()
    }
  }

  // ── Admin → Create user: the same rule, and the refusal shows INSIDE the modal.
  for (const width of [390, 1440]) {
    for (const lang of ['en', 'zh']) {
      const t = (key, params) => translate(lang, key, params)
      const row = { case: `admin ${width} ${lang}`, checks: 0, fail: [] }
      const context = await browser.newContext({ viewport: VIEWPORTS[width], deviceScaleFactor: 2 })
      await mockApi(context)
      const posts = []
      await context.route('**/api/auth/register', (route) => {
        posts.push(route.request().postDataJSON())
        return json({ ok: false, code: 'USERNAME_TAKEN', error: 'Username already exists' }, 409)(route)
      })
      const page = await context.newPage()
      await quietInit(page, lang)
      const errors = collectErrors(page)
      await page.goto(`${server.base}/admin`, { waitUntil: 'networkidle' })
      await page.locator('[data-bs-target="#createModal"]').first().click()
      const modal = page.locator('#createModal')
      await modal.locator('input[type="text"]').first().waitFor({ state: 'visible', timeout: 5000 })
      const name = modal.locator('input[type="text"]').first()
      const alert = modal.locator('[data-create-error]')
      const shot = (state) => page.screenshot({ path: path.join(SHOTS, `admin-create-${width}-${lang}-${state}.png`) })

      check(row, 'rule shown in the modal', (await modal.locator('#create-username-hint').innerText()) === t('admin.create.usernameHint', limits))
      await name.fill(ZH_NAME)
      await modal.locator('input[type="password"]').fill('Str0ngPassword')
      await modal.locator('input[type="text"]').nth(1).fill('\u5c0f\u660e')
      await modal.locator('button[type="submit"]').click()
      check(row, 'bad name refused inside the modal', (await alert.innerText()).trim() === t('errors.USERNAME_INVALID_CHARS'))
      check(row, 'bad name never sent', posts.length === 0)
      check(row, 'field marked invalid', (await name.getAttribute('aria-invalid')) === 'true')
      const seen = await alert.evaluate((el) => {
        const r = el.getBoundingClientRect()
        const top = document.elementFromPoint(r.left + r.width / 2, r.top + r.height / 2)
        return el.contains(top) && r.top >= 0 && r.bottom <= window.innerHeight
      })
      check(row, 'the message is on screen, not behind the modal', seen)
      await shot('invalid')

      await name.fill('Horizon')
      check(row, 'typing clears the message', (await alert.count()) === 0)
      await modal.locator('button[type="submit"]').click()
      await alert.waitFor({ timeout: 5000 }).catch(() => {})
      check(row, 'server TAKEN is translated inside the modal', (await alert.innerText()).trim() === t('errors.USERNAME_TAKEN'))
      check(row, 'trimmed name was sent', posts.length === 1 && posts[0].username === 'Horizon', JSON.stringify(posts))
      await shot('taken')
      const overflow = await page.evaluate(() => {
        const m = document.querySelector('#createModal .modal-content')
        return Math.max(0, Math.ceil(m.getBoundingClientRect().right - window.innerWidth), m.scrollWidth - m.clientWidth)
      })
      check(row, 'no horizontal overflow', overflow <= 0, `${overflow}px`)
      check(row, 'no page errors', errors.pageerrors.length === 0, errors.pageerrors[0])
      check(row, 'no console errors', errors.consoleErrors.length === 0, errors.consoleErrors[0])
      rows.push({ case: row.case, checks: row.checks, result: row.fail.length ? 'FAIL' : 'PASS', detail: row.fail.join('; ') })
      report.push({ ...row, overflow })
      await context.close()
    }
  }
} finally {
  await browser.close()
  await server.stop()
}

printTable(rows, ['case', 'checks', 'result', 'detail'])
writeFileSync(path.join(SHOTS, 'report.json'), JSON.stringify(report, null, 2) + '\n')
process.exit(failed ? 1 : 0)
