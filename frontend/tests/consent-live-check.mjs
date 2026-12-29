// Terms, Privacy Policy, the sign-up box, the consent gate and the AI
// question, in a real browser against a real LOCAL instance (fresh database:
// the default account `horizon` exists). Nothing is mocked.
//
//   TEST_URL    the instance, e.g. http://127.0.0.1:5000
//   CONSENT_WIDTH, CONSENT_LANG, CONSENT_THEME   390 | 1440, zh | en, light | dark
//   BOOTSTRAP_CSS, FONT_AWESOME_DIR, SHOT_DIR, PLAYWRIGHT_MODULE, CHROME_PATH
//               as in tests/delete-account-live-check.mjs
import assert from 'node:assert/strict'
import fs from 'node:fs/promises'
import os from 'node:os'
import path from 'node:path'
import { launchBrowser, loadPlaywright } from './smoke-lib.mjs'

const base = (process.env.TEST_URL || '').replace(/\/$/, '')
if (!/^https?:\/\/(localhost|127\.0\.0\.1|\[::1\])(:\d+)?$/.test(base)) throw new Error('TEST_URL must be a local instance')
const width = Number(process.env.CONSENT_WIDTH || 390), phone = width < 768
const lang = process.env.CONSENT_LANG === 'en' ? 'en' : 'zh', theme = process.env.CONSENT_THEME === 'dark' ? 'dark' : 'light'
const out = process.env.SHOT_DIR || path.join(os.tmpdir(), 'consent-shots')
await fs.mkdir(out, { recursive: true })
const tag = `${width}-${lang}-${theme}`
const stamp = Date.now().toString(36)
const PASSWORD = 'Check-' + stamp + '-9x'
const NEWCOMER = 'new_' + stamp, OLDER = 'old_' + stamp, INVITE = 'INV' + stamp.toUpperCase()
const TITLE = { terms: lang === 'zh' ? '\u4f7f\u7528\u6761\u6b3e' : 'Terms of Use', privacy: lang === 'zh' ? '\u9690\u79c1\u653f\u7b56' : 'Privacy Policy' }

const { chromium } = await loadPlaywright()
const browser = await launchBrowser(chromium)
const problems = [], passed = []
const ok = (label) => { passed.push(label); console.log('  ok', label) }

async function open(account) {
  const context = await browser.newContext({ viewport: { width, height: phone ? 844 : 900 }, deviceScaleFactor: 2, isMobile: phone, hasTouch: phone })
  await context.addInitScript(([l, th]) => {
    if (!location.href.startsWith('http')) return
    localStorage.setItem('archbay.lang', l); localStorage.setItem('theme', th)
    localStorage.setItem('archbay.push_prompt.snoozed_until', String(Date.now() + 864e5))
  }, [lang, theme])
  if (process.env.BOOTSTRAP_CSS) {
    const css = await fs.readFile(process.env.BOOTSTRAP_CSS, 'utf8')
    await context.route(/^https:\/\/(cdn\.jsdelivr\.net|cdnjs\.cloudflare\.com)\//, r => r.fulfill({ status: 200, body: '' }))
    await context.route('https://cdn.jsdelivr.net/npm/bootstrap@*/dist/css/bootstrap.min.css', r => r.fulfill({ status: 200, contentType: 'text/css', body: css }))
  }
  if (process.env.FONT_AWESOME_DIR) {
    await context.route(/^https:\/\/cdnjs\.cloudflare\.com\/ajax\/libs\/font-awesome\/[^/]+\/(css|webfonts)\/([\w.-]+)$/, (r) => {
      const [, dir, file] = r.request().url().match(/\/(css|webfonts)\/([\w.-]+)$/)
      return r.fulfill({ path: path.join(process.env.FONT_AWESOME_DIR, dir, file) })
    })
  }
  if (account) {
    const login = await context.request.post(`${base}/api/auth/login`, { data: account })
    assert.equal(login.status(), 200, `login ${account.username}`)
    await context.request.patch(`${base}/api/auth/me/settings`, { data: { lang } })
  }
  const page = await context.newPage()
  const who = account?.username || 'visitor'
  page.on('pageerror', e => problems.push(`${who}: ${e.message}`))
  page.on('console', m => { if (m.type() === 'error' && !/Failed to load resource|WebSocket/.test(m.text())) problems.push(`${who}: ${m.text().slice(0, 200)}`) })
  const json = async (method, url, data) => (await context.request[method](base + url, data ? { data } : undefined)).json()
  return { context, page, json }
}
const shot = (p, name) => p.page.screenshot({ path: path.join(out, `${tag}-${name}.png`) })
const noMissingKeys = async (p, where) => {
  assert.ok(!(await p.page.locator('body').innerText()).includes('\u27e6'), `missing dictionary key on ${where}`)
}
const fitsWidth = async (p, where) => {
  const over = await p.page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth)
  assert.ok(over <= 1, `${where} scrolls sideways by ${over}px`)
}

try {
  const admin = await open({ username: 'horizon', password: 'horizon' })
  const day = offset => new Date(Date.now() + offset * 864e5).toISOString().slice(0, 10)
  const code = await admin.json('post', '/api/auth/invite-codes', { code: INVITE, valid_from: day(-1), valid_to: day(2) })
  assert.ok(code.ok, 'invite code: ' + JSON.stringify(code))
  const made = await admin.json('post', '/api/auth/register', { username: OLDER, password: PASSWORD, role: 'user', display_name: 'Morgan Wu' })
  assert.ok(made.ok, 'register: ' + JSON.stringify(made))

  // ── a visitor reads both documents from the sign-in page ────────────
  const visitor = await open(null)
  await visitor.page.goto(`${base}/login`)
  const links = visitor.page.locator('.legal-links a')
  await links.first().waitFor()
  assert.equal(await links.count(), 2)
  for (const doc of ['terms', 'privacy']) {
    await visitor.page.goto(`${base}/${doc}`)
    const text = visitor.page.locator(`.legal-text[data-legal="${doc}"]`)
    await text.waitFor()
    assert.equal((await visitor.page.locator('h1.page-title').innerText()).trim(), TITLE[doc])
    assert.ok(await visitor.page.locator('h1.page-title svg').count(), `${doc} title has its icon`)
    assert.ok(await text.locator('section').count() >= 9, `${doc} has its sections`)
    assert.ok((await text.innerText()).includes('support@horizonyhj.com'))
    await noMissingKeys(visitor, doc)
    await fitsWidth(visitor, doc)
    await shot(visitor, `${doc}-page`)
  }
  ok('both documents open without signing in')

  // ── signing up: the box is required, the documents open over the form ──
  await visitor.page.goto(`${base}/register`)
  await visitor.page.locator('#reg-invite_code').fill(INVITE)
  await visitor.page.locator('#reg-username').fill(NEWCOMER)
  await visitor.page.locator('#reg-password').fill(PASSWORD)
  await visitor.page.locator('#reg-confirm').fill(PASSWORD)
  const box = visitor.page.locator('#reg-agree')
  assert.equal(await box.isChecked(), false, 'the box starts empty')
  let signups = 0
  visitor.page.on('request', r => { if (r.url().endsWith('/api/auth/signup')) signups++ })
  await visitor.page.locator('form button[type="submit"]').click()
  await visitor.page.locator('#reg-error').waitFor()
  assert.equal(signups, 0, 'nothing is sent without the box')
  await visitor.page.locator('#reg-error').scrollIntoViewIfNeeded()
  await shot(visitor, 'register-unticked')
  await visitor.page.locator('.legal-agree [data-legal-open="terms"]').click()
  const dialog = visitor.page.locator('.legal-dialog')
  await dialog.locator('.legal-text[data-legal="terms"] section').first().waitFor()
  await shot(visitor, 'register-terms-dialog')
  await visitor.page.keyboard.press('Escape')
  await dialog.waitFor({ state: 'detached' })
  assert.equal(await visitor.page.locator('#reg-username').inputValue(), NEWCOMER, 'the form keeps what was typed')
  await box.check()
  await noMissingKeys(visitor, 'register')
  await fitsWidth(visitor, 'register')
  await visitor.page.locator('form button[type="submit"]').click()
  await visitor.page.waitForURL(/\/home/)
  await visitor.page.waitForTimeout(600)
  assert.equal(await visitor.page.locator('.consent-gate').count(), 0, 'a new account is not asked again')
  const session = await visitor.json('get', '/api/auth/check-session')
  assert.equal(session.user.needs_terms, false)
  ok('sign-up needs the box and records the agreement')

  // ── an older account meets the gate ─────────────────────────────────
  const older = await open({ username: OLDER, password: PASSWORD })
  await older.page.goto(`${base}/home`)
  const gate = older.page.locator('.consent-gate')
  await gate.waitFor()
  await older.page.keyboard.press('Escape')
  await older.page.mouse.click(4, 4)
  assert.ok(await gate.isVisible(), 'Escape and the backdrop do not close the gate')
  await noMissingKeys(older, 'gate')
  await shot(older, 'gate')
  await gate.locator('[data-legal-open="privacy"]').click()
  const over = older.page.locator('.legal-dialog')
  await over.locator('.legal-text[data-legal="privacy"] section').first().waitFor()
  const stack = await older.page.evaluate(() => {
    const z = sel => Number(getComputedStyle(document.querySelector(sel).closest('.modal')).zIndex)
    return [z('.consent-gate'), z('.legal-dialog')]
  })
  assert.ok(stack[1] > stack[0], `the document sits above the gate (${stack})`)
  await over.locator('.modal-footer .btn-primary').click()
  await over.waitFor({ state: 'detached' })
  await older.page.goto(`${base}/terms`)
  await older.page.locator('.legal-text').waitFor()
  assert.equal(await gate.count(), 0, 'the document page is readable before agreeing')
  await older.page.locator('[data-legal-continue]').click()
  await gate.waitFor()
  await gate.locator('[data-consent-agree]').click()
  await gate.waitFor({ state: 'detached' })
  await older.page.reload()
  await older.page.waitForTimeout(800)
  assert.equal(await gate.count(), 0, 'agreed once, not asked again')
  ok('an older account agrees once, and can read both documents first')

  // ── the AI question, asked by the first reading ─────────────────────
  const chart = await older.json('post', '/api/bazi/chart', { date: '1996-03-14', time: '08:30', place: '\u5317\u4eac', gender: 'female' })
  assert.ok(chart.ok, 'chart: ' + JSON.stringify(chart).slice(0, 200))
  const answers = []
  older.page.on('response', r => { if (r.url().endsWith('/api/bazi/reading') && r.request().method() === 'POST') answers.push(r.status()) })
  await older.page.goto(`${base}/bazi`)
  const read = older.page.locator('.bz-btn', { hasText: lang === 'zh' ? /\u89e3\u8bfb/ : /read/i }).first()
  await read.waitFor()
  await read.click()
  const ask = older.page.locator('.ai-consent')
  await ask.waitFor()
  assert.deepEqual(answers, [428])
  await noMissingKeys(older, 'AI question')
  await shot(older, 'ai-question')
  await ask.locator('.modal-footer .btn-secondary').click()
  await ask.waitFor({ state: 'detached' })
  assert.deepEqual(answers, [428], 'declined: nothing is sent again')
  await read.click()
  await ask.waitFor()
  await ask.locator('[data-ai-consent-agree]').click()
  await ask.waitFor({ state: 'detached' })
  await older.page.waitForTimeout(800)
  assert.equal(answers.length, 3, `the request goes out again after a yes (${answers})`)
  assert.notEqual(answers[2], 428)
  const me = await older.json('get', '/api/auth/check-session')
  assert.equal(me.user.ai_consent, true)
  ok('the first reading asks once, and goes on after a yes')
} catch (e) {
  problems.push(e.stack || String(e))
} finally {
  await browser.close()
}
console.log(`\n${passed.length} passed, ${problems.length} problems (${tag}) → ${out}`)
for (const p of problems) console.error('  ✗ ' + p)
process.exit(problems.length ? 1 : 0)
