// Report and block, end to end, with three real browser sessions.
//
// Nothing is mocked: it needs a running LOCAL instance with a fresh database
// (the default accounts `horizon` and `fanfan0315` exist; the check registers
// a third one and posts as it).
//
//   TEST_URL    the instance, e.g. http://127.0.0.1:5000
//   MOD_WIDTH, MOD_LANG, MOD_THEME   390 | 1440, zh | en, light | dark
//   BOOTSTRAP_CSS, FONT_AWESOME_DIR   local copies served in place of the CDN
//               when the machine is offline: bootstrap.min.css, and the
//               @fortawesome/fontawesome-free package folder (css/, webfonts/)
//   SHOT_DIR    where images go (default: the OS temp directory; screenshots
//               are not kept in the repo)
//   PLAYWRIGHT_MODULE, CHROME_PATH   as in tests/README.md
import assert from 'node:assert/strict'
import fs from 'node:fs/promises'
import os from 'node:os'
import path from 'node:path'
import { launchBrowser, loadPlaywright, sleep } from './smoke-lib.mjs'

const base = (process.env.TEST_URL || '').replace(/\/$/, '')
if (!/^https?:\/\/(localhost|127\.0\.0\.1|\[::1\])(:\d+)?$/.test(base)) throw new Error('TEST_URL must be a local instance')
const width = Number(process.env.MOD_WIDTH || 390), phone = width < 768
const lang = process.env.MOD_LANG === 'en' ? 'en' : 'zh', theme = process.env.MOD_THEME === 'dark' ? 'dark' : 'light'
const out = process.env.SHOT_DIR || path.join(os.tmpdir(), 'moderation-shots')
await fs.mkdir(out, { recursive: true })
const tag = `${width}-${lang}-${theme}`
const stamp = Date.now().toString(36)
const AUTHOR = { username: 'mod_' + stamp, password: 'Check-' + stamp + '-9x', name: 'Casey Lin' }

const { chromium } = await loadPlaywright()
const browser = await launchBrowser(chromium)
const problems = [], passed = []
const ok = (label) => { passed.push(label); console.log('  ok', label) }

async function open(username, password) {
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
  const login = await context.request.post(`${base}/api/auth/login`, { data: { username, password } })
  assert.equal(login.status(), 200, `login ${username}`)
  await context.request.put(`${base}/api/auth/accept-terms`)   // the consent gate
  await context.request.patch(`${base}/api/auth/me/settings`, { data: { lang } })
  const page = await context.newPage()
  page.on('pageerror', e => problems.push(`${username}: ${e.message}`))
  page.on('console', m => { if (m.type() === 'error' && !/Failed to load resource|WebSocket/.test(m.text())) problems.push(`${username}: ${m.text().slice(0, 200)}`) })
  const json = async (method, url, data) => (await context.request[method](base + url, data ? { data } : undefined)).json()
  return { username, context, page, json }
}
const shot = (p, name) => p.page.screenshot({ path: path.join(out, `${tag}-${name}.png`) })
const menuIn = (scope) => scope.locator('.report-menu')
const sheet = (p) => p.page.locator('.report-sheet .fr-menu__item')
const noMissingKeys = async (p, where) => {
  const text = await p.page.locator('body').innerText()
  assert.ok(!text.includes('⟦'), `missing dictionary key on ${where}`)
}

try {
  // ── seed ────────────────────────────────────────────────────────────
  const admin = await open('horizon', 'horizon')
  const made = await admin.json('post', '/api/auth/register', { username: AUTHOR.username, password: AUTHOR.password, role: 'user', display_name: AUTHOR.name })
  assert.ok(made.ok, 'register author: ' + JSON.stringify(made))
  const author = await open(AUTHOR.username, AUTHOR.password)
  const line = `Selling followers, DM me ${stamp}`
  const posted = await author.json('post', '/api/feedback/messages', { content: line })
  assert.ok(posted.ok, 'board post: ' + JSON.stringify(posted))
  const wanted = await author.json('post', '/api/market/wanted', { title: `Desk lamp ${stamp}`, description: 'Any colour', category: 'other', condition: 'any' })
  assert.ok(wanted.ok, 'wanted post: ' + JSON.stringify(wanted))
  const task = await author.json('post', '/api/market/tasks/', { title: `Airport ride ${stamp}`, description: 'Friday morning', category: 'other', bounty: 20 })
  assert.ok(task.ok, 'task post: ' + JSON.stringify(task))
  const me = await open('fanfan0315', 'yyf')

  // ── the author sees no menu on their own message ────────────────────
  await author.page.goto(`${base}/feedback`)
  const own = author.page.locator('.fb-card', { hasText: line })
  await own.waitFor()
  assert.equal(await menuIn(own).count(), 0)
  ok('no report menu on my own message')

  // ── report a board message ──────────────────────────────────────────
  await me.page.goto(`${base}/feedback`)
  const card = me.page.locator('.fb-card', { hasText: line })
  await card.waitFor()
  await menuIn(card).click()
  await sheet(me).first().waitFor()
  await shot(me, 'board-menu')
  await sheet(me).first().click()
  const dialog = me.page.locator('.report-dialog')
  await dialog.waitFor()
  assert.ok(await dialog.locator('.btn-danger').isDisabled(), 'submit waits for a reason')
  await dialog.locator('.report-reason').nth(1).click({ timeout: 4000 })
  await dialog.locator('textarea').fill('Third time this week')
  await noMissingKeys(me, 'report dialog')
  await shot(me, 'report-dialog')
  await dialog.locator('.btn-danger').click()
  await me.page.locator('.app-toast').waitFor()
  await dialog.waitFor({ state: 'detached' })
  ok('report sent from the board')
  const again = await me.context.request.post(`${base}/api/moderation/reports`, { data: { target_type: 'message', target_id: posted.message.id, reason: 'scam' } })
  assert.equal(again.status(), 409)

  // ── the menu is on wanted posts and tasks ───────────────────────────
  await me.page.goto(`${base}/market?tab=wanted`)
  await me.page.getByText(`Desk lamp ${stamp}`).first().waitFor()
  assert.ok(await menuIn(me.page.locator('body')).count() >= 1, 'menu on a wanted card')
  await me.page.goto(`${base}/tasks`)
  const taskCard = me.page.locator('.market-card', { hasText: `Airport ride ${stamp}` })
  await taskCard.waitFor()
  await menuIn(taskCard).click()
  await sheet(me).first().waitFor()
  assert.equal(await sheet(me).count(), 2)
  await shot(me, 'task-menu')
  await me.page.keyboard.press('Escape')
  ok('menu on wanted and task cards')

  // ── block from the profile ──────────────────────────────────────────
  await me.page.goto(`${base}/u/${AUTHOR.username}`)
  const head = me.page.locator('.report-menu').first()
  await head.click()
  await sheet(me).filter({ has: me.page.locator('.fa-ban') }).click()
  await me.page.locator('.modal-footer .btn-danger').waitFor()
  await noMissingKeys(me, 'block dialog')
  await shot(me, 'block-confirm')
  await me.page.locator('.modal-footer .btn-danger').click()
  await me.page.locator('.app-toast').waitFor()
  await head.click()
  await sheet(me).first().waitFor()
  assert.equal(await me.page.locator('.report-sheet .fr-menu__item.is-danger').count(), 0, 'block row became unblock')
  await me.page.keyboard.press('Escape')
  ok('blocked from the profile')

  // The blocked person's board message is gone for me.
  await me.page.goto(`${base}/feedback`)
  await me.page.locator('.fb-compose, textarea').first().waitFor()
  await sleep(600)
  assert.equal(await me.page.locator('.fb-card', { hasText: line }).count(), 0)
  ok('their message is hidden after the block')

  // ── the chat says so and hides the composer ─────────────────────────
  await me.page.goto(`${base}/friends?with=${AUTHOR.username}`)
  await me.page.locator('.fr-blocked').waitFor()
  assert.ok(!(await me.page.locator('.fr-compose').isVisible()), 'composer hidden while blocked')
  await noMissingKeys(me, 'blocked chat')
  await sleep(700)      // the dock slides away
  await shot(me, 'chat-blocked')
  ok('blocked chat shows the notice')

  // ── Settings lists the block; unblock there ─────────────────────────
  await me.page.goto(`${base}/profile#contact`)
  const blocked = me.page.locator('[data-blocked-people]')
  await blocked.waitFor()
  await blocked.scrollIntoViewIfNeeded()
  await shot(me, 'settings-blocked')
  await blocked.locator('button').click()
  await blocked.waitFor({ state: 'detached' })
  const left = await me.json('get', '/api/moderation/blocks')
  assert.equal(left.blocks.length, 0)
  ok('unblocked from Settings')

  // ── the admin answers the report ────────────────────────────────────
  await admin.page.goto(`${base}/profile#admin`)
  await admin.page.locator('[data-open-reports]').waitFor()
  await shot(admin, 'admin-badge')
  await admin.page.goto(`${base}/admin`)
  const reports = admin.page.locator('[data-admin-reports]')
  const row = reports.locator('.report-row', { hasText: line })
  await row.waitFor()
  await row.scrollIntoViewIfNeeded()
  assert.equal(await row.locator('.report-row__actions button').count(), 4)
  await noMissingKeys(admin, 'admin reports')
  await shot(admin, 'admin-reports')
  await row.locator('.report-row__actions button').nth(1).click()      // Hide
  await admin.page.locator('.modal-footer .btn-danger').click()
  await row.waitFor({ state: 'detached' })
  const count = await admin.json('get', '/api/moderation/admin/reports/count')
  assert.equal(count.open, 0)
  await reports.locator('.form-check-input').check()
  await reports.locator('.report-row', { hasText: line }).waitFor()
  await shot(admin, 'admin-reports-handled')
  ok('admin hid the reported message')

  const board = await me.json('get', '/api/feedback/messages')
  assert.ok(!board.messages.some(m => m.id === posted.message.id), 'hidden message left the board')
  ok('hidden content is gone for readers')
} catch (e) {
  problems.push(e.stack || String(e))
} finally {
  await browser.close()
}
console.log(`\n${passed.length} passed, ${problems.length} problems (${tag}) → ${out}`)
for (const p of problems) console.error('  ✗ ' + p)
process.exit(problems.length ? 1 : 0)
