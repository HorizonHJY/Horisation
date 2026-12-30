// Delete my account, end to end, with three real browser sessions.
//
// Nothing is mocked: it needs a running LOCAL instance with a fresh database
// (the default accounts `horizon` and `fanfan0315` exist; the check registers
// a third one and posts as it).
//
//   TEST_URL    the instance, e.g. http://127.0.0.1:5000
//   DEL_WIDTH, DEL_LANG, DEL_THEME   390 | 1440, zh | en, light | dark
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
const width = Number(process.env.DEL_WIDTH || 390), phone = width < 768
const lang = process.env.DEL_LANG === 'en' ? 'en' : 'zh', theme = process.env.DEL_THEME === 'dark' ? 'dark' : 'light'
const out = process.env.SHOT_DIR || path.join(os.tmpdir(), 'delete-account-shots')
await fs.mkdir(out, { recursive: true })
const tag = `${width}-${lang}-${theme}`
const stamp = Date.now().toString(36)
const AUTHOR = { username: 'del_' + stamp, password: 'Check-' + stamp + '-9x', name: 'Casey Lin' }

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
  // ── seed: an account with a board message, a wanted post and a chat ──
  const admin = await open('horizon', 'horizon')
  const made = await admin.json('post', '/api/auth/register', { username: AUTHOR.username, password: AUTHOR.password, role: 'user', display_name: AUTHOR.name })
  assert.ok(made.ok, 'register: ' + JSON.stringify(made))
  const leaver = await open(AUTHOR.username, AUTHOR.password)
  const line = `Moving out sale ${stamp}`
  const posted = await leaver.json('post', '/api/feedback/messages', { content: line })
  assert.ok(posted.ok, 'board post: ' + JSON.stringify(posted))
  const wanted = await leaver.json('post', '/api/market/wanted', { title: `Bike ${stamp}`, description: 'Any', category: 'other', condition: 'any' })
  assert.ok(wanted.ok, 'wanted post: ' + JSON.stringify(wanted))
  const reader = await open('fanfan0315', 'yyf')

  // ── Settings → Account: the dialog ──────────────────────────────────
  await leaver.page.goto(`${base}/profile`)
  const openBtn = leaver.page.locator('[data-delete-account]')
  await openBtn.scrollIntoViewIfNeeded()
  await shot(leaver, 'settings-card')
  await openBtn.click()
  const dialog = leaver.page.locator('.delete-account__dialog')
  await dialog.waitFor()
  const confirm = dialog.locator('.btn-danger')
  assert.ok(await confirm.isDisabled(), 'confirm waits for password and word')
  assert.equal(await dialog.locator('.delete-account__list li').count(), 5)
  const word = lang === 'zh' ? '\u6ce8\u9500' : 'DELETE'
  await dialog.locator('#delete-account-password').fill('not-my-password')
  await dialog.locator('#delete-account-word').fill(word.slice(0, -1))
  assert.ok(await confirm.isDisabled(), 'a partly typed word is not enough')
  await dialog.locator('#delete-account-word').fill(word)
  await noMissingKeys(leaver, 'delete dialog')
  await shot(leaver, 'dialog')
  ok('the dialog asks for the password and the word')

  // ── a wrong password changes nothing ────────────────────────────────
  await confirm.click()
  await dialog.locator('[role="alert"]').waitFor()
  await shot(leaver, 'wrong-password')
  const still = await leaver.json('get', '/api/auth/profile')
  assert.ok(still.ok, 'still signed in after a wrong password')
  ok('wrong password is refused')

  // ── the real thing (after the 10 s pause between attempts) ──────────
  await sleep(10_500)
  await dialog.locator('#delete-account-password').fill(AUTHOR.password)
  await confirm.click()
  await leaver.page.waitForURL(/\/login/)
  await leaver.page.locator('[data-account-deleted]').waitFor()
  await noMissingKeys(leaver, 'login notice')
  await shot(leaver, 'login-notice')
  const after = await leaver.context.request.get(`${base}/api/auth/profile`)
  assert.equal(after.status(), 401)
  const relogin = await leaver.context.request.post(`${base}/api/auth/login`, { data: { username: AUTHOR.username, password: AUTHOR.password } })
  assert.equal(relogin.status(), 401)
  ok('deleted, signed out, cannot sign in again')

  // ── what other people see ───────────────────────────────────────────
  const board = await reader.json('get', '/api/feedback/messages')
  const kept = board.messages.find(m => m.id === posted.message.id)
  assert.ok(kept, 'the board message stays')
  assert.notEqual(kept.display_name, AUTHOR.name)
  const open2 = await reader.json('get', '/api/market/wanted')
  assert.ok(!(open2.items || []).some(w => w.id === wanted.item?.id || w.title === `Bike ${stamp}`), 'the wanted post is gone')
  const profile = await reader.context.request.get(`${base}/api/auth/users/${AUTHOR.username}/public`)
  assert.equal(profile.status(), 404)
  await reader.page.goto(`${base}/feedback`)
  await reader.page.locator('.fb-card', { hasText: line }).waitFor()
  await shot(reader, 'board-after')
  ok('messages stay under the deleted-account name; posts and profile are gone')

  // ── the admin list counts it, and shows no row to edit ──────────────
  await admin.page.goto(`${base}/admin`)
  await admin.page.locator('[data-deleted-accounts]').waitFor()
  assert.equal(await admin.page.getByText(AUTHOR.username, { exact: true }).count(), 0)
  ok('the admin list has no row for it')
} catch (e) {
  problems.push(e.stack || String(e))
} finally {
  await browser.close()
}
console.log(`\n${passed.length} passed, ${problems.length} problems (${tag}) → ${out}`)
for (const p of problems) console.error('  ✗ ' + p)
process.exit(problems.length ? 1 : 0)
