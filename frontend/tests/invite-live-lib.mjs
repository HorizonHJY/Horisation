// The real app, several signed-in people at once: what the *-live checks of
// chat invites share. Nothing is mocked.
//
//   TEST_URL            a running LOCAL instance, e.g. http://127.0.0.1:5411
//   RI_ACCOUNTS         JSON file {"username": "password", ...}
//   RI_WIDTH, RI_LANG, RI_THEME   390 | 1440, zh | en, light | dark
//   SHOT_DIR            where images go (default: the OS temp directory)
//   BROWSER             chromium (default) | webkit, the engine the iOS app uses
//   PLAYWRIGHT_MODULE, CHROME_PATH   as in tests/README.md
import assert from 'node:assert/strict'
import fs from 'node:fs/promises'
import os from 'node:os'
import path from 'node:path'
import { launchBrowser, loadPlaywright, sleep } from './smoke-lib.mjs'

export const base = (process.env.TEST_URL || '').replace(/\/$/, '')
if (!/^https?:\/\/(localhost|127\.0\.0\.1|\[::1\])(:\d+)?$/.test(base)) throw new Error('TEST_URL must be a local instance')
export const accounts = Object.entries(JSON.parse(await fs.readFile(process.env.RI_ACCOUNTS, 'utf8')))
export const width = Number(process.env.RI_WIDTH || 390), phone = width < 768
export const lang = process.env.RI_LANG === 'en' ? 'en' : 'zh', theme = process.env.RI_THEME === 'dark' ? 'dark' : 'light'
const out = process.env.SHOT_DIR || path.join(os.tmpdir(), 'invite-shots')
await fs.mkdir(out, { recursive: true })
const pw = await loadPlaywright()
export const browser = await launchBrowser((pw.default || pw)[process.env.BROWSER || 'chromium'])
export const problems = []
export const ok = label => console.log('  ok', label)

export async function open([username, password]) {
  const context = await browser.newContext({ viewport: { width, height: phone ? 844 : 900 }, deviceScaleFactor: 2, isMobile: phone, hasTouch: phone, serviceWorkers: 'block' })
  await context.addInitScript(([l, th]) => {
    if (!location.href.startsWith('http')) return
    localStorage.setItem('archbay.lang', l); localStorage.setItem('archbay.theme', th)
    localStorage.setItem('archbay.push_prompt.snoozed_until', String(Date.now() + 864e5))
  }, [lang, theme])
  const login = await context.request.post(`${base}/api/auth/login`, { data: { username, password } })
  assert.equal(login.status(), 200, `login ${username}`)
  await context.request.put(`${base}/api/auth/accept-terms`)
  await context.request.patch(`${base}/api/auth/me/settings`, { data: { lang, theme } })
  const page = await context.newPage()
  context.on('weberror', e => problems.push(`${username}: ${e.error().message}`))
  // WebKit names the viewport key it does not know; index.html sets it on purpose.
  context.on('console', m => { if (m.type() === 'error' && !/Failed to load resource|WebSocket|interactive-widget/.test(m.text())) problems.push(`${username}: ${m.text().slice(0, 200)}`) })
  const call = async (method, url, data) => {
    const r = await context.request.fetch(base + url, { method, data })
    return { status: r.status(), ...(await r.json().catch(() => ({}))) }
  }
  return { username, page, call }
}
/** Everyone in `others` becomes a friend of `host`. */
export async function befriend(host, others) {
  for (const p of others) {
    await host.call('POST', '/api/friends/requests', { to_user: p.username })
    for (const r of (await p.call('GET', '/api/friends/requests/pending')).requests) await p.call('PUT', `/api/friends/requests/${r.id}`, { action: 'accept' })
  }
}
export const shot = async (p, name) => { await sleep(350); await p.page.screenshot({ path: path.join(out, `${width}-${lang}-${theme}-${name}.png`) }) }
export const wide = async (p, where) => assert.ok(await p.page.evaluate(() => document.documentElement.scrollWidth <= innerWidth + 1), `${where}: the page scrolls sideways`)
