// Friends and Groups i18n screenshot check.
// Mocks the auth session and the /api endpoints each page calls on open,
// then screenshots /friends and /groups at 390 and 1440 in both languages.
import fs from 'node:fs/promises'
import path from 'node:path'
import { fileURLToPath } from 'node:url'

const PW = process.env.PLAYWRIGHT_MODULE
const EXE = process.env.CHROME_PATH
if (!PW || !EXE) { console.error('Set PLAYWRIGHT_MODULE and CHROME_PATH'); process.exit(2) }
const { chromium } = await import(PW)
const HERE = path.dirname(fileURLToPath(import.meta.url))
const BASE = process.env.TEST_URL || 'http://127.0.0.1:5188'
const OUT = process.env.SHOT_DIR || path.resolve(HERE, '../../Doc/fix-shots/20261209')
await fs.mkdir(OUT, { recursive: true })

const USER = {
  id: 1, username: 'horizon', display_name: 'Horizon',
  role: 'horizon', lang: null, avatar_url: null,
}
const FRIENDS = { ok: true, friends: [
  { username: 'alice', display_name: 'Alice', avatar_url: null, is_online: true },
  { username: 'bob',   display_name: 'Bob',   avatar_url: null, is_online: false },
] }
const CONVERSATIONS = { ok: true, conversations: [
  { username: 'alice', display_name: 'Alice', avatar_url: null,
    last_content: 'See you tomorrow!', last_sender: 'alice',
    last_at: '2026-12-08T20:00:00Z', unread: 0, is_friend: true },
  { username: 'carol', display_name: 'Carol', avatar_url: null,
    last_content: 'Still available?', last_sender: 'horizon',
    last_at: '2026-12-07T15:00:00Z', unread: 0, is_friend: false },
] }
const SUGGESTIONS = { ok: true, suggestions: [
  { username: 'dan',  display_name: 'Dan',  avatar_url: null, mutual_count: 3 },
  { username: 'erin', display_name: 'Erin', avatar_url: null, mutual_count: 1 },
] }
const GROUPS = { ok: true, groups: [
  { id: 1, name: 'Weekend hikers', member_count: 8 },
  { id: 2, name: 'Dinner club',    member_count: 4 },
] }
const REQS_SENT    = { ok: true, requests: [] }
const REQS_PENDING = { ok: true, requests: [] }

async function mock(context) {
  await context.route('**/api/**', r => r.fulfill({
    status: 200, contentType: 'application/json', body: JSON.stringify({ ok: true }),
  }))
  await context.route('**/api/auth/check-session', r => r.fulfill({
    status: 200, contentType: 'application/json',
    body: JSON.stringify({ ok: true, logged_in: true, local_dev: false, user: USER }),
  }))
  await context.route('**/api/friends/list*', r => r.fulfill({
    status: 200, contentType: 'application/json', body: JSON.stringify(FRIENDS),
  }))
  await context.route('**/api/friends/conversations*', r => r.fulfill({
    status: 200, contentType: 'application/json', body: JSON.stringify(CONVERSATIONS),
  }))
  await context.route('**/api/friends/suggestions*', r => r.fulfill({
    status: 200, contentType: 'application/json', body: JSON.stringify(SUGGESTIONS),
  }))
  await context.route('**/api/friends/requests/sent*', r => r.fulfill({
    status: 200, contentType: 'application/json', body: JSON.stringify(REQS_SENT),
  }))
  await context.route('**/api/friends/requests/pending*', r => r.fulfill({
    status: 200, contentType: 'application/json', body: JSON.stringify(REQS_PENDING),
  }))
  await context.route('**/api/groups*', r => r.fulfill({
    status: 200, contentType: 'application/json', body: JSON.stringify(GROUPS),
  }))
  await context.route('**/api/notifications*', r => r.fulfill({
    status: 200, contentType: 'application/json', body: JSON.stringify({ ok: true, items: [] }),
  }))
}

const browser = await chromium.launch({ headless: true, executablePath: EXE })

for (const [page_name, route] of [['friends', '/friends'], ['groups', '/groups']]) {
  for (const lang of ['en', 'zh']) {
    for (const width of [390, 1440]) {
      const context = await browser.newContext({
        viewport: { width, height: width === 390 ? 844 : 900 },
      })
      await mock(context)
      const page = await context.newPage()
      await page.addInitScript((l) => {
        localStorage.setItem('archbay.lang', l)
        localStorage.setItem('theme', 'light')
        localStorage.setItem('archbay.nav', 'closed')
        localStorage.setItem('archbay.guest', '1')
        localStorage.setItem('horisation_user', JSON.stringify({ username: 'horizon' }))
      }, lang)
      await page.goto(`${BASE}${route}`, { waitUntil: 'networkidle' })
      await page.waitForTimeout(1200)
      const shot = `community-${page_name}-${lang}-${width}.png`
      await page.screenshot({ path: path.join(OUT, shot), fullPage: true })
      console.log('wrote', shot)
      await context.close()
    }
  }
}

await browser.close()
console.log('ok')
