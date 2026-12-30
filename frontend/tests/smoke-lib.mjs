// Shared plumbing for the closed-loop browser gates (route-smoke.mjs,
// interaction-smoke.mjs). No dependencies beyond an installed Playwright.
//
// Env:
//   PLAYWRIGHT_MODULE  path to playwright-core/index.mjs (or playwright);
//                      falls back to resolving `playwright-core` / `playwright`
//   CHROME_PATH        Chromium executable; omitted → Playwright's own download
//   TEST_URL           an already running dev server; omitted → this module
//                      starts Vite with tests/vite.chatpill.config.js (fake
//                      socket.io, so no Flask is needed) on SMOKE_PORT (5197)
import { spawn } from 'node:child_process'
import { readFileSync } from 'node:fs'
import path from 'node:path'
import { fileURLToPath } from 'node:url'

export const HERE = path.dirname(fileURLToPath(import.meta.url))
export const FRONTEND = path.resolve(HERE, '..')
export const REPO = path.resolve(FRONTEND, '..')

export async function loadPlaywright() {
  const candidates = [process.env.PLAYWRIGHT_MODULE, 'playwright-core', 'playwright'].filter(Boolean)
  const errors = []
  for (const c of candidates) {
    try { return await import(c) } catch (e) { errors.push(`${c}: ${e.message.split('\n')[0]}`) }
  }
  console.error('Could not load Playwright. Set PLAYWRIGHT_MODULE=/abs/path/to/playwright-core/index.mjs')
  for (const e of errors) console.error('  ' + e)
  process.exit(2)
}

export async function launchBrowser(engine) {
  const opts = { headless: true }
  if (process.env.CHROME_PATH && engine.name() === 'chromium') opts.executablePath = process.env.CHROME_PATH
  return engine.launch(opts)
}

/** Start Vite unless TEST_URL points at a running server. Returns { base, stop }. */
export async function ensureServer({ port = Number(process.env.SMOKE_PORT || 5197), config = 'tests/vite.chatpill.config.js' } = {}) {
  if (process.env.TEST_URL) return { base: process.env.TEST_URL.replace(/\/$/, ''), stop: async () => {} }
  const base = `http://127.0.0.1:${port}`
  const vite = path.join(FRONTEND, 'node_modules/vite/bin/vite.js')
  const child = spawn(process.execPath, [vite, '--config', config, '--host', '127.0.0.1', '--port', String(port), '--strictPort'],
    { cwd: FRONTEND, stdio: ['ignore', 'pipe', 'pipe'] })
  let log = ''
  child.stdout.on('data', d => { log += d })
  child.stderr.on('data', d => { log += d })
  const deadline = Date.now() + 30_000
  while (Date.now() < deadline) {
    if (child.exitCode !== null) break
    try {
      const r = await fetch(base + '/', { signal: AbortSignal.timeout(1000) })
      if (r.ok) return { base, stop: () => stop(child) }
    } catch { /* not up yet */ }
    await sleep(250)
  }
  await stop(child)
  console.error('Vite did not come up on ' + base + '\n' + log.slice(-2000))
  process.exit(2)
}

async function stop(child) {
  if (child.exitCode !== null) return
  child.kill('SIGTERM')
  await Promise.race([new Promise(r => child.once('exit', r)), sleep(3000)])
  if (child.exitCode === null) child.kill('SIGKILL')
}

export const sleep = (ms) => new Promise(r => setTimeout(r, ms))

// ── Mocked session ──────────────────────────────────────────────────────────
export const ME = 'horizon'
// role_info.permissions is what AdminUsers gates on; without it /admin
// bounces to /home and the admin table is never rendered by the smoke.
export const USER = {
  id: 1, username: ME, display_name: 'Horizon', role: 'horizon', lang: null, avatar_url: null,
  role_info: { name: 'horizon', permissions: ['admin'] },
}

/* The real deck, so the tarot fan and picks carry the fields the page reads
   (img, name, keywords, description); positions mirror tarot_controller. */
export const DECK = JSON.parse(readFileSync(path.join(REPO, 'Backend/data/tarot_deck.json'), 'utf8'))
export const POSITIONS = [
  { key: 'past', label: 'Past', label_zh: '过去' },
  { key: 'present', label: 'Present', label_zh: '现在' },
  { key: 'future', label: 'Future', label_zh: '未来' },
]

/* Every list key a page reads off a response with `d.<key> || []` or
   `d.<key>.map(...)` (grep of src/), so the catch-all answer never makes a
   page throw on shape alone. A real-backend failure is not what these gates
   measure; a render crash is. */
export const EMPTY_LISTS = Object.fromEntries([
  'items', 'followups', 'messages', 'deals', 'categories', 'requests', 'prompts', 'groups', 'cards',
  'suggestions', 'strengths', 'skipped', 'reviews', 'repeat_days', 'readings', 'posts', 'positions',
  'polls', 'points', 'memos', 'meetups', 'lists', 'listings', 'friends', 'friend_requests',
  'contact_requests', 'colors', 'cautions', 'buyers', 'users', 'conversations', 'online', 'codes',
  'plans', 'entries', 'tasks', 'bills', 'participants', 'history', 'releases', 'results', 'rates',
  'sublets', 'wanted', 'photos', 'members', 'notifications', 'sessions',
  // read as `c.cities` (Bazi CastForm) and `d.allowed` (Profile privacy)
  'cities', 'allowed',
].map(k => [k, []]))

export const json = (body, status = 200) => (route) =>
  route.fulfill({ status, contentType: 'application/json', body: JSON.stringify(typeof body === 'function' ? body(route) : body) })

/** Register the baseline mocks. Later `context.route` calls win, so callers add specifics after this. */
export async function mockApi(context, { loggedIn = true, user = USER } = {}) {
  await context.route('**/api/**', json({ ok: true, ...EMPTY_LISTS, result: null, release: null, count: 0, total: 0, unread: { total: 0, by_friend: {} }, funnels: {} }))
  await context.route('**/api/auth/check-session', json(loggedIn
    ? { ok: true, logged_in: true, local_dev: false, user }
    : { ok: true, logged_in: false, local_dev: false }))
  await context.route('**/api/friends/notifications', json({ ok: true, unread: { total: 0, by_friend: {} }, friend_requests: [], contact_requests: [] }))
  // A seller / profile other than the mocked user, so /u/:username and
  // /market/u/:sellerUsername render the other-person view instead of
  // redirecting to the viewer's own tab.
  await context.route('**/api/auth/users/*/public', json((route) => {
    const username = decodeURIComponent(route.request().url().split('/api/auth/users/')[1].split('/')[0])
    return { ok: true, user: { username, display_name: username[0].toUpperCase() + username.slice(1), avatar_url: null, role: 'user', bio: '' } }
  }))
  await context.route('**/api/tarot/deck', json({ ok: true, count: DECK.length, cards: DECK, positions: POSITIONS }))
  await context.route('**/api/tarot/faces', json({
    ok: true, reward_days: [3, 5, 7], step: 4, due: false, next_in: 1,
    faces: DECK.filter(c => c.arcana === 'major').map((c, i) => ({
      id: c.id, name: c.name, name_zh: c.name_zh, img: c.img, upgraded_img: `upgraded/${c.id}.jpg`, won: i % 3 === 0, in_use: i % 3 === 0,
    })),
  }))
  const guide = { id: 'guide-1', title: 'Smoke trip', country: 'JP', city: 'Kyoto', intro: '', cover_url: null, num_days: 1, shared_by: 'Mia', updated_at: '2026-12-25T18:00:00', mine: false }
  await context.route('**/api/travel/guides?*', json({ ok: true, guides: [guide], has_more: false }))
  await context.route('**/api/travel/guides/places', json({ ok: true, places: [{ country: 'JP', cities: ['Kyoto'] }], countries: ['JP', 'US'] }))
  await context.route('**/api/travel/guides/guide-1', json({ ok: true, guide: { ...guide, entries: [{ id: 1, day_number: 1, type: 'lunch', time_start: '12:00', time_end: null, name: 'Lunch', address: null }] } }))
  await context.route('**/api/version', json({ ok: true, release: { version: '0.0.0-smoke', git_sha: 'smoke', released_at: new Date().toISOString(), summary_en: '', summary_zh: '' } }))
  await context.route('**/api/version/history*', json({ ok: true, releases: [] }))
}

/** Quiet localStorage so banners and onboarding do not sit over the page. */
export async function quietInit(page, lang = 'en', theme = 'light') {
  await page.addInitScript(([l, theme]) => {
    localStorage.setItem('archbay.lang', l)
    localStorage.setItem('theme', theme)
    localStorage.setItem('archbay.nav', 'closed')
    localStorage.setItem('market_onboarding_seen', '1')
    localStorage.setItem('archbay.push_prompt.snoozed_until', String(Date.now() + 864e5))
  }, [lang, theme])
}

/* A missing static asset (a card image the dev server does not have) is a
   `Failed to load resource` console line, not a render failure; it is counted
   separately so the table still shows it. */
export function collectErrors(page) {
  const out = { pageerrors: [], consoleErrors: [], resourceErrors: [] }
  page.on('pageerror', e => out.pageerrors.push(String(e?.stack || e)))
  page.on('console', m => {
    if (m.type() !== 'error') return
    const text = m.text()
    if (/Failed to load resource/.test(text)) out.resourceErrors.push(text)
    else out.consoleErrors.push(text)
  })
  return out
}

export const VIEWPORTS = { 390: { width: 390, height: 844 }, 1440: { width: 1440, height: 900 } }

/** Plain fixed-width table for the terminal. */
export function printTable(rows, columns) {
  const widths = columns.map(c => Math.max(c.length, ...rows.map(r => String(r[c] ?? '').length)))
  const line = (vals) => vals.map((v, i) => String(v ?? '').padEnd(widths[i])).join('  ')
  console.log(line(columns))
  console.log(widths.map(w => '-'.repeat(w)).join('  '))
  for (const r of rows) console.log(line(columns.map(c => r[c])))
}

/** On Chats: the round + beside the search box. 0 add a friend, 1 find a group, 2 new group. */
export async function chatsPlus(page, item) {
  await page.locator('.fr-more--add button').first().click()
  await page.locator('.fr-more--add .fr-menu__item').nth(item).click()
}

/** Switch the language the way a person does: the avatar's menu on a signed-in
 *  phone, the globe in the top bar everywhere else. */
export async function switchLang(page, to) {
  const name = to === 'zh' ? '中文' : 'English'
  if (await page.locator('.avatar-menu').count()) {
    await page.locator('.avatar-menu > .topbar-user').click()
    await page.locator('.avatar-menu__panel').getByRole('button', { name, exact: true }).click()
    await page.keyboard.press('Escape')
  } else {
    await page.locator('.lang-switch-btn:visible').first().click()
    await page.getByRole('menuitemradio', { name, exact: true }).click()
  }
}

/** Open Settings from the top bar: a row of the avatar's menu on a phone. */
export async function openSettings(page) {
  await page.locator('.topbar-user').click()
  if (await page.locator('.avatar-menu').count()) await page.locator('.avatar-menu__row[href="/profile"]').click()
}
