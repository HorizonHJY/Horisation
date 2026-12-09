// PWA auto-refresh check against a real Vite build.
//
// Serves ./dist, then intercepts the shell *probe* only (`/?shell=<ts>`; the
// document itself keeps serving the real build) so the page sees a deployment
// that never actually lands. That is the worst case: it proves the app
// refreshes itself once and then stops instead of looping.
//
//   1 auto    visible, nothing typed → exactly one document reload, same
//             path and query plus the build marker, Cache API emptied,
//             sessionStorage guard written; every later check only offers
//             the banner, never a second reload
//   2 typing  real keystrokes in a field → no reload, text intact, banner
//             shown; the reload happens on the next focus change after the
//             field is left
//   3 focus   auto-focused but empty field → reloads anyway (focus alone is
//             not typing, otherwise the app could stay old forever)
//   4 same    probe matches the running build → no reload, no banner
//   5 chain   a reload that does land on the new build releases the guard,
//             so the deployment after it refreshes by itself too
//
// Document loads are counted with page.on('load'); client-side router
// navigations are not reloads and must not be counted as such.
//
// Run `npm run build` first.
// Env: PLAYWRIGHT_MODULE, CHROME_PATH, PORT (default 5191), SHOT_DIR
import fs from 'node:fs/promises'
import http from 'node:http'
import path from 'node:path'
import { fileURLToPath } from 'node:url'

const PW = process.env.PLAYWRIGHT_MODULE
const EXE = process.env.CHROME_PATH
if (!PW || !EXE) { console.error('Set PLAYWRIGHT_MODULE and CHROME_PATH'); process.exit(2) }
const { chromium } = await import(PW)

const HERE = path.dirname(fileURLToPath(import.meta.url))
const DIST = path.resolve(HERE, '../dist')
const PORT = Number(process.env.PORT || 5191)
const BASE = `http://127.0.0.1:${PORT}`
const OUT = process.env.SHOT_DIR || path.resolve(HERE, '../../Doc/fix-shots/20261209')
await fs.mkdir(OUT, { recursive: true })

const REAL_INDEX = await fs.readFile(path.join(DIST, 'index.html'), 'utf8')
const REAL_ASSET = REAL_INDEX.match(/\/assets\/index-[A-Za-z0-9_-]+\.js/)?.[0]
if (!REAL_ASSET) { console.error('No hashed entry in dist/index.html — run npm run build'); process.exit(2) }
const FAKE_ASSET = '/assets/index-F4keBu1ld.js'
const FAKE_BUILD = 'F4keBu1ld'
const FAKE_INDEX = REAL_INDEX.split(REAL_ASSET).join(FAKE_ASSET)

// A public deep link, so the path and query under test stay put instead of
// being rewritten by an auth redirect mid-check.
const PAGE = '/login?next=%2Fmarket'

// ── static server over dist ────────────────────────────────────────
const TYPES = {
  '.html': 'text/html', '.js': 'text/javascript', '.css': 'text/css',
  '.json': 'application/json', '.webmanifest': 'application/manifest+json',
  '.png': 'image/png', '.ico': 'image/x-icon', '.svg': 'image/svg+xml',
  '.txt': 'text/plain', '.woff2': 'font/woff2',
}
const server = http.createServer(async (req, res) => {
  const url = new URL(req.url, BASE)
  let rel = decodeURIComponent(url.pathname)
  if (rel === '/' || !path.extname(rel)) rel = '/index.html'     // SPA fallback
  const file = path.join(DIST, path.normalize(rel))
  if (!file.startsWith(DIST)) { res.writeHead(403).end(); return }
  try {
    const body = await fs.readFile(file)
    res.writeHead(200, {
      'content-type': TYPES[path.extname(file)] || 'application/octet-stream',
      'cache-control': 'no-cache',
    }).end(body)
  } catch {
    res.writeHead(404).end('not found')
  }
})
await new Promise(r => server.listen(PORT, '127.0.0.1', r))

const failures = []
const report = []
const ok = (name, cond, detail) => {
  report.push(`${cond ? 'PASS' : 'FAIL'}  ${name}${detail ? ` — ${detail}` : ''}`)
  if (!cond) failures.push(name)
}

const browser = await chromium.launch({ headless: true, executablePath: EXE })

/* A fresh context per scenario: sessionStorage, caches and the service
   worker must not leak between them. `probe` decides what a /index.html?ts=
   request answers with, and can be swapped mid-scenario. */
async function openApp({ probe, doc = null }) {
  const context = await browser.newContext({ viewport: { width: 390, height: 844 } })
  const json = (body) => (r) => r.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify(body) })
  await context.route('**/api/**', json({ ok: true }))
  await context.route('**/api/auth/check-session', json({ ok: true, logged_in: false, local_dev: false, user: null }))
  await context.route('**/socket.io/**', r => r.abort())
  await context.route(/[?&]shell=/, r => r.fulfill({
    status: 200, contentType: 'text/html', headers: { 'cache-control': 'no-store' }, body: probe(),
  }))
  // Scenario 5 only: let the served document change too, so a reload can
  // actually land on the new build.
  if (doc) await context.route('**/login*', r => r.fulfill({
    status: 200, contentType: 'text/html', body: doc(),
  }))
  const page = await context.newPage()
  const loads = []
  page.on('load', () => loads.push(page.url()))      // document loads only
  const errors = []
  page.on('pageerror', e => errors.push(String(e)))
  return { context, page, loads, errors }
}

const tick = (page) => page.evaluate(() => {
  window.dispatchEvent(new Event('focus'))
  document.dispatchEvent(new Event('visibilitychange'))
})
const settle = (page, ms = 700) => page.waitForTimeout(ms)
const reloaded = (page) => page.waitForFunction(
  () => location.search.includes('_v='), null, { timeout: 8000 },
).then(() => true, () => false)

// ── 1 · visible and idle: one automatic reload, then the guard holds ──
{
  const { context, page, loads, errors } = await openApp({ probe: () => FAKE_INDEX })
  await page.goto(BASE + PAGE, { waitUntil: 'domcontentloaded' })
  // Something in the Cache API to prove refreshApp wipes it.
  await page.evaluate(() => caches.open('archbay-stale').then(c => c.put('/stale', new Response('old'))))
  await reloaded(page)

  const url = new URL(page.url())
  ok('1 auto · refreshed itself without being asked', url.search.includes('_v='), url.href.replace(BASE, ''))
  ok('1 auto · reload carries the new build id', url.searchParams.get('_v') === FAKE_BUILD, String(url.searchParams.get('_v')))
  ok('1 auto · path preserved', url.pathname === '/login', url.pathname)
  ok('1 auto · existing query preserved', url.searchParams.get('next') === '/market', String(url.searchParams.get('next')))
  ok('1 auto · exactly one reload', loads.length === 2, `${loads.length} document load(s)`)

  const guard = await page.evaluate(() => sessionStorage.getItem('archbay.pendingBuild'))
  ok('1 auto · sessionStorage guard names the target build', guard === FAKE_ASSET, String(guard))
  const cacheKeys = await page.evaluate(() => caches.keys())
  ok('1 auto · Cache API emptied by the refresh', cacheKeys.length === 0, JSON.stringify(cacheKeys))

  // The document still serves the old build, so the probe keeps reporting an
  // update. Poke every check trigger: the guard must turn that into a banner.
  for (let i = 0; i < 4; i++) { await tick(page); await settle(page, 600) }
  ok('1 auto · no reload loop after the refresh did not take',
    loads.length === 2, `${loads.length} document load(s): ${loads.map(u => u.replace(BASE, '')).join(' → ')}`)
  ok('1 auto · manual banner offered as the fallback', await page.locator('.app-update').count() === 1)
  ok('1 auto · banner has a refresh button', await page.locator('.app-update__btn').count() === 1)
  await page.screenshot({ path: path.join(OUT, 'pwa-refresh-banner-390.png') })
  ok('1 auto · no page errors', errors.length === 0, errors.join(' | '))
  report.push(`      loads: ${loads.map(u => u.replace(BASE, '')).join(' → ')}`)
  await context.close()
}

// ── 2 · typing: hold the reload until the field is left ───────────
{
  let probe = () => REAL_INDEX                       // no update yet
  const { context, page, loads, errors } = await openApp({ probe: () => probe() })
  await page.goto(BASE + PAGE, { waitUntil: 'domcontentloaded' })
  await settle(page)

  // A half-written message: real keystrokes into a focused field.
  await page.evaluate(() => {
    const el = document.createElement('textarea')
    el.id = 'half-written'
    Object.assign(el.style, { position: 'fixed', top: '0', left: '0', zIndex: '9999' })
    document.body.appendChild(el)
    el.focus()
  })
  await page.keyboard.type('half a sentence')
  probe = () => FAKE_INDEX                            // deployment lands now
  await tick(page)
  await settle(page, 1500)

  ok('2 typing · keystrokes are not interrupted', loads.length === 1, `${loads.length} document load(s)`)
  ok('2 typing · banner shown so the user can refresh on purpose',
    await page.locator('.app-update').count() === 1)
  ok('2 typing · the typed text survived',
    await page.evaluate(() => document.getElementById('half-written')?.value) === 'half a sentence')
  await page.screenshot({ path: path.join(OUT, 'pwa-refresh-typing-390.png') })

  // Field left: the next focus/visibility change may refresh.
  await page.evaluate(() => document.getElementById('half-written').blur())
  await tick(page)
  const did = await reloaded(page)
  ok('2 typing · refreshes on the next focus change once the field is left',
    did && new URL(page.url()).searchParams.get('_v') === FAKE_BUILD, page.url().replace(BASE, ''))
  for (let i = 0; i < 3; i++) { await tick(page); await settle(page, 500) }
  ok('2 typing · still only one reload', loads.length === 2, `${loads.length} document load(s)`)
  ok('2 typing · no page errors', errors.length === 0, errors.join(' | '))
  await context.close()
}

// ── 3 · focused but empty: focus alone must not block the update ──
{
  let probe = () => REAL_INDEX
  const { context, page, loads, errors } = await openApp({ probe: () => probe() })
  await page.goto(BASE + PAGE, { waitUntil: 'domcontentloaded' })
  await settle(page)
  await page.evaluate(() => {
    const el = document.createElement('input')
    el.type = 'text'
    el.id = 'auto-focused'
    Object.assign(el.style, { position: 'fixed', top: '0', left: '0', zIndex: '9999' })
    document.body.appendChild(el)
    el.focus()                                        // focused, never typed into
  })
  probe = () => FAKE_INDEX
  await tick(page)
  const did = await reloaded(page)
  ok('3 focus · an empty focused field does not postpone the update', did, page.url().replace(BASE, ''))
  ok('3 focus · exactly one reload', loads.length === 2, `${loads.length} document load(s)`)
  ok('3 focus · no page errors', errors.length === 0, errors.join(' | '))
  await context.close()
}

// ── 4 · nothing new: stay put and stay quiet ──────────────────────
{
  const { context, page, loads, errors } = await openApp({ probe: () => REAL_INDEX })
  await page.goto(BASE + PAGE, { waitUntil: 'domcontentloaded' })
  for (let i = 0; i < 4; i++) { await tick(page); await settle(page, 500) }
  ok('4 same · no reload when the deployed build is the one running',
    loads.length === 1, `${loads.length} document load(s)`)
  ok('4 same · no banner', await page.locator('.app-update').count() === 0)
  ok('4 same · no cache-busting query added', !page.url().includes('_v='), page.url().replace(BASE, ''))
  ok('4 same · no page errors', errors.length === 0, errors.join(' | '))
  await context.close()
}

// ── 5 · the next deployment after a successful refresh ────────────
{
  const SECOND = '/assets/index-Sec0ndOne.js'
  let probe = () => FAKE_INDEX
  let doc = () => REAL_INDEX
  const { context, page, loads, errors } = await openApp({ probe: () => probe(), doc: () => doc() })
  // Both invented entry scripts are the real bundle under another name, so
  // the app still boots after each reload.
  const bundle = await fs.readFile(path.join(DIST, REAL_ASSET.replace('/assets/', 'assets/')), 'utf8')
  for (const name of [FAKE_ASSET, SECOND]) {
    await context.route(`**${name}`, r => r.fulfill({ status: 200, contentType: 'text/javascript', body: bundle }))
  }

  await page.goto(BASE + PAGE, { waitUntil: 'domcontentloaded' })
  doc = () => FAKE_INDEX                              // this reload will land
  await reloaded(page)
  await settle(page, 800)
  ok('5 chain · first deployment picked up', loads.length === 2, `${loads.length} document load(s)`)
  const onNew = await page.evaluate(() =>
    document.querySelector('script[type="module"][src*="/assets/"]')?.src || '')
  ok('5 chain · the page is now running the new build', onNew.endsWith(FAKE_ASSET), onNew.replace(BASE, ''))
  const guard = await page.evaluate(() => sessionStorage.getItem('archbay.pendingBuild'))
  ok('5 chain · guard released once the reload landed', guard === null, String(guard))
  ok('5 chain · no banner after a successful refresh', await page.locator('.app-update').count() === 0)

  // Second deployment on top of the first.
  const SECOND_INDEX = REAL_INDEX.split(REAL_ASSET).join(SECOND)
  probe = () => SECOND_INDEX
  doc = () => SECOND_INDEX
  await tick(page)
  await page.waitForFunction(() => location.search.includes('_v=Sec0ndOne'), null, { timeout: 8000 })
    .catch(() => {})
  await page.waitForLoadState('load').catch(() => {})
  await settle(page, 800)
  ok('5 chain · second deployment also refreshes by itself',
    page.url().includes('_v=Sec0ndOne'), page.url().replace(BASE, ''))
  ok('5 chain · one reload per deployment, three loads in total',
    loads.length === 3, `${loads.length} document load(s)`)
  ok('5 chain · no page errors', errors.length === 0, errors.join(' | '))
  await context.close()
}

await browser.close()
server.close()

console.log(`running build ${REAL_ASSET}, probe reports ${FAKE_ASSET}`)
console.log(report.join('\n'))
console.log(failures.length ? `\n${failures.length} FAILURE(S): ${failures.join(', ')}` : '\nall checks passed')
process.exit(failures.length ? 1 : 0)
