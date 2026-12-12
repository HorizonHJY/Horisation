// Route DOM smoke gate: every <Route path="…"> in src/App.jsx, loaded at 390
// and 1440 against a mocked API (session: horizon, so every guard opens).
// Pass = zero pageerror, zero console error, non-empty #root. /login and
// /register are PublicOnlyRoute, so they run with a logged-out session.
//
//   npm run test:routes
//   PLAYWRIGHT_MODULE=… CHROME_PATH=… node tests/route-smoke.mjs [--only /tarot,/home]
//
// Starts Vite itself (fake socket.io config) unless TEST_URL is set. Exits 1
// on any FAIL. Routes with params use the sample values in PARAMS; a param
// with no sample is listed as SKIP rather than silently dropped.
import { readFileSync } from 'node:fs'
import path from 'node:path'
import {
  FRONTEND, VIEWPORTS, collectErrors, ensureServer, launchBrowser, loadPlaywright,
  mockApi, printTable, quietInit, sleep,
} from './smoke-lib.mjs'

const PARAMS = {
  username: 'horizon',
  listingId: '1',
  sellerUsername: 'horizon',
  planId: 'plan-1',
}
// Routes that only redirect; the destination is what gets asserted.
const PUBLIC_ONLY = new Set(['/login', '/register'])

const only = (() => {
  const i = process.argv.indexOf('--only')
  return i > 0 ? new Set(process.argv[i + 1].split(',')) : null
})()

export function routesFromApp(src) {
  const out = []
  const re = /<Route\s+([^>]*?)\/?>/g
  let m
  while ((m = re.exec(src))) {
    const attrs = m[1]
    if (/\bindex\b/.test(attrs) && !/\bpath=/.test(attrs)) { out.push('/'); continue }
    const p = /\bpath="([^"]+)"/.exec(attrs)
    if (p) out.push(p[1])
  }
  return [...new Set(out)]
}

function concrete(route) {
  if (route === '*') return { url: '/no-such-route-smoke', note: 'wildcard → /home' }
  const missing = []
  const url = route.replace(/:(\w+)/g, (_, name) => {
    if (PARAMS[name] == null) { missing.push(name); return `:${name}` }
    return PARAMS[name]
  })
  if (missing.length) return { skip: `no sample for :${missing.join(', :')}` }
  return { url }
}

const app = readFileSync(path.join(FRONTEND, 'src/App.jsx'), 'utf8')
const routes = routesFromApp(app)
if (!routes.length) { console.error('No routes found in src/App.jsx'); process.exit(2) }

const { chromium } = await loadPlaywright()
const server = await ensureServer()
const browser = await launchBrowser(chromium)
const rows = []
const skips = []

try {
  for (const route of routes) {
    if (only && !only.has(route)) continue
    const c = concrete(route)
    if (c.skip) { skips.push({ route, reason: c.skip }); continue }
    for (const [label, viewport] of Object.entries(VIEWPORTS)) {
      const context = await browser.newContext({ viewport })
      await mockApi(context, { loggedIn: !PUBLIC_ONLY.has(route) })
      const page = await context.newPage()
      const errs = collectErrors(page)
      await quietInit(page)
      let landed = ''
      let rootChars = 0
      let loadError = ''
      try {
        await page.goto(server.base + c.url, { waitUntil: 'networkidle', timeout: 30_000 })
        // Let lazy effects (deck layout, socket mocks, redirects) settle.
        await sleep(600)
        landed = new URL(page.url()).pathname
        rootChars = await page.evaluate(() => {
          const root = document.getElementById('root')
          return root ? root.innerText.trim().length + root.querySelectorAll('img,svg,canvas,input,button').length : -1
        })
      } catch (e) {
        loadError = String(e.message || e).split('\n')[0]
      }
      const problems = []
      if (loadError) problems.push(`load: ${loadError}`)
      if (rootChars <= 0) problems.push('#root empty')
      if (errs.pageerrors.length) problems.push(`pageerror: ${errs.pageerrors[0].split('\n')[0]}`)
      if (errs.consoleErrors.length) problems.push(`console: ${errs.consoleErrors[0].slice(0, 160)}`)
      rows.push({
        route, width: label, landed, result: problems.length ? 'FAIL' : 'PASS',
        res404: errs.resourceErrors.length, detail: problems.join(' | ') + (c.note && !problems.length ? c.note : ''),
      })
      await context.close()
    }
  }
} finally {
  await browser.close()
  await server.stop()
}

printTable(rows, ['route', 'width', 'landed', 'result', 'res404', 'detail'])
if (skips.length) {
  console.log('\nSKIPPED:')
  for (const s of skips) console.log(`  ${s.route}  (${s.reason})`)
}
const failed = rows.filter(r => r.result === 'FAIL')
console.log(`\n${rows.length - failed.length}/${rows.length} passed, ${skips.length} skipped`)
process.exit(failed.length ? 1 : 0)
