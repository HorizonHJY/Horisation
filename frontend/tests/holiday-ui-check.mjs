// Holiday decorations: full Chromium, each holiday and "none" × 390/1440 × light/dark × en/zh.
// Starts an isolated Vite with the shared fake socket; the API is mocked.
//
//   CHROME_PATH=<chromium> PLAYWRIGHT_MODULE=<playwright-core/index.mjs> node tests/holiday-ui-check.mjs
//
// Env: HOLIDAYS=christmas (comma list, default: every holiday in the table),
//      SHOT_DIR (screenshots are written only when it is set), TEST_URL.
import assert from 'node:assert/strict'
import fs from 'node:fs/promises'
import path from 'node:path'
import { HOLIDAYS } from '../src/holiday/config.js'
import { ensureServer, mockApi, quietInit, collectErrors, json, USER, VIEWPORTS, printTable, sleep } from './smoke-lib.mjs'

if (!process.env.CHROME_PATH || !process.env.PLAYWRIGHT_MODULE) {
  throw new Error('Set CHROME_PATH to full Chromium and PLAYWRIGHT_MODULE to the installed Playwright module')
}
const pw = await import(process.env.PLAYWRIGHT_MODULE)
const chromium = pw.chromium ?? pw.default?.chromium
const server = await ensureServer({ port: 5196 })
const base = server.base
const out = process.env.SHOT_DIR || ''
if (out) await fs.mkdir(out, { recursive: true })

const ids = (process.env.HOLIDAYS ? process.env.HOLIDAYS.split(',') : HOLIDAYS.map(h => h.id))
const browser = await chromium.launch({ headless: true, executablePath: process.env.CHROME_PATH })
const rows = []
let failed = 0

const shot = async (page, name) => { if (out) await page.screenshot({ path: path.join(out, name + '.png') }) }
// A holiday's own files: its folder on the dev server, its chunk in a build.
const OWN = new RegExp(`(/src/holiday/|/assets/)(${HOLIDAYS.map(h => h.id).join('|')})[-/]`)
const holidayRequests = (urls) => urls.filter(u => OWN.test(u))

async function open({ holiday, width, theme, lang, loggedIn = true, nav = 'closed', reducedMotion = false, route = '/home' }) {
  const context = await browser.newContext({
    viewport: VIEWPORTS[width], deviceScaleFactor: width === 390 ? 2 : 1,
    reducedMotion: reducedMotion ? 'reduce' : 'no-preference',
  })
  await mockApi(context, { loggedIn })
  const page = await context.newPage()
  const errors = collectErrors(page)
  const urls = []
  page.on('request', r => urls.push(r.url()))
  await quietInit(page, lang, theme)
  await page.addInitScript((n) => localStorage.setItem('archbay.nav', n), nav)
  await page.goto(`${base}${route}?holiday=${holiday}`, { waitUntil: 'networkidle' })
  await page.waitForSelector(loggedIn ? '.topbar' : '.login-form-wrap')
  if (holiday !== 'none') await page.waitForSelector('.holiday-decor', { state: 'attached' })
  await sleep(400)
  return { context, page, errors, urls }
}

const rect = (page, sel) => page.evaluate((s) => {
  const el = document.querySelector(s)
  if (!el) return null
  const r = el.getBoundingClientRect()
  return { left: r.left, right: r.right, top: r.top, bottom: r.bottom, width: r.width, height: r.height }
}, sel)

async function check(name, fn) {
  try { await fn(); rows.push({ check: name, result: 'pass' }) }
  catch (e) { failed += 1; rows.push({ check: name, result: 'FAIL ' + String(e.message).split('\n')[0] }) }
}

for (const width of [390, 1440]) {
  for (const theme of ['light', 'dark']) {
    const lang = theme === 'light' ? 'en' : 'zh'

    // ── No holiday: nothing is added and nothing is downloaded ────────────
    await check(`none ${width} ${theme} shell`, async () => {
      const { context, page, errors, urls } = await open({ holiday: 'none', width, theme, lang })
      assert.equal(await page.locator('.holiday-decor').count(), 0)
      assert.deepEqual(holidayRequests(urls), [])
      assert.equal(await page.evaluate(() => document.documentElement.dataset.holiday), undefined)
      await shot(page, `none-topbar-${width}-${theme}`)
      if (width === 1440) {
        await page.keyboard.press('[')
        await sleep(500)
        await shot(page, `none-sidebar-${width}-${theme}`)
      }
      assert.deepEqual(errors.pageerrors, [])
      await context.close()
    })
    await check(`none ${width} ${theme} login`, async () => {
      const { context, page, urls } = await open({ holiday: 'none', width, theme, lang, loggedIn: false, route: '/login' })
      assert.equal(await page.locator('.holiday-decor').count(), 0)
      assert.deepEqual(holidayRequests(urls), [])
      await shot(page, `none-login-${width}-${theme}`)
      await context.close()
    })

    for (const holiday of ids) {
      // ── Top bar ─────────────────────────────────────────────────────────
      await check(`${holiday} ${width} ${theme} topbar`, async () => {
        const { context, page, errors } = await open({ holiday, width, theme, lang })
        const decor = page.locator('.holiday-decor[data-slot="topbar"]')
        assert.equal(await decor.count(), 1)
        assert.equal(await decor.getAttribute('aria-hidden'), 'true')
        assert.equal(await decor.evaluate(el => getComputedStyle(el.firstElementChild).pointerEvents), 'none')
        assert.equal(await page.evaluate(() => document.documentElement.dataset.holiday), holiday)
        // The page must not grow sideways, and the bar keeps its height.
        assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth), 'horizontal overflow')
        assert.equal(Math.round((await rect(page, '.topbar')).height), 60)
        // Every control in the bar is still the top element at its centre.
        const blocked = await page.evaluate(() => {
          const bad = []
          for (const el of document.querySelectorAll('.topbar button, .topbar-user')) {
            const r = el.getBoundingClientRect()
            if (!r.width) continue
            const top = document.elementFromPoint(r.left + r.width / 2, r.top + r.height / 2)
            if (!top || !(el === top || el.contains(top) || top.contains(el) || top.closest('button'))) {
              bad.push(el.className || el.tagName)
            }
          }
          return bad
        })
        assert.deepEqual(blocked, [])
        await shot(page, `${holiday}-topbar-${width}-${theme}`)
        // The avatar still opens Settings with the decoration in place.
        await page.locator('.topbar-user').click()
        await page.waitForURL('**/profile')
        assert.deepEqual(errors.pageerrors, [])
        await context.close()
      })

      // ── Sidebar (a phone has none) ──────────────────────────────────────
      if (width === 1440) await check(`${holiday} ${width} ${theme} sidebar`, async () => {
        const { context, page } = await open({ holiday, width, theme, lang })
        await page.keyboard.press('[')
        await sleep(500)
        // A holiday may leave the sidebar without a drawing (colour only).
        assert.ok(await page.locator('.holiday-decor[data-slot="sidebar"]').count() <= 1)
        assert.equal(await page.evaluate(() => document.documentElement.dataset.holiday), holiday)
        // The last row of the footer is still clickable through the decoration.
        const hit = await page.evaluate(() => {
          const rowsEl = document.querySelectorAll('.sidebar-footer .nav-item')
          const el = rowsEl[rowsEl.length - 1]
          const r = el.getBoundingClientRect()
          const top = document.elementFromPoint(r.left + r.width / 2, r.bottom - 3)
          return el === top || el.contains(top)
        })
        assert.ok(hit, 'footer row is covered')
        await shot(page, `${holiday}-sidebar-${width}-${theme}`)
        await context.close()
      })

      // ── Sign-in page ────────────────────────────────────────────────────
      await check(`${holiday} ${width} ${theme} login`, async () => {
        const { context, page, errors } = await open({ holiday, width, theme, lang, loggedIn: false, route: '/login' })
        const decor = page.locator('.holiday-decor[data-slot="login"]')
        assert.equal(await decor.count(), 1)
        // The form is above the decoration: every field takes its own clicks.
        const covered = await page.evaluate(() => {
          const bad = []
          for (const el of document.querySelectorAll('.login-form-wrap input, .login-form-wrap button, .login-form-wrap a')) {
            const r = el.getBoundingClientRect()
            const top = document.elementFromPoint(r.left + r.width / 2, r.top + r.height / 2)
            if (!(el === top || el.contains(top))) bad.push(el.outerHTML.slice(0, 60))
          }
          return bad
        })
        assert.deepEqual(covered, [])
        assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth), 'horizontal overflow')
        await shot(page, `${holiday}-login-${width}-${theme}`)
        assert.deepEqual(errors.pageerrors, [])
        await context.close()
      })
    }
  }
}

// ── The moving part stays between the left end of the bar (menu button; phone: the
//    back button, on a page that has one) and the controls ──
for (const holiday of ids) {
  for (const [width, route] of [[390, '/home'], [390, '/fun/undercover'], [1440, '/home']]) {
    await check(`${holiday} ${width} ${route} run stays in its track`, async () => {
      const { context, page } = await open({ holiday, width, theme: 'light', lang: 'en', route })
      const track = await rect(page, '.holiday-decor[data-slot="topbar"] [data-phase]')
      if (!track) { await context.close(); return }        // this holiday has nothing that moves
      const left = await rect(page, '.hamburger-btn, .back-button')
      const controls = await rect(page, '.topbar > .topbar-user')
      if (width === 1440 || route !== '/home') assert.ok(track.left >= left.right - 0.5, `track starts under what is on the left (${track.left} < ${left.right})`)
      assert.ok(track.right - track.left >= (width === 390 ? 240 : 60), `track has room to run (${track.right - track.left})`)
      assert.ok(track.right <= controls.left + 0.5, `track reaches the controls (${track.right} > ${controls.left})`)
      assert.equal(await page.evaluate(() => getComputedStyle(document.querySelector('.holiday-decor [data-phase]')).overflow), 'hidden')
      await context.close()
    })
  }
  await check(`${holiday} reduced motion: nothing moves`, async () => {
    const { context, page } = await open({ holiday, width: 1440, theme: 'light', lang: 'en', reducedMotion: true })
    const moving = await page.evaluate(async () => {
      const running = () => document.getAnimations().filter(a =>
        a.effect?.target?.closest?.('.holiday-decor') && a.playState === 'running').length
      const first = running()
      await new Promise(r => setTimeout(r, 7000))          // past the first rest
      return { first, later: running(), phase: document.querySelector('.holiday-decor [data-phase]')?.dataset.phase ?? 'rest' }
    })
    assert.deepEqual(moving, { first: 0, later: 0, phase: 'rest' })
    await context.close()
  })
}

// ── The lion only ever moves right: out of the bar, then in again on the left ──
if (ids.includes('springFestival')) {
  await check('springFestival lion goes round', async () => {
    const { context, page } = await open({ holiday: 'springFestival', width: 390, theme: 'light', lang: 'en' })
    const seen = await page.evaluate(async () => {
      const track = document.querySelector('.sf-track').getBoundingClientRect()
      const lion = document.querySelector('.sf-lion')
      const steps = []
      let gone = 0, longest = 0          // ms with no part of the lion in the bar
      let rounds = 0
      const end = performance.now() + 40000   // a round takes about 13 s on a phone
      while (rounds < 2 && performance.now() < end) {
        const before = performance.now()
        await new Promise(requestAnimationFrame)
        const x = new DOMMatrix(getComputedStyle(lion).transform).e
        if (x < steps.at(-1) - 0.5) rounds++
        steps.push(x)
        gone = x >= track.width || x <= -lion.offsetWidth ? gone + performance.now() - before : 0
        longest = Math.max(longest, gone)
      }
      const jumps = steps.flatMap((x, i) => (i && x < steps[i - 1] - 0.5 ? [[steps[i - 1], x]] : []))
      return { width: track.width, lion: lion.offsetWidth, jumps, longest }
    })
    assert.ok(seen.jumps.length >= 2, `two rounds in 40 seconds (${seen.jumps.length})`)
    assert.ok(seen.longest < 300, `the bar is empty for ${seen.longest} ms`)
    for (const [from, to] of seen.jumps) {
      assert.ok(from >= seen.width - seen.lion / 2 && to <= -seen.lion / 2, `turned back in sight (${from} to ${to})`)
    }
    await context.close()
  })
}

// ── The theme Horizon sets for the whole site: read at start, switched in System → Configuration ──
const themed = async ({ site, loggedIn = true, width = 1440, route, day }) => {
  const context = await browser.newContext({ viewport: VIEWPORTS[width] })
  await mockApi(context, { loggedIn })
  await context.route('**/api/auth/check-session', json({ ok: loggedIn, logged_in: loggedIn, user: loggedIn ? USER : undefined, site_theme: site }))
  const puts = []
  let refuse = false
  await context.route('**/api/auth/site-theme', r => {
    puts.push(r.request().postDataJSON().theme)
    return refuse ? json({ ok: false, code: 'HORIZON_REQUIRED' }, 403)(r) : json({ ok: true })(r)
  })
  const page = await context.newPage()
  if (day) await page.clock.setFixedTime(new Date(day))
  const urls = []
  page.on('request', r => urls.push(r.url()))
  await quietInit(page, 'en', 'light')
  await page.goto(base + route, { waitUntil: 'networkidle' })
  return { context, page, puts, urls, refuse: () => { refuse = true }, on: () => page.evaluate(() => document.documentElement.dataset.holiday) }
}
for (const site of ids) await check(`site theme ${site}: sign-in page and home`, async () => {
  for (const at of [{ loggedIn: false, route: '/login' }, { route: '/home' }]) {
    const { context, page, on } = await themed({ site, ...at })
    await page.waitForSelector('.holiday-decor', { state: 'attached' })
    assert.equal(await on(), site)
    await context.close()
  }
})
await check('site theme none on Christmas Day: no holiday, nothing downloaded', async () => {
  const { context, urls, on } = await themed({ site: 'none', route: '/home', day: '2026-12-25T18:00:00Z' })
  assert.equal(await on(), undefined)
  assert.deepEqual(holidayRequests(urls), [])
  await context.close()
})
for (const width of [390, 1440]) await check(`site theme: switching in System at ${width}`, async () => {
  const { context, page, puts, refuse, on } = await themed({ site: 'none', width, route: '/admin/system#config' })
  const section = page.getByTestId('theme-section')
  const option = key => section.locator('input').nth(['auto', 'none', ...HOLIDAYS.map(h => h.id)].indexOf(key))
  assert.ok(await option('none').isChecked())
  for (const id of ids) {
    await option(id).click({ force: true })
    await page.waitForFunction(v => document.documentElement.dataset.holiday === v, id)
  }
  await option('none').click({ force: true })
  await page.waitForFunction(() => !document.documentElement.dataset.holiday)
  assert.deepEqual(puts, [...ids, 'none'])
  refuse()                                    // a refused switch changes nothing
  await option(ids[0]).click({ force: true })
  await page.waitForSelector('.alert-danger')
  assert.ok(await option('none').isChecked())
  assert.equal(await on(), undefined)
  await context.close()
})

await browser.close()
await server.stop()
printTable(rows, ['check', 'result'])
console.log(`\n${rows.length - failed}/${rows.length} passed`)
process.exit(failed ? 1 : 0)
