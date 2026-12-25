// Settings → System shows the same version as System → Version.
//
// Mocked API (smoke-lib), so no Flask is needed. For en/zh at 390 and 1440:
//   ok     /api/version answers 1.0.99 → Settings shows 1.0.99, and the System
//          page's current version and first history row show it too
//   fail   /api/version answers 500    → Settings shows the build's number
//   down   the request is aborted      → same
//   empty  the release table is empty  → same
// The build's number is the repo-root release.json. No state may show 1.0.1
// (the frontend/package.json number Settings was stuck on), be blank, or
// overflow sideways; "Check for updates" stays on the card. Under it, "Recent
// updates" lists the three newest releases in the UI language, newest first,
// is read again by a check, and is absent when the history is empty or fails.
//
// Env: PLAYWRIGHT_MODULE, CHROME_PATH, TEST_URL as in smoke-lib.mjs;
//      SHOT_DIR for screenshots + report.json (default: the OS temp folder).
import fs from 'node:fs/promises'
import { readFileSync } from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { REPO, loadPlaywright, launchBrowser, ensureServer, mockApi, quietInit, json } from './smoke-lib.mjs'

const { chromium } = await loadPlaywright()
const OUT = process.env.SHOT_DIR || path.join(os.tmpdir(), 'hz-version-settings')
await fs.mkdir(OUT, { recursive: true })

const BUILD = JSON.parse(readFileSync(path.join(REPO, 'release.json'), 'utf8')).version
const LIVE = '1.0.99'
const OLD = /1\.0\.1(?!\d)/
const RELEASE = { version: LIVE, display: LIVE, git_sha: 'abc1234', released_at: '2026-12-23T18:00:00Z',
  summary_en: 'Settings and the version history now show one number.', summary_zh: '设置页与版本历史显示同一个版本号。' }
const HISTORY = [
  { version: '1.0.97', display: '1.0.97', git_sha: '2b8b1e9', released_at: '2026-12-22T22:10:00Z',
    summary_en: 'Truth or Dare has 248 new prompts, and a prompt no longer comes back until its whole pile has been used, even after a new deal or a change of level.',
    summary_zh: '真心话大冒险新增 248 道题，出过的题在整档用完之前不会再出现，重新发牌和换难度也一样。' },
  { version: '1.0.98', display: '1.0.98', git_sha: '0f6758b', released_at: '2026-12-23T03:16:49Z',
    summary_en: "The phone's bottom switcher is now see-through and shows every page of the current section, with the selected one enlarged.",
    summary_zh: '手机底部的切换条变成透明玻璃，并显示当前分组的全部页面，选中的会放大。' },
  RELEASE, { version: BUILD, display: BUILD, git_sha: '4b3345e', released_at: '2026-12-22T21:49:34Z',
  summary_en: 'Home weather card redesigned.', summary_zh: '首页天气卡改版。' }]

const STATES = {
  ok:    { expect: LIVE,  mock: json({ ok: true, release: RELEASE }) },
  fail:  { expect: BUILD, mock: json({ ok: false, error: 'boom' }, 500) },
  down:  { expect: BUILD, mock: (route) => route.abort() },
  empty: { expect: BUILD, mock: json({ ok: true, release: null }) },
}

const server = await ensureServer()
const browser = await launchBrowser(chromium)
const results = []
let failed = 0

for (const lang of ['en', 'zh']) {
  for (const width of [390, 1440]) {
    for (const [state, { expect, mock }] of Object.entries(STATES)) {
      const name = `${state}-${lang}-${width}`
      const problems = []
      let historyCalls = 0
      const context = await browser.newContext({ viewport: { width, height: width === 390 ? 844 : 900 }, deviceScaleFactor: 2 })
      await mockApi(context)
      await context.route('**/api/version/history*', state === 'fail' ? json({ ok: false, error: 'boom' }, 500)
        : state === 'down' ? (route) => route.abort()
        : json(() => { historyCalls++; return { ok: true, releases: state === 'ok' ? HISTORY : [] } }))
      await context.route('**/api/version', mock)
      const page = await context.newPage()
      await quietInit(page, lang)
      page.on('pageerror', e => problems.push('pageerror: ' + e.message))
      page.on('console', m => {
        // A mocked 500 / aborted request logs a resource error by design.
        if (m.type() === 'error' && !/Failed to load resource|net::ERR_FAILED|socket\.io|WebSocket/.test(m.text())) problems.push('console: ' + m.text())
      })

      const asked = page.waitForRequest(r => new URL(r.url()).pathname === '/api/version')
      await page.goto(`${server.base}/profile`, { waitUntil: 'domcontentloaded' })
      await page.locator('input[name="settings-tab"]').nth(2).check({ force: true })
      const label = page.getByTestId('app-version')
      await label.waitFor({ timeout: 10_000 })
      await asked
      // The build's number shows first; give the answer time to land (or not).
      await page.waitForFunction(v => document.querySelector('[data-testid="app-version"]')?.textContent.trim() === `Arch Bay ${v}`,
        expect, { timeout: 5_000 }).catch(() => {})
      await page.waitForTimeout(300)

      const shown = (await label.textContent()).trim()
      if (shown !== `Arch Bay ${expect}`) problems.push(`shows "${shown}", expected "Arch Bay ${expect}"`)
      const card = page.locator('section[aria-labelledby="version-title"]')
      const cardText = await card.innerText()
      if (OLD.test(cardText)) problems.push('the card still shows 1.0.1')
      if (await card.getByRole('button').count() !== 1) problems.push('the Check for updates button is missing')
      const notes = page.getByTestId('release-notes')
      const items = notes.locator('li')
      if (state === 'ok') {
        const want = [HISTORY[2], HISTORY[1], HISTORY[0]]
        const got = await items.allInnerTexts()
        if (got.length !== 3) problems.push(`recent updates lists ${got.length} releases, expected 3`)
        want.forEach((r, i) => {
          if (!got[i]?.startsWith(r.version)) problems.push(`recent update ${i + 1} is "${got[i]?.slice(0, 40)}", expected ${r.version}`)
          if (!got[i]?.includes(r[`summary_${lang}`])) problems.push(`recent update ${i + 1} is not the ${lang} text of ${r.version}`)
        })
        const before = historyCalls
        await card.getByRole('button').click()
        await page.waitForTimeout(300)
        if (historyCalls <= before) problems.push('a check does not read the release list again')
      } else if (await notes.count()) problems.push('recent updates shows with no history')
      const overflow = await page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth)
      if (overflow > 1) problems.push(`horizontal overflow ${overflow}px`)

      const shots = []
      if (state === 'ok' || state === 'fail') {
        await card.scrollIntoViewIfNeeded()
        const file = `settings-${name}.png`
        await page.screenshot({ path: path.join(OUT, file) })
        shots.push(file)
      }

      let system = null
      if (state === 'ok') {
        await page.goto(`${server.base}/admin/system`, { waitUntil: 'domcontentloaded' })
        const current = page.getByTestId('version-current-value')
        await current.waitFor({ timeout: 10_000 })
        const currentText = (await current.textContent()).trim()
        await page.locator('button[aria-controls="version-history"]').click()
        const first = page.locator('[data-testid="version-history"] li').first()
        const firstText = await first.count() ? (await first.innerText()).trim() : ''
        system = { current: currentText, historyFirst: firstText.split('\n')[0] }
        if (currentText !== `v${LIVE}`) problems.push(`System current shows "${currentText}"`)
        await current.scrollIntoViewIfNeeded()
        const file = `system-${lang}-${width}.png`
        await page.screenshot({ path: path.join(OUT, file) })
        shots.push(file)
        if (!firstText.includes(LIVE)) problems.push(`first history row is "${firstText.slice(0, 60)}"`)
      }

      results.push({ name, state, lang, width, shown, expected: `Arch Bay ${expect}`, system, shots, problems })
      if (problems.length) failed++
      console.log(`${problems.length ? 'FAIL' : 'ok  '} ${name}  ${shown}${system ? `  | System ${system.current}, history[0] ${system.historyFirst}` : ''}`)
      for (const p of problems) console.log('       ' + p)
      await context.close()
    }
  }
}

await browser.close()
await server.stop()
await fs.writeFile(path.join(OUT, 'report.json'),
  JSON.stringify({ build_version: BUILD, mocked_live_version: LIVE, passed: results.length - failed, total: results.length, results }, null, 2) + '\n')
console.log(`\n${results.length - failed}/${results.length} passed; build version ${BUILD}; output in ${OUT}`)
process.exit(failed ? 1 : 0)
