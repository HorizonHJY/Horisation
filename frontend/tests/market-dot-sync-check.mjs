// Cross-device Market badge regression: mocked API + shared fake socket harness.
// PLAYWRIGHT_MODULE=... CHROME_PATH=... node tests/market-dot-sync-check.mjs
import assert from 'node:assert/strict'
import { mkdirSync, writeFileSync } from 'node:fs'
import path from 'node:path'
import {
  FRONTEND, VIEWPORTS, collectErrors, ensureServer, json, launchBrowser,
  loadPlaywright, mockApi, quietInit,
} from './smoke-lib.mjs'

const evidence = path.resolve(FRONTEND, '../Doc/fix-shots/20261220-market-seen-sync')
mkdirSync(evidence, { recursive: true })
const { chromium } = await loadPlaywright()
const server = await ensureServer()
const browser = await launchBrowser(chromium)
const results = []

try {
  for (const [width, viewport] of Object.entries(VIEWPORTS)) {
    for (const theme of ['light', 'dark']) {
      const context = await browser.newContext({ viewport })
      const errors = []
      const requests = { snapshots: [], seen: [] }
      let count = 2
      await mockApi(context)
      await context.route('**/api/market/new-count*', route => {
        requests.snapshots.push(route.request().url())
        return json({ ok: true, count, seen_at: '2026-12-20T12:00:00' })(route)
      })
      await context.route('**/api/market/seen', route => {
        requests.seen.push(route.request().method())
        count = 0
        return json({ ok: true, count: 0, seen_at: '2026-12-20T12:01:00' })(route)
      })
      const page = await context.newPage()
      page.setDefaultTimeout(10_000)
      const errs = collectErrors(page)
      await quietInit(page)
      await page.addInitScript(theme => {
        localStorage.setItem('theme', theme)
        localStorage.setItem('archbay.market.seen', '1970-01-01T00:00:00Z')
      }, theme)
      const marketLink = page.locator('.nav-item[href="/market"]')
      const badge = marketLink.locator('.badge')
      const receive = (event, payload = {}) => page.evaluate(
        ({ event, payload }) => window.__hzFakeSocket.receive(event, payload), { event, payload },
      )
      const openSidebar = async () => {
        if (await page.locator('.sidebar').getAttribute('inert') !== null) {
          await page.locator('.hamburger-btn').click()
        }
        await page.waitForFunction(() => {
          const sidebar = document.querySelector('.sidebar')
          const rect = sidebar.getBoundingClientRect()
          return !sidebar.hasAttribute('inert') && rect.left >= 0 && rect.right <= innerWidth
        })
        await marketLink.waitFor({ state: 'visible' })
      }
      try {
        await page.goto(server.base + '/feedback', { waitUntil: 'networkidle' })
        await openSidebar()
        await page.waitForFunction(() => document.querySelector('.nav-item[href="/market"] .badge')?.textContent === '2')
        assert.equal(await badge.isVisible(), true, 'badge visible at this viewport')
        assert.equal(await page.evaluate(() => localStorage.getItem('archbay.market.seen')), null)
        assert.ok(requests.snapshots.length > 0)
        assert.ok(requests.snapshots.every(url => !new URL(url).search), 'no client since query')
        const contrast = await badge.evaluate(el => {
          const style = getComputedStyle(el)
          const luminance = color => {
            const channels = color.match(/[\d.]+/g).slice(0, 3).map(Number).map(v => {
              v /= 255
              return v <= 0.04045 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4
            })
            return channels[0] * 0.2126 + channels[1] * 0.7152 + channels[2] * 0.0722
          }
          const a = luminance(style.color), b = luminance(style.backgroundColor)
          return (Math.max(a, b) + 0.05) / (Math.min(a, b) + 0.05)
        })
        assert.ok(contrast >= 4.5, `badge contrast ${contrast}`)
        await page.screenshot({ path: path.join(evidence, `badge-${width}-${theme}.png`), fullPage: true })
        await receive('market_seen', { seen_at: '2026-12-20T12:01:00' })
        await badge.waitFor({ state: 'detached' })
        assert.equal(requests.seen.length, 0, 'remote clearing must not POST back')

        // Reconnect repairs an offline device from the server's watermark.
        const snapshotsBefore = requests.snapshots.length
        count = 3
        await receive('connect')
        await page.waitForFunction(() => document.querySelector('.nav-item[href="/market"] .badge')?.textContent === '3')
        assert.ok(requests.snapshots.length > snapshotsBefore)
        await Promise.all([
          page.waitForResponse(response => response.url().endsWith('/api/market/seen') && response.request().method() === 'POST'),
          marketLink.click(),
        ])
        await page.waitForURL('**/market')
        await page.waitForFunction(() => document.querySelector('.market-page') || location.pathname === '/market')
        assert.ok(requests.seen.length > 0, 'entry posts seen')
        await openSidebar()
        await badge.waitFor({ state: 'detached' })
        const seenBefore = requests.seen.length
        await Promise.all([
          page.waitForResponse(response => response.url().endsWith('/api/market/seen') && response.request().method() === 'POST'),
          receive('market_listing_new', { id: 'new-listing', seller: 'mia' }),
        ])
        assert.equal(requests.seen.length, seenBefore + 1, 'new listing on Market posts once')
        assert.equal(await badge.count(), 0, 'new listing on Market never raises badge')
        const afterOther = requests.seen.length
        await receive('market_listing_new', { id: 'own', seller: 'horizon' })
        assert.equal(requests.seen.length, afterOther, 'own listing stays excluded')
        assert.ok((await page.locator('#root').innerText()).trim().length > 0)
        await page.screenshot({ path: path.join(evidence, `market-${width}-${theme}.png`), fullPage: true })
        errors.push(...errs.pageerrors, ...errs.consoleErrors, ...errs.resourceErrors)
        assert.deepEqual(errors, [], 'zero pageerror and console errors')
        results.push({ width, theme, result: 'PASS', contrast, snapshots: requests.snapshots.length, seenPosts: requests.seen.length })
      } catch (error) {
        results.push({ width, theme, result: 'FAIL', error: error.stack, browserErrors: errs })
      } finally {
        await context.close()
      }
    }
  }
} finally {
  await browser.close()
  await server.stop()
}
writeFileSync(path.join(evidence, 'report.json'), JSON.stringify(results, null, 2) + '\n')
console.table(results.map(({ width, theme, result, contrast, error }) => ({ width, theme, result, contrast, error })))
if (results.some(row => row.result !== 'PASS')) process.exitCode = 1
