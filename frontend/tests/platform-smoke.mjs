// Browser regression for native platform gates, with real rendering/effects.
// Uses the same isolated Vite + Playwright setup as test:routes.
import assert from 'node:assert/strict'
import { mkdirSync } from 'node:fs'
import {
  VIEWPORTS, collectErrors, ensureServer, launchBrowser, loadPlaywright,
  mockApi, quietInit, json,
} from './smoke-lib.mjs'

const { chromium } = await loadPlaywright()
const server = await ensureServer()
const browser = await launchBrowser(chromium)
const screenshots = process.env.SMOKE_SCREENSHOTS
if (screenshots) mkdirSync(screenshots, { recursive: true })
try {
  for (const native of [false, true]) {
    for (const [width, viewport] of Object.entries(VIEWPORTS)) {
      const context = await browser.newContext({ viewport })
      try {
        await mockApi(context)
        await context.route('**/api/push/public-key', json({ ok: true, public_key: 'AQID' }))
        const page = await context.newPage()
        page.setDefaultTimeout(10_000)
        const errors = collectErrors(page)
        await quietInit(page)
        await page.addInitScript((isNative) => {
          if (isNative) window.Capacitor = { isNativePlatform: () => true }
          localStorage.removeItem('archbay.push_prompt.snoozed_until')
          window.pushCalls = { register: 0, ready: 0, permission: 0, subscribe: 0 }
          let subscription = null
          const registration = {
            pushManager: {
              getSubscription: async () => subscription,
              subscribe: async () => {
                window.pushCalls.subscribe++
                subscription = { toJSON: () => ({ endpoint: 'https://push.test/subscription' }) }
                return subscription
              },
            },
          }
          Object.defineProperty(navigator, 'serviceWorker', { configurable: true, value: {
            register: async () => { window.pushCalls.register++; return registration },
            get ready() { window.pushCalls.ready++; return Promise.resolve(registration) },
          } })
          window.PushManager = function () {}
          window.Notification = {
            permission: 'default',
            requestPermission: async () => { window.pushCalls.permission++; return 'granted' },
          }
        }, native)
        await page.goto(server.base + '/home', { waitUntil: 'networkidle' })
        assert.ok(await page.locator('#root').innerText())
        assert.equal(await page.locator('.sidebar a[href^="/admin"], .dock a[href^="/admin"]').count(), 0)
        if (native) {
          assert.equal(await page.locator('.push-prompt').count(), 0)
          for (const route of ['/admin', '/admin/system', '/admin/not-a-page']) {
            await page.goto(server.base + route, { waitUntil: 'networkidle' })
            assert.equal(new URL(page.url()).pathname, '/home')
          }
        } else {
          await page.locator('.push-prompt').waitFor({ state: 'visible' })
          // Real enable flow, with the platform APIs mocked rather than a
          // system permission dialog. The native shell must never reach it.
          await page.getByRole('button', { name: 'Enable', exact: true }).click()
          await page.locator('.push-prompt').waitFor({ state: 'detached' })
          assert.equal(await page.evaluate(() => window.pushCalls.permission), 1)
          assert.equal(await page.evaluate(() => window.pushCalls.subscribe), 1)
          for (const route of ['/admin', '/admin/system']) {
            await page.locator('.topbar-user').click()
            await page.waitForURL('**/profile')
            await page.locator('[data-tab="Admin"]').click()
            assert.equal(await page.locator('.settings-links a[href^="/admin"]').count(), 2)
            await page.locator(`.settings-links a[href="${route}"]`).click()
            await page.waitForURL('**' + route)
            assert.equal(await page.locator(viewport.width < 768 ? '.dock-menu__row[aria-current][href="/profile"]' : '.sidebar-footer .nav-item.active').count(), 1)
            await page.goBack()
            await page.locator('.settings-links').waitFor()
          }
        }
        await page.goto(server.base + '/profile#contact', { waitUntil: 'networkidle' })
        assert.ok(await page.locator('[data-tab="Contact"] input').isChecked())
        await page.locator('.radio-inputs .radio').nth(2).click()
        assert.equal(await page.locator('#enable-notifications').count(), native ? 0 : 1)
        assert.equal(await page.locator('[data-tab="Admin"]').count(), native ? 0 : 1)
        assert.equal(await page.locator('.page-shell a[href="/u/horizon"]').count(), 1)
        if (native) {
          assert.deepEqual(await page.evaluate(() => window.pushCalls), { register: 0, ready: 0, permission: 0, subscribe: 0 })
        }
        if (screenshots) await page.screenshot({ path: `${screenshots}/${native ? 'native' : 'browser'}-${width}.png`, fullPage: true })
        // One Log Out, on every tab, and it lands on the sign-in page.
        await page.getByRole('button', { name: 'Log Out' }).click()
        await page.waitForURL('**/login')
        assert.equal(new URL(page.url()).search, '')
        assert.deepEqual(errors.pageerrors, [])
        assert.deepEqual(errors.consoleErrors, [])
        console.log(`PASS ${native ? 'native' : 'browser'} ${width}: admin routes/nav, push UI/effects, nonempty DOM, no JS errors`)
      } finally { await context.close() }
    }
  }
} finally {
  await browser.close()
  await server.stop()
}
