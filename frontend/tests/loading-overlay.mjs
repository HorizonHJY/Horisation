// Run against Vite: PLAYWRIGHT_MODULE=/absolute/path/to/playwright/index.mjs node tests/loading-overlay.mjs
import assert from 'node:assert/strict'
import { mkdir } from 'node:fs/promises'
const { chromium } = await import(process.env.PLAYWRIGHT_MODULE || 'playwright')
const browser = await chromium.launch({ headless: true, ...(process.env.CHROME_PATH ? { executablePath: process.env.CHROME_PATH } : {}) })
const base = process.env.TEST_URL || 'http://127.0.0.1:5181'
const shots = process.env.SHOT_DIR || '/tmp/hz-loading-shots'
await mkdir(shots, { recursive: true })
const page = await browser.newPage()
const errors = []
page.on('pageerror', error => errors.push(error.message))
const count = () => page.locator('.loading-overlay').count()
const idle = async () => {
  await page.waitForFunction(() => !document.body.hasAttribute('aria-busy'))
  assert.equal(await count(), 0)
  assert.equal(await page.locator('.loading-provider').evaluate(el => el.inert), false)
  assert.equal(await page.evaluate(() => document.body.style.position), '')
}
try {
  await page.goto(`${base}/tests/loading-overlay.html`)
  await page.waitForFunction(() => window.loadingTest)
  await page.clock.install()
  await page.clock.pauseAt(new Date())
  // Fast success and rejection both release without flashing.
  assert.equal(await page.evaluate(() => window.loadingTest.withLoading(Promise.resolve(42))), 42)
  await idle()
  assert.equal(await page.evaluate(() => window.loadingTest.withLoading(Promise.reject(new Error('expected'))).catch(e => e.message)), 'expected')
  await page.clock.runFor(200)
  await idle()

  // Inert immediately, but avoid scroll-layout changes until the mask appears.
  await page.getByRole('button', { name: 'Save', exact: true }).click({ force: true })
  assert.equal(await count(), 0)
  assert.equal(await page.locator('.loading-provider').evaluate(el => el.inert), true)
  assert.equal(await page.evaluate(() => document.body.style.position), '')
  await page.mouse.click(30, 100)
  await page.keyboard.press('Enter')
  assert.equal(await page.evaluate(() => window.submits), 1)
  await page.clock.runFor(149)
  assert.equal(await count(), 0)
  await page.clock.runFor(1)
  assert.equal(await count(), 1)
  assert.equal(await page.locator('.loading-overlay__card').evaluate(el => el === document.activeElement), true)
  await page.evaluate(() => window.loadingTest.hide())
  await page.clock.runFor(499)
  assert.equal(await count(), 1)
  await page.clock.runFor(1)
  await idle()

  // Independent promises can settle out of order, including rejection.
  await page.evaluate(() => {
    window.first = window.loadingTest.withLoading(new Promise(resolve => { window.resolveFirst = resolve }), { label: 'First' })
    window.second = window.loadingTest.withLoading(new Promise((_, reject) => { window.rejectSecond = reject }), { label: 'Second' }).catch(e => e.message)
  })
  await page.clock.runFor(150)
  await page.evaluate(() => window.rejectSecond(new Error('expected concurrent rejection')))
  assert.equal(await page.evaluate(() => window.second), 'expected concurrent rejection')
  await page.clock.runFor(600)
  assert.equal(await count(), 1)
  assert.equal(await page.getByRole('status').innerText(), 'First')
  await page.evaluate(() => window.resolveFirst('done'))
  assert.equal(await page.evaluate(() => window.first), 'done')
  await idle()

  // Per-call timing and a new task during the minimum-visibility tail.
  await page.evaluate(() => window.loadingTest.show('Override', { delayMs: 20, minMs: 80 }))
  await page.clock.runFor(20)
  await page.evaluate(() => window.loadingTest.hide())
  await page.clock.runFor(40)
  await page.evaluate(() => window.loadingTest.show('Next', { minMs: 100 }))
  await page.clock.runFor(40)
  assert.equal(await count(), 1)
  await page.evaluate(() => window.loadingTest.hide())
  await page.clock.runFor(60)
  await idle()

  // A finished fast task must not shorten another call's custom delay.
  await page.evaluate(() => {
    window.shortDelay = window.loadingTest.show('Fast', { delayMs: 10 })
    window.longDelay = window.loadingTest.show('Slow', { delayMs: 200, minMs: 0 })
    window.loadingTest.hide(window.shortDelay)
  })
  await page.clock.runFor(199)
  assert.equal(await count(), 0)
  await page.clock.runFor(1)
  assert.equal(await count(), 1)
  await page.evaluate(() => window.loadingTest.hide(window.longDelay))
  await idle()

  // Nested modal locks survive either unmount order and restore scroll.
  for (const modalFirst of [true, false]) {
    await page.evaluate(() => { window.scrollTo(0, 200); window.loadingTest.setModal(true) })
    await page.waitForFunction(() => document.body.style.position === 'fixed')
    await page.evaluate(() => window.loadingTest.show('Nested', { delayMs: 0, minMs: 0 }))
    await page.clock.runFor(1)
    if (modalFirst) await page.evaluate(() => window.loadingTest.setModal(false))
    else await page.evaluate(() => window.loadingTest.hide())
    assert.equal(await page.evaluate(() => document.body.style.position), 'fixed')
    if (modalFirst) await page.evaluate(() => window.loadingTest.hide())
    else await page.evaluate(() => window.loadingTest.setModal(false))
    await idle()
    assert.equal(await page.evaluate(() => window.scrollY), 200)
  }

  await page.clock.resume()
  await page.goto(`${base}/tests/loading-overlay.html?custom`)
  await page.waitForFunction(() => window.loadingTest)
  await page.evaluate(() => window.loadingTest.show('Custom', { delayMs: 0, minMs: 0 }))
  await page.getByTestId('custom-animation').waitFor()
  await page.emulateMedia({ reducedMotion: 'reduce' })
  await page.locator('.loading-overlay__dots').waitFor()
  assert.equal(await page.getByTestId('custom-animation').count(), 0)
  await page.keyboard.press('Escape')
  assert.equal(await count(), 1)
  await page.evaluate(() => window.loadingTest.hide())
  await idle()
  await page.emulateMedia({ reducedMotion: 'no-preference' })
  await page.evaluate(() => window.loadingTest.show('Unmount', { delayMs: 0 }))
  await page.locator('.loading-overlay').waitFor()
  await page.evaluate(() => window.unmountLoadingTest())
  assert.equal(await count(), 0)
  assert.equal(await page.locator('body').getAttribute('aria-busy'), null)
  assert.equal(await page.evaluate(() => document.body.style.position), '')

  // Exercise the real App/provider/Profile write flow with local mocked APIs.
  for (const width of [390, 1440]) for (const theme of ['light', 'dark']) {
    const p = await browser.newPage({ viewport: { width, height: 900 } })
    p.on('pageerror', error => errors.push(error.message))
    await p.addInitScript(t => localStorage.setItem('theme', t), theme)
    let writes = 0
    let finishWrite
    await p.route('**/socket.io/**', route => route.abort())
    await p.route('**/api/**', async route => {
      const path = new URL(route.request().url()).pathname
      let body = { ok: true, friends: [], items: [], deals: [], categories: [], count: 0, contact_visibility: 'private', allowed: [] }
      if (path === '/api/auth/check-session') body = { ok: true, logged_in: true, user: { username: 'tester', display_name: 'Overlay tester', role: 'horizon', role_info: { permissions: ['admin'] } } }
      if (path === '/api/auth/profile' && route.request().method() === 'PUT') {
        writes++
        await new Promise(resolve => { finishWrite = resolve })
      }
      await route.fulfill({ json: body })
    })
    await p.goto(`${base}/profile`)
    const save = p.getByRole('button', { name: 'Save Changes', exact: true })
    await save.waitFor()
    assert.equal(await p.locator('.loading-overlay').count(), 0)
    await save.scrollIntoViewIfNeeded()
    const saveBounds = await save.boundingBox()
    await save.click()
    await p.locator('.loading-overlay').waitFor()
    assert.equal(writes, 1)
    assert.equal(await p.locator('.loading-provider').evaluate(el => el.inert), true)
    assert.equal(await p.locator('body').getAttribute('aria-busy'), 'true')
    const bounds = await p.locator('.loading-overlay__card').boundingBox()
    assert(Math.abs(bounds.x + bounds.width / 2 - width / 2) < 1)
    assert(Math.abs(bounds.y + bounds.height / 2 - 450) < 1)
    const colors = await p.locator('.loading-overlay__card').evaluate(el => {
      const s = getComputedStyle(el); return { color: s.color, background: s.backgroundColor }
    })
    const luminance = color => {
      const values = color.match(/\d+/g).slice(0, 3).map(Number).map(v => v / 255).map(v => v <= .04045 ? v / 12.92 : ((v + .055) / 1.055) ** 2.4)
      return .2126 * values[0] + .7152 * values[1] + .0722 * values[2]
    }
    const l1 = luminance(colors.color), l2 = luminance(colors.background)
    const contrast = (Math.max(l1, l2) + .05) / (Math.min(l1, l2) + .05)
    assert(contrast >= 4.5)
    await p.screenshot({ path: `${shots}/profile-${width}-${theme}.png` })
    await p.mouse.click(saveBounds.x + saveBounds.width / 2, saveBounds.y + saveBounds.height / 2)
    await p.keyboard.press('Tab')
    await p.keyboard.press('Enter')
    await p.keyboard.press('Escape')
    await p.mouse.wheel(0, 500)
    assert.equal(writes, 1)
    assert.equal(await p.locator('.loading-overlay').count(), 1)
    assert.equal(await p.evaluate(() => document.body.style.position), 'fixed')
    finishWrite()
    await p.locator('.loading-overlay').waitFor({ state: 'detached' })
    assert.equal(await p.locator('.loading-provider').evaluate(el => el.inert), false)
    assert.equal(await p.locator('body').getAttribute('aria-busy'), null)
    console.log(JSON.stringify({ width, theme, centered: true, writes, contrast: +contrast.toFixed(2), colors }))
    await p.close()
  }
  assert.deepEqual(errors, [])
  console.log('PASS: delay/minimum, overrides, concurrency, rejection, interaction lock, nested scroll restoration, reduced motion, custom animation, and real Profile saves at 390/1440 in both themes.')
} finally {
  await browser.close()
}
