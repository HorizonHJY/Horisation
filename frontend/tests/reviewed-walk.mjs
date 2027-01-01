// Temporary: two accounts on a real local site sell, review and review back in the chat.
import assert from 'node:assert/strict'
import fs from 'node:fs/promises'
import path from 'node:path'
import { launchBrowser, loadPlaywright, sleep } from './smoke-lib.mjs'
const base = process.env.TEST_URL, out = process.env.SHOT_DIR
const pairs = JSON.parse(await fs.readFile(process.env.PAIRS, 'utf8'))
await fs.mkdir(out, { recursive: true })
const { chromium } = await loadPlaywright()
const browser = await launchBrowser(chromium)
const problems = []
const runs = [['手机390', 390, 844, 'light', 'seller'], ['手机390', 390, 844, 'dark', 'buyer'], ['电脑1440', 1440, 900, 'light', 'buyer'], ['电脑1440', 1440, 900, 'dark', 'seller']]
for (const [i, [name, width, height, theme, firstRole]] of runs.entries()) {
  const phone = width < 768, pair = pairs[i], zh = theme === 'dark' ? '深色' : '浅色'
  const open = async (role) => {
    const me = pair[role], other = pair[role === 'seller' ? 'buyer' : 'seller']
    const context = await browser.newContext({ viewport: { width, height }, deviceScaleFactor: 2, isMobile: phone, hasTouch: phone, serviceWorkers: 'block' })
    await context.addInitScript(th => { localStorage.setItem('archbay.lang', 'zh'); localStorage.setItem('archbay.theme', th); localStorage.setItem('archbay.push_prompt.snoozed_until', String(Date.now() + 864e5)) }, theme)
    assert.equal((await context.request.post(`${base}/api/auth/login`, { data: { username: me, password: 'local-test-only-1' } })).status(), 200)
    await context.request.put(`${base}/api/auth/accept-terms`)
    await context.request.patch(`${base}/api/auth/me/settings`, { data: { lang: 'zh', theme } })
    const page = await context.newPage()
    page.setDefaultTimeout(15000)
    page.on('pageerror', e => problems.push(`${name} ${theme} ${role}: ${e.message}`))
    page.on('console', m => { if (m.type() === 'error' && !/Failed to load resource|WebSocket/.test(m.text())) problems.push(`${name} ${role}: ${m.text().slice(0, 200)}`) })
    await page.goto(`${base}/friends?with=${other}`)
    await page.locator('.fr-msgs .fr-msg').first().waitFor()
    const press = l => phone ? l.tap() : l.click()
    return { role, other, zh: role === 'seller' ? '卖家' : '买家', page, context, press,
      card: text => page.locator('.fr-msgs .fr-reserved-card', { hasText: text }),
      button: page.locator('.fr-reserved-card + .fr-interest-actions button'),
      shot: async n => { await sleep(500); await page.screenshot({ path: path.join(out, `${name}-${zh}-${n}.png`) }) },
      submit: async () => { await press(page.locator('.mk-review button[type=submit]')); await page.locator('.modal').waitFor({ state: 'detached' }) } }
  }
  const sides = { seller: await open('seller'), buyer: await open('buyer') }
  const first = sides[firstRole], second = sides[firstRole === 'seller' ? 'buyer' : 'seller']
  const sold = await (await sides.seller.context.request.post(`${base}/api/market/listings/${pair.listing}/sold`, { data: { buyer: pair.buyer } })).json()
  for (const s of [first, second]) await s.page.locator('.fr-deal .btn-primary').waitFor()
  await first.press(first.page.locator('.fr-deal .btn-primary'))          // the bar
  await first.submit()
  await first.card('你已评价对方').waitFor()
  await second.card('对方已评价你').waitFor()                                // live, no reload
  await second.button.waitFor()
  assert.equal(await first.button.count(), 0, 'the one who reviewed is asked again')
  const again = await first.context.request.post(`${base}/api/market/deals/${sold.deal.id}/review`, { data: { rating: 1 } })
  assert.equal(again.status(), 409)
  await first.shot(`1-${first.zh}评价后-${first.zh}看到`)
  await second.shot(`2-${first.zh}评价后-${second.zh}看到`)
  await second.press(second.button)                                        // the card
  await second.page.locator('.mk-review').waitFor()
  await second.shot(`3-${second.zh}点卡片回评`)
  await second.submit()
  for (const s of [second, first]) await s.card('双方都已评价').waitFor()
  assert.equal(await second.button.count(), 0, 'the old card still asks')
  await second.shot(`4-双方都评价后-${second.zh}看到`)
  await first.shot(`5-双方都评价后-${first.zh}看到`)
  for (const s of [first, second]) {
    await s.page.goto(`${base}/friends?with=${s.other}`)
    await s.card('双方都已评价').waitFor()
    await sleep(500)
    assert.equal(await s.button.count(), 0, 'a button is back after a reload')
    assert.equal(await s.card('评价').count(), 2, 'not exactly two review cards')
    assert.ok(await s.page.evaluate(() => document.documentElement.scrollWidth <= innerWidth + 1), 'the page scrolls sideways')
    await s.context.close()
  }
  console.log(`::notice::${name} ${theme}: ${firstRole} first, ok`)
}
await browser.close()
assert.deepEqual(problems, [])
