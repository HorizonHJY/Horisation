// Task board, two kinds of post: mocked API, en/zh at 390/1440.
// Pass = requests and offers carry their own label, the kind filter combines
// with category and search, posting an offer sends kind:'offer' (and a request
// sends kind:'request'), Message opens /friends with the poster and a draft,
// your own post has no Message, an offer closes and reopens, a request keeps
// its old buttons, and a guest gets the sign-up prompt instead of a crash.
//
//   PLAYWRIGHT_MODULE=… CHROME_PATH=… node tests/tasks-kind-check.mjs
//
// Screenshots go to Doc/fix-shots/2026-12-24-tasks-offer-help/.
import assert from 'node:assert/strict'
import { mkdirSync } from 'node:fs'
import path from 'node:path'
import en from '../src/i18n/en.js'
import zh from '../src/i18n/zh.js'
import {
  ME, REPO, VIEWPORTS, collectErrors, ensureServer, json, launchBrowser,
  loadPlaywright, mockApi, quietInit, sleep,
} from './smoke-lib.mjs'
import { TASKS } from './tasks-fixtures.mjs'

const SHOTS = path.resolve(REPO, 'Doc/fix-shots/2026-12-24-tasks-offer-help')
mkdirSync(SHOTS, { recursive: true })

const { chromium } = await loadPlaywright()
const server = await ensureServer()
const browser = await launchBrowser(chromium)

/** The task routes over an in-memory copy of the rows. */
async function mockTasks(context, posts, actions) {
  let rows = TASKS.map(r => ({ ...r }))
  await context.route('**/api/market/tasks/**', async route => {
    const method = route.request().method()
    const rest = new URL(route.request().url()).pathname.split('/api/market/tasks/')[1]
    if (method === 'POST' && rest === '') {
      const body = route.request().postDataJSON()
      posts.push(body)
      const task = { ...TASKS[0], ...body, id: `new-${posts.length}`, poster_username: ME, poster_display: 'Horizon' }
      rows = [task, ...rows]
      return json({ ok: true, task }, 201)(route)
    }
    if (method === 'POST') {
      actions.push(rest)
      await sleep(150)
      const [id, action] = rest.split('/')
      rows = rows.map(r => (r.id === id ? { ...r, status: action === 'close' ? 'closed' : 'open' } : r))
      return json({ ok: true })(route)
    }
    return json({ ok: true, tasks: rest === 'my' ? rows.filter(r => r.poster_username === ME) : rows.filter(r => r.status === 'open') })(route)
  })
}

const noOverflow = page => page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)

try {
  for (const width of [390, 1440]) {
    for (const [lang, dict] of Object.entries({ en, zh })) {
      const T = dict.tasks
      const shot = async (page, name) => {
        await page.waitForTimeout(400)  // let the pill and tab colours settle
        await page.screenshot({ path: path.join(SHOTS, `after-${name}-${lang}-${width}.png`), fullPage: true })
      }
      const posts = [], actions = []
      const context = await browser.newContext({ viewport: VIEWPORTS[width] })
      await mockApi(context)
      await mockTasks(context, posts, actions)
      const page = await context.newPage()
      const errors = collectErrors(page)
      await quietInit(page, lang)
      await page.goto(server.base + '/tasks', { waitUntil: 'networkidle' })

      const cards = page.locator('.market-card')
      const card = title => cards.filter({ hasText: title })
      const tab = name => page.locator('.radio-inputs .radio').filter({ hasText: name }).click()
      const kinds = page.getByRole('group', { name: T.filter.kind, exact: true })
      const pill = name => kinds.getByRole('button', { name, exact: true })
      const settle = n => page.waitForFunction(k => document.querySelectorAll('.market-card').length === k, n)

      // ── Both kinds, each with its own words ─────────────────────────────
      await settle(6)
      for (const r of TASKS.filter(r => r.status === 'open')) {
        assert.equal(await card(r.title).locator('[data-task-kind]').innerText(), T.kind[r.kind])
      }
      assert.ok((await card('Costco or Walmart').innerText()).includes(T.card.freeNegotiable), 'a 0 fee is not $0')
      const collisions = () => cards.evaluateAll(els => els.filter(el => {
        const [a, b] = [...el.children].slice(0, 2).map(x => x.getBoundingClientRect())
        return a.right > b.left
      }).length)
      assert.equal(await collisions(), 0, 'kind and status labels overlap')
      assert.ok(await noOverflow(page), 'page overflow')
      await shot(page, 'list')

      // ── Filter: three states, combined with category and search ─────────
      assert.equal(await pill(T.filter.all).getAttribute('aria-pressed'), 'true')
      await pill(T.kind.offer).click()
      await settle(3)
      assert.deepEqual([...new Set(await cards.locator('[data-task-kind]').allInnerTexts())], [T.kind.offer])
      await shot(page, 'filter-offer')
      const grocery = page.locator('button[aria-pressed]').filter({ hasText: T.category.grocery })
      await grocery.click()
      await settle(1)
      await page.locator('#tasks-search').fill('no such thing')
      await page.getByRole('button', { name: T.empty.clearFilters }).click()
      await settle(6)
      await pill(T.kind.request).click()
      await settle(3)
      assert.deepEqual([...new Set(await cards.locator('[data-task-kind]').allInnerTexts())], [T.kind.request])
      await pill(T.filter.all).click()
      await settle(6)

      // ── Own posts: no Message; a request keeps Start ────────────────────
      const message = c => c.getByRole('button', { name: new RegExp(`^${T.card.message}`) })
      assert.equal(await message(card('周末帮忙搬家')).count(), 0)
      assert.equal(await message(card('Set up a home router')).count(), 0)
      assert.equal(await message(cards).count(), 4)
      assert.equal(await card('Set up a home router').getByRole('button', { name: T.card.start }).count(), 1)
      assert.equal(await card('周末帮忙搬家').getByRole('button', { name: T.card.start }).count(), 0)

      // ── Close, then reopen from My Tasks ────────────────────────────────
      await card('周末帮忙搬家').getByRole('button', { name: T.card.closeOffer, exact: true }).dblclick()
      await settle(5)
      await tab(T.tabs.mine)
      await settle(3)
      assert.equal(await collisions(), 0, 'kind and status labels overlap in My Tasks')
      const mine = card('周末帮忙搬家')
      assert.ok((await mine.innerText()).includes(T.status.closed))
      await page.locator('.app-toast').waitFor({ state: 'detached' })
      await shot(page, 'mine-closed')
      await mine.getByRole('button', { name: T.card.reopenOffer, exact: true }).click()
      await mine.getByText(T.status.available, { exact: true }).waitFor()
      assert.deepEqual(actions, ['t5/close', 't5/reopen'])

      // An offer edits as a fee, not a bounty.
      await mine.getByRole('button', { name: T.card.editAria.replace('{title}', '周末帮忙搬家') }).click()
      const dialog = page.locator('.modal-content')
      assert.ok((await dialog.innerText()).includes(T.form.fee))
      assert.ok(!(await dialog.innerText()).includes(T.form.bounty))
      await dialog.getByRole('button', { name: dict.common.cancel, exact: true }).click()

      // ── Post an offer; a blank fee is sent as 0 without a confirm ───────
      page.on('dialog', d => { errors.pageerrors.push('unexpected dialog: ' + d.message()); d.dismiss() })
      await tab(T.tabs.post)
      const form = page.locator('form')
      const choice = name => form.getByRole('button', { name, exact: true })
      assert.equal(await choice(T.kind.request).getAttribute('aria-pressed'), 'true', 'request is the default')
      assert.ok((await form.innerText()).includes(T.form.bounty))
      await choice(T.kind.offer).click()
      assert.ok(!(await form.innerText()).includes(T.form.bounty))
      assert.ok((await form.innerText()).includes(T.form.fee))
      assert.ok(await noOverflow(page), 'form overflow')
      await page.locator('.app-toast').waitFor({ state: 'detached' })
      await shot(page, 'form-offer')
      await form.getByPlaceholder(T.form.offerTitlePlaceholder).fill('Airport pickup')
      await form.getByPlaceholder(T.form.offerDescPlaceholder).fill('Evenings and weekends')
      await form.getByRole('button', { name: T.create.offerSubmit }).last().click()
      await settle(7)
      await tab(T.tabs.post)
      await form.getByPlaceholder(T.form.titlePlaceholder).fill('Need a ride')
      await form.getByPlaceholder(T.form.descPlaceholder).fill('Friday 6 pm')
      await form.locator('input[type=number]').fill('20')
      await form.getByRole('button', { name: T.create.submit }).click()
      await settle(8)
      assert.deepEqual(posts.map(p => [p.kind, p.title, p.bounty]),
        [['offer', 'Airport pickup', 0], ['request', 'Need a ride', 20]])

      // ── Message opens the poster's conversation with a draft ────────────
      await message(card('接机送机')).click()
      await page.waitForURL('**/friends')
      const draft = T.card.offerOpener.replace('{title}', '接机送机，STL 机场')
      await page.waitForFunction(d => [...document.querySelectorAll('textarea, input')].some(el => el.value === d), draft)
      assert.ok((await page.locator('#root').innerText()).includes('Mia Chen'))
      assert.deepEqual(errors.pageerrors, [])
      assert.deepEqual(errors.consoleErrors, [])
      await context.close()

      // ── Guest: the list renders, Message asks them to sign up ───────────
      const guest = await browser.newContext({ viewport: VIEWPORTS[width], hasTouch: true, isMobile: width === 390 })
      await mockApi(guest, { loggedIn: false })
      await mockTasks(guest, [], [])
      const gp = await guest.newPage()
      const guestErrors = collectErrors(gp)
      await quietInit(gp, lang)
      await gp.addInitScript(() => localStorage.setItem('archbay.guest', '1'))
      await gp.goto(server.base + '/tasks', { waitUntil: 'networkidle' })
      await gp.waitForFunction(() => document.querySelectorAll('.market-card').length === 6)
      assert.equal(await gp.getByRole('dialog').count(), 0, 'browsing must not prompt')
      if (await gp.evaluate(() => matchMedia('(pointer: coarse)').matches)) {
        const low = await gp.locator('.tasks-pill').evaluateAll(els => els.filter(el => el.getBoundingClientRect().height < 44).length)
        assert.equal(low, 0, 'filter buttons under 44px on touch')
      } else assert.equal(width, 1440, 'the phone run must be a coarse pointer')
      await message(gp.locator('.market-card')).first().click()
      await gp.getByRole('dialog').waitFor()
      assert.ok(gp.url().endsWith('/tasks'))
      assert.deepEqual(guestErrors.pageerrors, [])
      await guest.close()
      console.log(`PASS tasks kind ${lang} ${width}`)
    }
  }
} finally {
  await browser.close()
  await server.stop()
}
