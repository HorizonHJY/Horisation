// Announcement acceptance: fake API/socket, real React UI, 390/1440 × en/zh × light/dark.
// PLAYWRIGHT_MODULE=... CHROME_PATH=... SMOKE_PORT=5199 node tests/announcements-ui-check.mjs
import assert from 'node:assert/strict'
import { mkdirSync, writeFileSync } from 'node:fs'
import path from 'node:path'
import en from '../src/i18n/en.js'
import zh from '../src/i18n/zh.js'
import {
  USER as UNIT_USER, REPO, VIEWPORTS, collectErrors, ensureServer, json,
  launchBrowser, loadPlaywright, mockApi, quietInit, sleep,
} from './smoke-lib.mjs'

const evidence = path.join(REPO, 'Doc/fix-shots/20261220-announcements')
mkdirSync(evidence, { recursive: true })
const dictionaries = { en, zh }
const now = Date.now()
const iso = offset => new Date(now + offset).toISOString()
const text = (row, field, lang) => row[`${field}_${lang}`] || row[`${field}_${lang === 'en' ? 'zh' : 'en'}`] || ''
const announcement = (id, extra = {}) => ({
  id, title_en: `Announcement ${id}`, title_zh: `公告 ${id}`,
  body_en: 'Full plain-text announcement.\n<b>not HTML</b> <img src=x onerror="window.__annInjected=true">\n' + 'Detailed instructions remain available in the dialog. '.repeat(9),
  body_zh: '完整的纯文本公告。\n<b>不是 HTML</b> <img src=x onerror="window.__annInjected=true">\n' + '完整说明应显示在详情中。'.repeat(24),
  tone: 'info', link: '/market?cat=books', status: 'active', visible: true,
  created_at: iso(-120000), starts_at: iso(-120000), ends_at: null, unread: true, ...extra,
})
const fixtures = () => [
  announcement('already-read', { created_at: iso(-1000), unread: false }),
  announcement('newest-unread', { created_at: iso(-2000), tone: 'warning',
    title_en: ('Newest unread: ' + 'A long announcement title '.repeat(4)).trim(), title_zh: '最新未读：' + '很长的公告标题'.repeat(15) }),
  announcement('older-unread', { created_at: iso(-3000) }),
  announcement('zh-only', { title_en: '', body_en: '', unread: false, created_at: iso(-4000) }),
  announcement('en-only', { title_zh: '', body_zh: '', unread: false, created_at: iso(-5000) }),
]
async function until(predicate, message) {
  const deadline = Date.now() + 7000
  while (Date.now() < deadline) { if (await predicate()) return; await sleep(25) }
  assert.fail(message)
}
async function contrast(locator) {
  return locator.evaluate(el => {
    const rgba = value => (value.match(/[\d.]+/g) || []).map(Number)
    const blend = (fg, bg) => [0, 1, 2].map(i => fg[i] * (fg[3] ?? 1) + bg[i] * (1 - (fg[3] ?? 1))).concat(1)
    const layers = []
    for (let node = el; node; node = node.parentElement) layers.unshift(rgba(getComputedStyle(node).backgroundColor))
    const bg = layers.reduce((base, layer) => blend(layer, base), [255, 255, 255, 1])
    const fg = blend(rgba(getComputedStyle(el).color), bg)
    const lum = rgb => rgb.slice(0, 3).map(v => { v /= 255; return v <= .04045 ? v / 12.92 : ((v + .055) / 1.055) ** 2.4 }).reduce((n, v, i) => n + v * [.2126, .7152, .0722][i], 0)
    const a = lum(fg), b = lum(bg)
    return (Math.max(a, b) + .05) / (Math.min(a, b) + .05)
  })
}
async function layout(page, banner) {
  assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth + 1), 'no horizontal page overflow')
  if (!banner) return
  const geometry = await banner.evaluate(el => {
    const rect = el.getBoundingClientRect()
    const nodes = [...el.children].filter(n => getComputedStyle(n).display !== 'none')
    return { height: rect.height, left: rect.left, right: rect.right, width: innerWidth,
      lines: nodes.map(n => { const r = n.getBoundingClientRect(); return { top: r.top, bottom: r.bottom, left: r.left, right: r.right } }),
      bodyHidden: getComputedStyle(el.querySelector('.ann-banner-body')).display === 'none' }
  })
  assert.ok(geometry.left >= 0 && geometry.right <= geometry.width + 1, 'banner fits viewport')
  assert.ok(geometry.height <= 58, `one-row banner height ${geometry.height}`)
  assert.ok(Math.max(...geometry.lines.map(n => n.top)) < Math.min(...geometry.lines.map(n => n.bottom)), 'all banner elements share one horizontal row')
  assert.ok(geometry.lines.every(n => n.left >= geometry.left && n.right <= geometry.right + 1), 'banner actions/text stay inside banner')
  if (geometry.width === 390) assert.equal(geometry.bodyHidden, true, 'body hidden on phone')
  return geometry
}
const { chromium } = await loadPlaywright()
const server = await ensureServer()
const browser = await launchBrowser(chromium)
const results = []
async function run(kind, width, lang, theme, task) {
  const label = `${kind}-${width}-${lang}-${theme}`
  const context = await browser.newContext({ viewport: VIEWPORTS[width], colorScheme: theme })
  const result = { label, kind, width, lang, theme, verdict: 'PASS', checks: [], screenshots: [] }
  await mockApi(context, { loggedIn: kind !== 'guest', user: kind === 'system' ? UNIT_USER : {
    ...UNIT_USER, username: 'announcement_reader', display_name: 'Reader', role: 'user', role_info: { permissions: [] },
  } })
  const page = await context.newPage()
  page.setDefaultTimeout(7000)
  const errors = collectErrors(page)
  await quietInit(page, lang)
  await page.addInitScript(value => localStorage.setItem('theme', value), theme)
  const shot = async name => {
    const filename = `${label}-${name}.png`
    await page.screenshot({ path: path.join(evidence, filename), fullPage: true })
    result.screenshots.push(filename)
  }
  const checked = name => result.checks.push(name)
  const receive = (event, payload = {}) => page.evaluate(({ event, payload }) => window.__hzFakeSocket.receive(event, payload), { event, payload })
  try {
    await task({ context, page, result, checked, shot, receive, d: dictionaries[lang] })
    assert.equal(await page.locator('html').getAttribute('data-theme'), theme)
    assert.equal(await page.locator('html').getAttribute('lang'), lang)
    assert.ok((await page.locator('#root').innerText()).trim().length > 0, 'non-empty root')
    await layout(page)
    checked('route DOM smoke: non-empty root, theme/language and no horizontal overflow')
  } catch (error) {
    result.verdict = 'FAIL'; result.error = error.stack
    await shot('failure').catch(() => {})
  } finally {
    result.browserErrors = errors
    if (Object.values(errors).some(items => items.length)) result.verdict = 'FAIL'
    else checked('zero pageerror / console error / resource error')
    await context.close()
  }
  results.push(result)
  writeFileSync(path.join(evidence, 'report.json'), JSON.stringify(report(), null, 2) + '\n')
  console.log(`${label}: ${result.verdict} (${result.checks.length} checkpoints)${result.error ? '\n' + result.error : ''}`)
}
function report() {
  return { generated_at: new Date().toISOString(), harness: 'smoke-lib.mjs + fake-socket-io.js', base: server.base,
    summary: { cases: results.length, passed: results.filter(r => r.verdict === 'PASS').length,
      failed: results.filter(r => r.verdict === 'FAIL').length, checkpoints: results.reduce((n, r) => n + r.checks.length, 0),
      screenshots: results.reduce((n, r) => n + r.screenshots.length, 0) }, results }
}
try {
  for (const width of [390, 1440]) for (const lang of ['en', 'zh']) for (const theme of ['light', 'dark']) {
    await run('member', width, lang, theme, async ({ context, page, result, checked, shot, receive, d }) => {
      let rows = fixtures(), gets = 0, releaseSeen
      const seenPosts = []
      await context.route('**/api/announcements', route => {
        assert.equal(route.request().method(), 'GET')
        gets++
        return json({ ok: true, announcements: rows, seen_at: iso(-10000) })(route)
      })
      await context.route('**/api/announcements/seen', async route => {
        seenPosts.push(route.request().method())
        rows = rows.map(row => ({ ...row, unread: false }))
        await new Promise(resolve => { releaseSeen = resolve })
        return json({ ok: true, seen_at: iso(1000) })(route)
      })
      await page.goto(server.base + '/home', { waitUntil: 'networkidle' })
      const banner = page.getByTestId('announcement-banner'), card = page.getByTestId('announcements-card')
      await banner.waitFor()
      await card.waitFor()
      assert.equal(await card.locator('details').count(), rows.length)
      assert.equal(await card.locator('.ann-unread').count(), 2)
      assert.equal(await banner.locator('.ann-banner-title').innerText(), text(rows[1], 'title', lang))
      checked('newest unread wins over newer already-read row; Home lists all active rows and dots')
      for (const id of ['zh-only', 'en-only']) {
        const row = rows.find(row => row.id === id)
        const detail = card.locator('details').filter({ has: page.locator('summary .ann-text', { hasText: text(row, 'title', lang) }) })
        await detail.locator('summary').click()
        assert.equal(await detail.locator('p').innerText(), text(row, 'body', lang))
      }
      assert.equal(seenPosts.length, 0)
      checked('bilingual fallback in both directions; opening Home details never marks seen')
      result.contrast = {}
      result.geometry = {}
      for (const tone of ['info', 'warning']) {
        rows = rows.map(row => row.id === 'newest-unread' ? { ...row, tone } : row)
        const previous = gets
        await receive('announcement_new', { id: 'newest-unread' })
        await until(() => gets > previous, 'announcement_new refetches')
        await page.locator(`.ann-banner--${tone}`).waitFor()
        const row = rows[1]
        assert.equal(await banner.locator('.ann-banner-title').innerText(), text(row, 'title', lang))
        result.geometry[tone] = await layout(page, banner)
        result.contrast[tone] = {}
        for (const selector of ['.ann-banner-title', '.ann-banner-body', 'button:first-of-type', 'button:last-of-type']) {
          const item = banner.locator(selector)
          if (!(await item.isVisible())) continue
          const ratio = await contrast(item)
          result.contrast[tone][selector] = ratio
          assert.ok(ratio >= 4.5, `${tone} ${selector} contrast ${ratio}`)
        }
        await shot(`${tone}-banner`)
        await banner.getByRole('button', { name: d.announcements.more, exact: true }).click()
        const dialog = page.getByRole('dialog')
        await dialog.waitFor()
        assert.equal(await dialog.locator('.modal-body').innerText(), text(row, 'body', lang))
        assert.equal(await dialog.locator('.modal-title').innerText(), text(row, 'title', lang))
        assert.equal(await dialog.getByRole('link', { name: d.announcements.openLink }).getAttribute('href'), row.link)
        assert.equal(await dialog.locator('.modal-body b, .modal-body img').count(), 0, 'plain text not interpreted as markup')
        assert.equal(await page.evaluate(() => window.__annInjected), undefined)
        await shot(`${tone}-more`)
        await dialog.getByRole('button', { name: d.common.close, exact: true }).click()
        await dialog.waitFor({ state: 'detached' })
        assert.equal(seenPosts.length, 0)
        checked(`${tone}: localized More, complete plain-text Modal/link, WCAG text/actions >=4.5, one-row/no-overflow`)
      }
      await banner.getByRole('button', { name: d.announcements.dismiss, exact: true }).click()
      await until(() => seenPosts.length === 1 && Boolean(releaseSeen), 'Dismiss POST received')
      await banner.waitFor({ state: 'detached' })
      assert.equal(await card.locator('.ann-unread').count(), 0)
      assert.equal(await card.locator('details').count(), rows.length, 'Dismiss keeps Home contents')
      assert.deepEqual(seenPosts, ['POST'])
      await shot('optimistic-dismiss')
      checked('Dismiss POST optimistically hides every unread banner/card dot before response')
      // A pre-watermark refresh may finish while the seen POST is still pending.
      rows = fixtures()
      const beforeSeenRefresh = gets
      await receive('connect')
      await until(() => gets > beforeSeenRefresh, 'refresh races pending seen POST')
      await banner.waitFor()
      releaseSeen()
      await banner.waitFor({ state: 'detached' })
      assert.equal(await card.locator('.ann-unread').count(), 0)
      checked('successful seen response clears racing refresh without a socket echo')
      rows = fixtures()
      await receive('announcement_new', { id: 'newest-unread' })
      await banner.waitFor()
      await receive('announcements_seen', { seen_at: iso(2000) })
      await banner.waitFor({ state: 'detached' })
      assert.equal(await card.locator('.ann-unread').count(), 0)
      assert.equal(seenPosts.length, 1)
      checked('announcements_seen synchronizes banner and card dots without echo POST')
      rows = fixtures()
      let before = gets
      await receive('announcement_new', { id: 'newest-unread' })
      await until(() => gets > before, 'new refetch')
      await banner.waitFor()
      rows = rows.filter(row => row.id !== 'newest-unread')
      before = gets
      await receive('announcement_archived', { id: 'newest-unread' })
      await until(() => gets > before, 'archived refetch')
      await until(async () => (await banner.locator('.ann-banner-title').innerText()) === text(rows.find(row => row.id === 'older-unread'), 'title', lang), 'archive selects next unread')
      checked('announcement_new and announcement_archived refetch and select remaining newest unread')
      rows = []
      before = gets
      await page.evaluate(() => {
        if (document.visibilityState !== 'visible') throw new Error('test page must be visible')
        document.dispatchEvent(new Event('visibilitychange'))
      })
      await until(() => gets > before, 'visibilitychange refetch')
      await card.waitFor({ state: 'detached' })
      await banner.waitFor({ state: 'detached' })
      await shot('empty-home')
      checked('visible visibilitychange refresh; empty Home card renders nothing')
      rows = fixtures()
      before = gets
      await receive('connect')
      await until(() => gets > before, 'reconnect refetch')
      await banner.waitFor()
      await card.waitFor()
      assert.equal(seenPosts.length, 1)
      checked('reconnect repairs snapshot without marking seen')
      // Missing-current-language banner and More fallback, not only Home details.
      rows = [announcement('fallback', lang === 'en' ? { title_en: '', body_en: '' } : { title_zh: '', body_zh: '' })]
      await receive('announcement_new', { id: 'fallback' })
      await until(async () => await banner.locator('.ann-banner-title').innerText() === text(rows[0], 'title', lang), 'banner bilingual fallback')
      await banner.getByRole('button', { name: d.announcements.more, exact: true }).click()
      assert.equal(await page.getByRole('dialog').locator('.modal-body').innerText(), text(rows[0], 'body', lang))
      await page.getByRole('dialog').getByRole('button', { name: d.common.close, exact: true }).click()
      checked('banner and Modal fall back when selected language fields are empty')
      result.requests = { gets, seenPosts: seenPosts.length }
    })
    await run('system', width, lang, theme, async ({ context, page, result, checked, shot, d }) => {
      let rows = [
        announcement('visible'),
        announcement('scheduled', { visible: false, starts_at: iso(86400000) }),
        announcement('expired', { visible: false, ends_at: iso(-1000) }),
        announcement('archived', { visible: false, status: 'archived' }),
      ]
      const writes = []
      await context.route('**/api/announcements', json({ ok: true, announcements: [], seen_at: iso(0) }))
      await context.route('**/api/admin/announcements**', route => {
        const req = route.request(), url = new URL(req.url()), method = req.method()
        if (method === 'GET') return json({ ok: true, announcements: rows })(route)
        const payload = req.postData() ? req.postDataJSON() : null
        writes.push({ method, path: url.pathname, payload })
        if (method === 'POST' && url.pathname === '/api/admin/announcements') {
          rows.unshift(announcement('created', { ...payload, ends_at: iso(payload.duration_hours * 3600000) }))
        } else if (method === 'PUT') {
          rows = rows.map(row => row.id === 'created' ? { ...row, ...payload } : row)
        } else if (url.pathname.endsWith('/archive')) {
          rows = rows.map(row => row.id === 'created' ? { ...row, visible: false, status: 'archived' } : row)
        } else if (method === 'DELETE') rows = rows.filter(row => row.id !== 'created')
        return json({ ok: true, announcement: rows.find(row => row.id === 'created') })(route)
      })
      await page.goto(server.base + '/admin/system#notices', { waitUntil: 'networkidle' })
      const section = page.getByTestId('announcements-section'), form = page.getByTestId('announcement-form')
      await section.waitFor()
      for (const status of ['visible', 'scheduled', 'expired', 'archived']) {
        assert.equal(await section.locator(`[data-announcement-id="${status}"] .badge`).innerText(), d.system.announcements[status])
      }
      await section.scrollIntoViewIfNeeded()
      await shot('computed-chips')
      checked('System route renders all four computed visibility chips')
      await section.getByRole('button', { name: d.system.announcements.create, exact: true }).click()
      assert.ok(await form.getByRole('button', { name: d.system.announcements.publish, exact: true }).isDisabled())
      const values = { title_en: 'Created announcement', title_zh: '新建的公告', body_en: 'Created full body', body_zh: '新建的完整正文', link: '/market?cat=books' }
      for (const [key, value] of Object.entries(values)) await form.locator(`#ann-${key}`).fill(value)
      await form.locator('[name="announcement-tone"][value="warning"]').check()
      await form.locator('#ann-duration').selectOption('24')
      await shot('create-form')
      await form.getByRole('button', { name: d.system.announcements.publish, exact: true }).click()
      await form.waitFor({ state: 'detached' })
      const created = section.locator('[data-announcement-id="created"]')
      await created.waitFor()
      assert.deepEqual(writes[0], { method: 'POST', path: '/api/admin/announcements', payload: { ...values, tone: 'warning', duration_hours: 24 } })
      assert.equal(await created.locator('.badge').innerText(), d.system.announcements.visible)
      checked('create bilingual warning with internal link/duration; disabled empty form; list updates')
      const originalEnd = rows[0].ends_at
      await created.getByRole('button', { name: d.common.edit, exact: true }).click()
      assert.equal(await form.locator('#ann-duration').inputValue(), 'keep')
      assert.equal(await form.locator('#ann-title_en').inputValue(), values.title_en)
      assert.ok(await form.locator('[name="announcement-tone"][value="warning"]').isChecked())
      await form.locator('#ann-title_en').fill('Edited announcement')
      await form.locator('#ann-title_zh').fill('编辑后的公告')
      await form.locator('[name="announcement-tone"][value="info"]').check()
      await form.getByRole('button', { name: d.common.save, exact: true }).click()
      await form.waitFor({ state: 'detached' })
      await until(async () => (await created.innerText()).includes(lang === 'en' ? 'Edited announcement' : '编辑后的公告'), 'edited list title')
      assert.equal(writes[1].method, 'PUT')
      assert.equal(writes[1].path, '/api/admin/announcements/created')
      assert.equal(writes[1].payload.tone, 'info')
      assert.equal(Object.hasOwn(writes[1].payload, 'duration_hours'), false, 'unchanged duration omitted')
      assert.equal(rows[0].ends_at, originalEnd, 'edit preserves existing expiry')
      await shot('edited')
      checked('edit prefilled bilingual fields/tone; keep duration sends no duration_hours and preserves expiry')
      await created.getByRole('button', { name: d.system.announcements.archive, exact: true }).click()
      await until(async () => await created.locator('.badge').innerText() === d.system.announcements.archived, 'archive updates chip')
      assert.equal(await created.getByRole('button', { name: d.system.announcements.archive, exact: true }).count(), 0)
      assert.equal(writes[2].path, '/api/admin/announcements/created/archive')
      await shot('archived')
      checked('archive POST updates computed chip and removes archive action')
      await created.getByRole('button', { name: d.common.delete, exact: true }).click()
      const dialog = page.getByRole('dialog')
      await dialog.waitFor()
      assert.equal(await dialog.locator('.modal-title').innerText(), d.system.announcements.deleteTitle)
      assert.ok((await dialog.innerText()).includes(lang === 'en' ? 'Edited announcement' : '编辑后的公告'))
      assert.equal(writes.filter(w => w.method === 'DELETE').length, 0)
      await dialog.getByRole('button', { name: d.common.cancel, exact: true }).click()
      await dialog.waitFor({ state: 'detached' })
      assert.equal(writes.filter(w => w.method === 'DELETE').length, 0)
      await created.getByRole('button', { name: d.common.delete, exact: true }).click()
      await shot('delete-confirm')
      await dialog.getByRole('button', { name: d.common.delete, exact: true }).click()
      await dialog.waitFor({ state: 'detached' })
      await created.waitFor({ state: 'detached' })
      assert.deepEqual(writes.filter(w => w.method === 'DELETE').map(w => w.path), ['/api/admin/announcements/created'])
      checked('ConfirmDialog cancel makes no DELETE; explicit confirmation deletes exactly once and refreshes list')
      result.writes = writes
    })
    await run('guest', width, lang, theme, async ({ context, page, result, checked, shot, d }) => {
      const rows = fixtures().map(row => ({ ...row, unread: false }))
      let seenPosts = 0, gets = 0
      await context.route('**/api/announcements', route => { gets++; return json({ ok: true, announcements: rows, seen_at: null })(route) })
      await context.route('**/api/announcements/seen', route => { seenPosts++; return json({ ok: false }, 401)(route) })
      await page.goto(server.base + '/login', { waitUntil: 'networkidle' })
      await page.getByRole('button', { name: d.auth.guest, exact: true }).click()
      await page.waitForURL('**/home')
      const card = page.getByTestId('announcements-card')
      await card.waitFor()
      assert.equal(await page.evaluate(() => localStorage.getItem('archbay.guest')), '1')
      assert.equal(await card.locator('details').count(), rows.length)
      assert.equal(await page.getByTestId('announcement-banner').count(), 0)
      assert.equal(await card.locator('.ann-unread').count(), 0)
      await card.locator('summary').first().click()
      assert.equal(await card.locator('details').first().locator('p').innerText(), text(rows[0], 'body', lang))
      assert.equal(seenPosts, 0)
      assert.ok(gets > 0)
      await shot('home-details')
      checked('real Continue as guest flow: Home/card accessible, no banner/dots/seen POST; full details readable')
      result.requests = { gets, seenPosts }
    })
  }
} finally {
  await browser.close()
  await server.stop()
}
const final = report()
writeFileSync(path.join(evidence, 'report.json'), JSON.stringify(final, null, 2) + '\n')
console.log(JSON.stringify(final.summary) + '\nEvidence: ' + evidence)
if (final.summary.failed) process.exitCode = 1
