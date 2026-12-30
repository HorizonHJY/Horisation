// Mocked /feedback interaction/contrast gate: 390/1440 x en/zh x light/dark.
import assert from 'node:assert/strict'
import fs from 'node:fs/promises'
import os from 'node:os'
import path from 'node:path'
import { USER, VIEWPORTS, collectErrors, ensureServer, launchBrowser, loadPlaywright, mockApi, quietInit, switchLang } from './smoke-lib.mjs'
const OUT = process.env.SHOT_DIR || path.join(os.tmpdir(), 'hz-board-anonymous-shots')
await fs.mkdir(OUT, { recursive: true })
const AUTHOR = 'secret_author_handle'
const T = {
  en: { anonymous: 'Anonymous', mine: 'You (anonymous)', post: 'Post', reply: 'Reply', del: 'Delete message', left: '1 anonymous post left today' },
  zh: { anonymous: '匿名', mine: '你（匿名）', post: '发布', reply: '回复', del: '删除留言', left: '今天还可发 1 条匿名留言' },
}
const message = (id, mine, extra = {}) => ({
  id, username: null, display_name: '', is_anonymous: true, is_mine: mine,
  avatar_url: null, mbti_type: null, zodiac: null, color_key: 'default',
  content: `Anonymous note ${id}`, created_at: '2026-12-20T16:00:00',
  like_count: 0, liked_by_me: false, reply_count: 0, top_replies: [], reply_to: null, ...extra,
})
// Composite translucent backgrounds before WCAG luminance calculation.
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
const { chromium } = await loadPlaywright()
const server = await ensureServer()
const browser = await launchBrowser(chromium)
const results = []
try {
  for (const width of [390, 1440]) for (const lang of ['en', 'zh']) for (const theme of ['light', 'dark']) {
    const label = `${lang}-${width}-${theme}`
    const context = await browser.newContext({ viewport: VIEWPORTS[width] })
    await mockApi(context, { user: { ...USER, username: AUTHOR, display_name: 'Viewer', role: 'user', role_info: { permissions: [] } } })
    const posts = [], deletes = []
    const rows = [message('own', true), message('other', false, { reply_count: 3,
      top_replies: [message('reply', false), message('nested', true, { reply_to: message('reply', false) })] })]
    let anonLeft = 2
    await context.route('**/api/feedback/**', async route => {
      const req = route.request(), url = new URL(req.url())
      const send = body => route.fulfill({ contentType: 'application/json', body: JSON.stringify(body) })
      if (req.method() === 'POST' && url.pathname.endsWith('/messages')) {
        const body = req.postDataJSON(); posts.push(body)
        anonLeft--
        const row = message(`posted-${posts.length}`, true, { content: body.content, reply_to_id: body.reply_to_id })
        if (!body.reply_to_id) rows.unshift(row)
        return send({ ok: true, message: row, anon_left: anonLeft })
      }
      if (req.method() === 'DELETE') { deletes.push(url.pathname); return send({ ok: true }) }
      if (url.pathname.endsWith('/replies')) return send({ ok: true, replies: [message('reply', false), message('nested', true, { reply_to: message('reply', false) }), message('extra', false)], anon_left: anonLeft })
      return send({ ok: true, messages: rows, total: rows.length, page: 1, per_page: 5, can_color: true, anon_left: anonLeft,
        colors: [{ key: 'default' }, { key: 'plum' }, { key: 'blue' }] })
    })
    const page = await context.newPage()
    const errors = collectErrors(page)
    await quietInit(page, lang)
    await page.addInitScript(value => localStorage.setItem('theme', value), theme)
    const result = { label, verdict: 'PASS', minContrast: 99 }
    try {
      await page.goto(server.base + '/feedback', { waitUntil: 'networkidle' })
      await page.locator('.fb-msg').first().waitFor()
      assert.equal(await page.locator('html').getAttribute('data-theme'), theme)
      assert.ok(await page.locator('#root').innerText())
      assert.equal(await page.locator('.fb-msg').first().getByRole('button', { name: T[lang].del, exact: true }).count(), 1)
      const other = page.locator('.fb-msg').filter({ has: page.locator('p', { hasText: 'Anonymous note other' }) })
      assert.equal(await other.getByRole('button', { name: T[lang].del, exact: true }).count(), 0)
      assert.equal(await page.locator('.fb-msg a[href*="/u/"], .fb-msg button[aria-label*="profile"], .fb-msg .mbti-badge, .fb-msg .zodiac-pill, .fb-msg img').count(), 0)
      await page.locator('.fb-palette__trigger').click()
      await page.locator('.fb-palette__pop [role="radio"]').nth(1).click()
      const toggle = page.locator('.fb-anon-toggle')
      await toggle.focus()
      await page.keyboard.press('Space')
      assert.equal(await toggle.getAttribute('aria-pressed'), 'true')
      assert.ok(await page.locator('.fb-palette__trigger').isDisabled())
      assert.equal(await page.locator('.fb-palette__pop').count(), 0)
      assert.ok((await page.locator('.fb-card--compose').getAttribute('class')).includes('fb-card--default'))
      // No preview block; the description stays for screen readers.
      assert.equal(await page.locator('.fb-anon-preview').count(), 0)
      for (const id of (await toggle.getAttribute('aria-describedby')).split(' ')) {
        assert.ok((await page.locator('#' + id).textContent()).trim(), `#${id} describes the toggle`)
      }
      const boxes = await Promise.all([page.locator('.fb-palette__trigger'), toggle].map(l => l.boundingBox()))
      assert.ok(Math.abs(boxes[0].y - boxes[1].y) < 0.6 && Math.abs(boxes[0].height - boxes[1].height) < 0.6, 'colour and anonymous buttons line up')
      for (const selector of ['.fb-msg__name', '.fb-quote span', '.fb-quote p', '.fb-anon-avatar', '.fb-anon-mine', '.fb-anon-toggle']) {
        const items = page.locator(selector)
        for (let i = 0; i < await items.count(); i++) {
          const ratio = await contrast(items.nth(i))
          result.minContrast = Math.min(result.minContrast, ratio)
          assert.ok(ratio >= 4.5, `${selector} contrast ${ratio.toFixed(2)}`)
        }
      }
      await page.screenshot({ path: path.join(OUT, `composer-${label}.png`), fullPage: true })
      await page.locator('textarea').fill('New anonymous note')
      await page.locator('form').getByRole('button', { name: T[lang].post, exact: true }).click()
      const posted = page.locator('.fb-msg').filter({ hasText: 'New anonymous note' })
      await posted.waitFor()
      assert.equal(posts.length, 1)
      assert.equal(posts[0].anonymous, true)
      assert.equal(posts[0].color_key, 'default')
      assert.equal(await toggle.getAttribute('aria-pressed'), 'false')
      assert.ok(await page.locator('.fb-palette__trigger').isEnabled())
      assert.equal(await posted.locator('.fb-msg__name').innerText(), T[lang].anonymous)
      assert.equal(await posted.locator('.fb-anon-mine').innerText(), T[lang].mine)
      assert.equal(await posted.locator('a[href*="/u/"], img').count(), 0)
      assert.equal(await page.getByText(T[lang].left, { exact: true }).count(), 1)
      await posted.getByRole('button', { name: T[lang].reply, exact: true }).click()
      assert.ok((await page.locator('textarea').getAttribute('placeholder')).includes(T[lang].anonymous))
      // Reply labels are UI translations, not a cached display-name snapshot.
      for (const next of [lang === 'en' ? 'zh' : 'en', lang]) {
        await switchLang(page, next)
        await page.waitForFunction(value => document.documentElement.lang === value, next)
        await page.locator('.fb-msg').filter({ hasText: 'New anonymous note' }).getByRole('button', { name: T[next].reply, exact: true }).click()
        assert.ok((await page.locator('textarea').getAttribute('placeholder')).includes(T[next].anonymous))
      }
      await toggle.click()
      await page.locator('textarea').fill('Anonymous reply')
      await page.locator('form').getByRole('button', { name: T[lang].reply, exact: true }).click()
      await page.waitForFunction(() => document.querySelector('.fb-anon-toggle')?.getAttribute('aria-pressed') === 'false')
      assert.equal(posts.length, 2)
      assert.equal(posts[1].anonymous, true)
      assert.equal(posts[1].reply_to_id, 'posted-1')
      assert.ok(!(await page.locator('body').innerText()).includes(AUTHOR))
      assert.ok(!(await page.locator('.fb-page').innerHTML()).includes(AUTHOR))
      assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth + 1))
      await page.screenshot({ path: path.join(OUT, `posted-${label}.png`), fullPage: true })
      await page.locator('.fb-msg').filter({ hasText: 'New anonymous note' }).getByRole('button', { name: T[lang].del, exact: true }).click()
      await page.waitForTimeout(5200) // Existing undo interval precedes DELETE.
      assert.deepEqual(deletes, ['/api/feedback/messages/posted-1'])
      assert.deepEqual(errors.pageerrors, [])
      assert.deepEqual(errors.consoleErrors, [])
      assert.deepEqual(errors.resourceErrors, [])
    } catch (error) {
      result.verdict = 'FAIL'; result.error = error.stack
      await page.screenshot({ path: path.join(OUT, `failure-${label}.png`), fullPage: true })
    } finally { await context.close() }
    results.push(result)
    console.log(`${label}: ${result.verdict} contrast=${result.minContrast.toFixed(2)} ${result.error || ''}`)
  }
} finally { await browser.close(); await server.stop() }
await fs.writeFile(path.join(OUT, 'report.json'), JSON.stringify(results, null, 2) + '\n')
console.log(`${results.filter(r => r.verdict === 'PASS').length}/${results.length} passed; evidence ${OUT}`)
process.exitCode = results.some(r => r.verdict === 'FAIL') ? 1 : 0
