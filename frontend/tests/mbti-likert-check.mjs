// MBTI five-point test: mocked API, en/zh at 390/1440.
// Pass = 25 questions with five labelled options, back / next, a language
// switch and the keyboard all keep the answers; the submitted body is 1..5 plus
// the bank version; a new result reads INFP-T with five bars, an old one INFP
// with four; every earlier result opens from the list and leads back.
//
// The last question never hands itself in, and a quiz whose questions changed
// can start over without a page reload.
//
//   PLAYWRIGHT_MODULE=… CHROME_PATH=… node tests/mbti-likert-check.mjs
//
// Screenshots go to Doc/fix-shots/2026-12-24-mbti-likert-at/, or to SHOTS_DIR
// (a path from the repo root) when it is set.
import assert from 'node:assert/strict'
import { mkdirSync, readFileSync } from 'node:fs'
import path from 'node:path'
import en from '../src/i18n/en.js'
import zh from '../src/i18n/zh.js'
import {
  HERE, ME, REPO, USER, VIEWPORTS, collectErrors, ensureServer, json, launchBrowser,
  loadPlaywright, mockApi, quietInit,
} from './smoke-lib.mjs'

const SHOTS = path.resolve(REPO, process.env.SHOTS_DIR || 'Doc/fix-shots/2026-12-24-mbti-likert-at')
mkdirSync(SHOTS, { recursive: true })
const { bank, questions, types, identities } = JSON.parse(readFileSync(path.join(HERE, 'fixtures/mbti-short.json'), 'utf8'))

const LEGACY = {
  id: 'old-1', username: ME, type: 'INFP', identity: null, label: 'INFP', scoring: null,
  counts: { E: 2, I: 3, S: 1, N: 4, T: 2, F: 3, J: 1, P: 4 }, identity_counts: null,
  mode: 'short', visibility: 'public', taken_at: '2026-11-02T15:00:00',
}
const SCORED = {
  id: 'new-1', username: ME, type: 'INFP', identity: 'T', label: 'INFP-T', scoring: bank,
  counts: { E: 35, I: 65, S: 20, N: 80, T: 25, F: 75, J: 45, P: 55 }, identity_counts: { A: 30, T: 70 },
  mode: 'short', visibility: 'public', taken_at: '2026-12-24T15:00:00',
}
const cardsFor = r => ({ type_card: types[r.type], identity_card: identities[r.identity] || null })

const { chromium } = await loadPlaywright()
const server = await ensureServer()
const browser = await launchBrowser(chromium)

async function open(width, lang, theme, rows, route = '/mbti') {
  const context = await browser.newContext({ viewport: VIEWPORTS[width], hasTouch: width === 390, isMobile: width === 390 })
  await mockApi(context)
  const state = { rows, posts: [], fail: null, bank, loads: 0, loadFail: false }
  await context.route('**/api/auth/profile', json(() => ({ ok: true, user: { ...USER, lang: null } })))
  await context.route('**/api/mbti/me', json(() => ({
    ok: true, result: state.rows[0] || null, history: state.rows, ...(state.rows[0] ? cardsFor(state.rows[0]) : {}),
  })))
  await context.route('**/api/mbti/user/*', json(() => ({ ok: true, result: SCORED, ...cardsFor(SCORED) })))
  await context.route('**/api/feedback/messages*', json({
    ok: true, total: 1, page: 1, per_page: 5, colors: [{ key: 'default' }], can_color: true, anon_left: 3,
    messages: [{ id: 'm1', username: 'mia', display_name: 'Mia', is_anonymous: false, is_mine: false, avatar_url: null,
      mbti_type: 'INFP', mbti_label: 'INFP-T', zodiac: null, color_key: 'default', content: 'Hello', created_at: '2026-12-20T16:00:00',
      like_count: 0, liked_by_me: false, reply_count: 0, top_replies: [], reply_to: null }],
  }))
  await context.route('**/api/mbti/types', json({ ok: true, types, identities }))
  await context.route('**/api/mbti/questions*', r => {
    state.loads++
    return state.loadFail ? json({ ok: false, error: 'down for a moment' }, 500)(r) : json({ ok: true, mode: 'short', bank: state.bank, questions })(r)
  })
  await context.route('**/api/mbti/submit', async r => {
    state.posts.push(r.request().postDataJSON())
    if (state.fail) return json(state.fail, 400)(r)
    state.rows = [SCORED, ...state.rows]
    return json({ ok: true, result: SCORED, ...cardsFor(SCORED) })(r)
  })
  const page = await context.newPage()
  const errors = collectErrors(page)
  const requested = []
  page.on('request', r => requested.push(r.url()))
  await quietInit(page, lang, theme)
  await page.goto(server.base + route, { waitUntil: 'networkidle' })
  return { context, page, errors, state, requested }
}

// The page carries no picture of a type (the old set was removed 2026-12-24):
// no <img> inside the MBTI card, and nothing asked of the old image paths.
const noTypeArt = async (page, requested) => {
  assert.equal(await page.locator('.mbti-page img').count(), 0, 'no image on the MBTI page')
  assert.deepEqual(requested.filter(u => /^\/mbti\/|mbti-types/.test(new URL(u).pathname)), [], 'no request for the removed images')
}
const noOverflow = async page => assert.ok(
  await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), 'horizontal overflow')
const clean = errors => {
  assert.deepEqual(errors.pageerrors, [])
  assert.deepEqual(errors.consoleErrors, [])
}

let passed = 0
try {
  for (const width of [390, 1440]) {
    for (const [lang, dict] of Object.entries({ en, zh })) {
      const text = q => (lang === 'en' ? q.statement_en : q.statement)
      const shot = (page, name) => page.screenshot({ path: path.join(SHOTS, `after-${name}-${lang}-${width}.png`), fullPage: true })
      const { context, page, errors, state, requested } = await open(width, lang, 'light', [LEGACY])
      const statement = page.locator('.mbti-q__statement')
      const radios = page.getByRole('radio')
      const label = n => page.getByRole('radio', { name: dict.mbti.scale[n], exact: true })
      const at = n => page.waitForFunction(([s]) => document.querySelector('.mbti-q__statement')?.textContent === s, [text(questions[n])])

      // An old result: four letters, four bars, votes, no A/T, no list of one.
      const xl = page.locator('.mbti-badge--xl')
      await xl.waitFor()
      assert.equal(await xl.innerText(), 'INFP')
      assert.equal(await page.locator('.mbti-dim').count(), 4)
      assert.equal(await page.locator('.mbti-dim__nums').first().innerText().then(s => s.replace(/\s+/g, ' ')), '2 3')
      assert.equal(await page.locator('.mbti-identity, .mbti-history').count(), 0)
      await noOverflow(page)
      await noTypeArt(page, requested)
      await shot(page, 'legacy-result')

      // Retake keeps a way back, from the start page and from the quiz.
      const backToResult = page.getByRole('button', { name: dict.mbti.backToResult })
      await page.getByRole('button', { name: dict.mbti.retake }).click()
      await page.waitForFunction(() => scrollY === 0)
      await noTypeArt(page, requested)
      // The start card ends with the source line: nothing empty under it.
      const tail = await page.evaluate(() => { const c = document.querySelector('.mbti-intro').getBoundingClientRect(), s = document.querySelector('.mbti-source').getBoundingClientRect(); return c.bottom - s.bottom })
      assert.ok(tail >= 12 && tail <= 40, `space under the source line: ${tail}px`)
      await shot(page, 'intro')
      await backToResult.click()
      assert.equal(await xl.innerText(), 'INFP')
      await page.getByRole('button', { name: dict.mbti.retake }).click()
      await page.locator('.mbti-mode__card').first().click()
      await statement.waitFor()
      await page.waitForFunction(() => scrollY === 0)

      // Five labelled options in a labelled radio group, big enough to tap.
      assert.deepEqual(await radios.allInnerTexts(), [1, 2, 3, 4, 5].map(n => dict.mbti.scale[n]))
      await page.getByRole('radiogroup', { name: text(questions[0]) }).waitFor()
      const boxes = await radios.evaluateAll(els => els.map(e => { const r = e.getBoundingClientRect(); return [r.width, r.height, r.top, r.bottom, e.scrollWidth - e.clientWidth] }))
      for (const [w, h, top, bottom, clipped] of boxes) {
        assert.ok(w >= 44 && h >= 44, `option ${w}x${h}`)
        assert.ok(top >= 0 && bottom <= VIEWPORTS[width].height, 'option outside the first screen')
        assert.ok(clipped <= 1, 'clipped label')
      }
      const small = await page.locator('.mbti-quiz button').evaluateAll(els => els.filter(e => e.getBoundingClientRect().height < 44).length)
      assert.equal(small, 0, 'every quiz button is at least 44px high')
      const next = page.getByRole('button', { name: dict.mbti.next, exact: true })
      assert.ok(await next.isDisabled())
      await noOverflow(page)
      await page.mouse.move(2, 2)
      await page.waitForTimeout(200)
      await shot(page, 'quiz')

      // A tap picks and goes on; a double click answers one question, not two.
      await label(4).dblclick()
      await at(1)
      await page.waitForTimeout(400)
      assert.equal(await statement.innerText(), text(questions[1]))
      assert.equal(await page.getByRole('radio', { checked: true }).count(), 0)

      // Back shows the answer, Next keeps it.
      const back = page.getByRole('button', { name: dict.mbti.back, exact: true })
      await back.click(); await at(0)
      assert.equal(await label(4).getAttribute('aria-checked'), 'true')
      await shot(page, 'quiz-picked')
      await next.click(); await at(1)

      // Keyboard: arrows move the choice and stay; Enter goes on; focus follows.
      await radios.first().focus()
      await page.keyboard.press('ArrowRight')
      await page.keyboard.press('ArrowDown')
      assert.equal(await label(3).getAttribute('aria-checked'), 'true')
      assert.equal(await statement.innerText(), text(questions[1]))
      await page.keyboard.press('ArrowLeft'); await page.keyboard.press('ArrowLeft'); await page.keyboard.press('ArrowLeft')
      assert.equal(await label(5).getAttribute('aria-checked'), 'true')
      await page.keyboard.press('Enter'); await at(2)
      assert.equal(await page.evaluate(() => document.activeElement.getAttribute('role')), 'radio')
      await page.keyboard.press('Space'); await at(3)

      // Switching the language mid-quiz keeps the question and the answers.
      const other = lang === 'en' ? zh : en
      await page.locator('.topbar button').filter({ has: page.locator('.fa-globe, .lucide-globe, svg.lucide-globe') }).first().click()
      const menuItem = page.getByRole('menuitemradio').or(page.getByRole('menuitem')).filter({ hasText: lang === 'en' ? '中文' : 'English' })
      if (await menuItem.count()) await menuItem.first().click()
      await page.getByRole('radio', { name: other.mbti.scale[5], exact: true }).waitFor()
      assert.equal(await statement.innerText(), lang === 'en' ? questions[3].statement : questions[3].statement_en)
      await page.locator('.topbar button').filter({ has: page.locator('.fa-globe, .lucide-globe, svg.lucide-globe') }).first().click()
      const backItem = page.getByRole('menuitemradio').or(page.getByRole('menuitem')).filter({ hasText: lang === 'en' ? 'English' : '中文' })
      if (await backItem.count()) await backItem.first().click()
      await label(5).waitFor()

      // The last answer is only selected: it can be changed, by tap or by
      // Enter, and nothing is sent until "see my result".
      const finish = page.getByRole('button', { name: dict.mbti.finish, exact: true })
      const answerFrom = async first => {
        for (let n = first; n < 24; n++) { await label(2).click(); await at(n + 1) }
      }
      await answerFrom(3)
      assert.ok(await finish.isDisabled())
      await label(4).click()
      await label(3).focus(); await page.keyboard.press('Enter')
      await label(2).dblclick()
      await page.waitForTimeout(500)
      assert.equal(await statement.innerText(), text(questions[24]))
      assert.equal(await label(2).getAttribute('aria-checked'), 'true')
      assert.equal(state.posts.length, 0, 'the last question handed itself in')
      await page.mouse.move(2, 2)
      await noOverflow(page)
      await shot(page, 'quiz-last')

      // A failed submit keeps the answers and can be sent again.
      const answers = [4, 5, 1, ...Array(22).fill(2)]
      const alert = page.getByRole('alert')
      state.fail = { ok: false, code: 'MBTI_ANSWERS_INVALID', error: 'raw server text' }
      await finish.click()
      await alert.filter({ hasText: dict.errors.MBTI_ANSWERS_INVALID }).waitFor()
      assert.equal(await label(2).getAttribute('aria-checked'), 'true')

      // The questions changed meanwhile: "Start over" replaces the button,
      // fetches them again with the new version and begins empty.
      state.fail = { ok: false, code: 'MBTI_QUESTIONS_CHANGED', error: 'raw server text' }
      await finish.click()
      await alert.filter({ hasText: dict.errors.MBTI_QUESTIONS_CHANGED }).waitFor()
      assert.equal(await finish.count(), 0)
      const startOver = page.getByRole('button', { name: dict.mbti.startOver, exact: true })
      assert.ok((await startOver.boundingBox()).height >= 44)
      await noOverflow(page)
      await shot(page, 'quiz-changed')
      state.fail = null; state.bank = 'likert-v2'
      const loads = state.loads
      await page.evaluate(() => { window.__sameDocument = true })
      await startOver.click()
      await at(0)
      assert.equal(state.loads, loads + 1)
      assert.ok(await page.evaluate(() => window.__sameDocument), 'no page reload')
      assert.equal(await alert.count() + await page.getByRole('radio', { checked: true }).count(), 0)
      await page.waitForFunction(() => scrollY === 0)
      await answerFrom(0)
      await label(2).click()
      await finish.click()
      await xl.waitFor()
      assert.deepEqual(state.posts, [
        { mode: 'short', bank, answers }, { mode: 'short', bank, answers },
        { mode: 'short', bank: 'likert-v2', answers: Array(25).fill(2) }])

      // New result: suffix, five percentage bars, A/T text, no picture.
      assert.equal(await xl.innerText(), 'INFP-T')
      assert.equal(await page.locator('.mbti-dim').count(), 5)
      assert.match((await page.locator('.mbti-dim').last().innerText()).replace(/\s+/g, ' '),
        new RegExp(`A T ${dict.mbti.pole.AT.A} 30% ${dict.mbti.pole.AT.T} 70%`))
      assert.ok((await page.locator('.mbti-identity').innerText()).includes(lang === 'en' ? identities.T.desc_en : identities.T.desc))
      await noTypeArt(page, requested)
      // Badge and name sit on one line on a desktop, stacked on a phone.
      const [badge, name] = await Promise.all(['.mbti-badge--xl', '.mbti-result__name'].map(s => page.locator(s).boundingBox()))
      if (width === 1440) assert.ok(name.x >= badge.x + badge.width, 'name beside the badge')
      else assert.ok(name.y >= badge.y + badge.height, 'name under the badge')
      assert.ok(Math.abs(badge.x - (await page.locator('.mbti-result__desc').boundingBox()).x) < 1, 'badge starts at the text edge')
      await noOverflow(page)
      await shot(page, 'new-result')

      // Mixed list: the old row opens as it was and leads back.
      const rows = page.locator('.mbti-history__row')
      assert.deepEqual(await rows.locator('.mbti-badge').allInnerTexts(), ['INFP-T', 'INFP'])
      await rows.nth(1).click()
      await page.locator('.mbti-past').waitFor()
      assert.equal(await xl.innerText(), 'INFP')
      assert.equal(await page.locator('.mbti-dim').count(), 4)
      assert.equal(await page.locator('.mbti-identity').count(), 0)
      await page.waitForFunction(() => scrollY === 0)      // opening a row returns to the top
      await shot(page, 'past-result')
      await page.locator('.mbti-past button').click()
      assert.equal(await xl.innerText(), 'INFP-T')
      clean(errors)
      await context.close()

      // The badge elsewhere shows the suffix and keeps the group colour.
      for (const route of ['/profile', '/u/mia', '/feedback']) {
        const p = await open(width, lang, 'light', [SCORED, LEGACY], route)
        const badge = p.page.locator('.mbti-badge--diplomat').first()
        await badge.waitFor()
        assert.equal((await badge.innerText()).trim(), 'INFP-T', route)
        await noOverflow(p.page)
        clean(p.errors)
        await p.context.close()
      }
      passed++
      console.log(`ok ${width} ${lang}`)
    }
  }

  // "Start over" while the questions cannot be loaded: the start page says so,
  // instead of the same outdated questions again.
  {
    const { context, page, state } = await open(390, 'en', 'light', [])
    await page.locator('.mbti-mode__card').first().click()
    for (let n = 0; n < 25; n++) {
      await page.waitForFunction(s => document.querySelector('.mbti-q__statement')?.textContent === s, questions[n].statement_en)
      await page.getByRole('radio').first().click()
    }
    state.fail = { ok: false, code: 'MBTI_QUESTIONS_CHANGED' }; state.loadFail = true
    await page.getByRole('button', { name: en.mbti.finish, exact: true }).click()
    await page.getByRole('button', { name: en.mbti.startOver, exact: true }).click()
    await page.getByRole('alert').filter({ hasText: 'down for a moment' }).waitFor()
    assert.equal(await page.locator('.mbti-mode__card').count(), 2)
    await context.close()
  }

  // Dark theme, one pass for the eye.
  for (const width of [390, 1440]) {
    const { context, page, errors } = await open(width, 'zh', 'dark', [SCORED, LEGACY])
    await page.locator('.mbti-badge--xl').waitFor()
    await page.screenshot({ path: path.join(SHOTS, `after-new-result-dark-zh-${width}.png`), fullPage: true })
    await page.getByRole('button', { name: zh.mbti.retake }).click()
    await page.locator('.mbti-mode__card').first().click()
    await page.getByRole('radio').first().waitFor()
    await page.screenshot({ path: path.join(SHOTS, `after-quiz-dark-zh-${width}.png`), fullPage: true })
    clean(errors)
    await context.close()
  }
  console.log(`mbti-likert-check: ${passed}/4 passed`)
} finally {
  await browser.close()
  await server.stop()
}
