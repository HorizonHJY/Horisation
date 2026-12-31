// A trip published as a public guide, found by a visitor, copied four ways by
// a member, updated and taken back by its owner.
//
// Nothing is mocked: it needs a running LOCAL instance serving the built app
// and two test accounts on it.
//
//   TEST_URL            the instance, e.g. http://127.0.0.1:5461
//                       (the owner's display name must be "Mia Chen")
//   TS_ACCOUNTS         JSON file {"owner name": "password", "reader name": "password"}
//   TG_COVER            optional .jpg/.png to publish as the cover; the
//                       instance then needs R2, or a local stand-in for it
//   SHOT_DIR            where images go (default: the OS temp directory;
//                       screenshots are not kept in the repo)
//   PLAYWRIGHT_MODULE, CHROME_PATH   as in tests/README.md
import assert from 'node:assert/strict'
import fs from 'node:fs/promises'
import os from 'node:os'
import path from 'node:path'
import en from '../src/i18n/en.js'
import zh from '../src/i18n/zh.js'
import { VIEWPORTS, collectErrors, launchBrowser, loadPlaywright, quietInit } from './smoke-lib.mjs'

const base = (process.env.TEST_URL || '').replace(/\/$/, '')
if (!/^https?:\/\/(localhost|127\.0\.0\.1|\[::1\])(:\d+)?$/.test(base)) throw new Error('TEST_URL must be a local instance')
const [owner, reader] = Object.entries(JSON.parse(await fs.readFile(process.env.TS_ACCOUNTS, 'utf8')))
const out = process.env.SHOT_DIR || path.join(os.tmpdir(), 'travel-guides-shots')
await fs.mkdir(out, { recursive: true })
const { chromium } = await loadPlaywright()
const browser = await launchBrowser(chromium)

const TRIP = {
  zh: {
    name: '京都三日慢慢走', city: '京都', intro: '第一次去京都，不赶路，每天留一段散步的时间。', mine: '我的关西行', us: '阿肯色温泉', regionLabel: '中国 福建省', guest: '小王', keep: '大阪城公园', entries: [
      [1, 'transport', '关西机场到京都站', '09:30', '11:00', '京都府京都市下京区東塩小路町', '订单号 SECRET-77'],
      [1, 'lunch', '锦市场吃小吃', '12:00', '13:30', '京都市中京区錦小路通', '玉子烧排队半小时，值得。'],
      [1, 'attraction', '清水寺', '15:00', '17:30', '京都市東山区清水1丁目294', ''],
      [2, 'hiking', '伏见稻荷大社，走到山顶再下来', '07:00', '10:00', '京都市伏見区深草藪之内町68', '早上七点前到，人少。'],
      [2, 'dinner', '先斗町晚饭', '18:30', '', '', ''], [2, 'leisure', '鸭川边散步', '', '', '', '']],
  },
  en: {
    name: 'Kyoto, three slow days', city: 'Kyoto', intro: 'A first visit without rushing, with time to walk every day.', mine: 'My Kansai trip', us: 'Arkansas hot springs', regionLabel: 'Fujian, China', guest: 'Sam', keep: 'Osaka Castle Park', entries: [
      [1, 'transport', 'Kansai Airport to Kyoto Station', '09:30', '11:00', 'Higashishiokoji-cho, Shimogyo-ku, Kyoto', 'Booking SECRET-77'],
      [1, 'lunch', 'Snacks at Nishiki Market', '12:00', '13:30', 'Nishikikoji-dori, Nakagyo-ku, Kyoto', 'Half an hour in line for the omelette, worth it.'],
      [1, 'attraction', 'Kiyomizu-dera', '15:00', '17:30', '1-294 Kiyomizu, Higashiyama-ku, Kyoto', ''],
      [2, 'hiking', 'Fushimi Inari, all the way up and back down', '07:00', '10:00', '68 Fukakusa Yabunouchi-cho, Fushimi-ku, Kyoto', 'Arrive before 7, it is quiet.'],
      [2, 'dinner', 'Dinner in Pontocho', '18:30', '', '', ''], [2, 'leisure', 'Walk along the Kamo river', '', '', '', '']],
  },
}

async function open(width, lang, account) {
  const phone = width === 390
  const context = await browser.newContext({ viewport: VIEWPORTS[width], deviceScaleFactor: 2, isMobile: phone, hasTouch: phone })
  if (account) {
    const r = await context.request.post(`${base}/api/auth/login`, { data: { username: account[0], password: account[1] } })
    assert.equal(r.status(), 200, `login ${account[0]}`)
    await context.request.put(`${base}/api/auth/accept-terms`)   // the consent gate
    await context.request.patch(`${base}/api/auth/me/settings`, { data: { lang } })
  }
  const page = await context.newPage()
  page.setDefaultTimeout(12_000)
  await quietInit(page, lang)
  return { context, page, errors: collectErrors(page) }
}

async function run(width, lang) {
  const D = (lang === 'zh' ? zh : en).travel
  const T = TRIP[lang]
  const tag = `${width}-${lang}`
  const city = `${T.city} ${tag}`   // runs share one instance; each finds its own guide
  const country = 'JP'
  const shot = async (page, name, fullPage = false) => {
    await page.mouse.move(0, 0)
    await page.waitForTimeout(400)   // let button and dialog transitions finish
    await page.screenshot({ path: path.join(out, `${name}-${tag}.png`), fullPage })
    const over = await page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth)
    assert.ok(over <= 0, `${name} ${tag}: ${over}px sideways overflow`)
  }
  const maker = ctx => async (name, days, entries) => {
    const send = async (method, url, data) => (await ctx.request[method](`${base}/api/travel/${url}`, { data })).json()
    const { plan } = await send('post', 'plans', { name })
    await send('put', `plans/${plan.id}`, { num_days: days })
    for (const [day_number, type, n, time_start, time_end, address, notes] of entries) {
      assert.ok((await send('post', `plans/${plan.id}/entries`, { day_number, type, name: n, time_start, time_end, address, notes })).ok)
    }
    return plan.id
  }

  // Owner: publish.
  const a = await open(width, lang, owner)
  const planId = await maker(a.context)(T.name, 3, T.entries)
  // The trip says where it goes: named in the list, changed from the trip itself.
  await a.page.goto(`${base}/travel`)
  const row = a.page.locator('.tp-plan', { hasText: planId })
  await row.getByRole('button', { name: D.editPlanAria.replace('{name}', T.name) }).click()
  const edit = a.page.getByRole('dialog')
  await edit.locator('#tp-country').selectOption('CN')
  assert.equal(await edit.locator('#tp-city option').count(), 33, '31 provinces, the empty choice and somewhere else')
  assert.equal(await edit.locator('#tp-city-own').count(), 0, 'chosen, not typed')
  await edit.locator('#tp-city').selectOption('Fujian')
  await edit.locator('#tp-intro').fill(T.intro)
  await shot(a.page, '01-edit-trip')
  await edit.locator('button[type="submit"]').click()
  await edit.waitFor({ state: 'detached' })
  await row.getByText(T.regionLabel).waitFor()
  await row.getByText(T.intro).waitFor()
  await shot(a.page, '02-trip-list')
  await a.page.goto(`${base}/travel?join=${planId}`)
  await a.page.locator('.tp-planhead').getByText(T.regionLabel).waitFor()
  await shot(a.page, '03-trip')
  await a.page.getByRole('button', { name: D.editPlan, exact: true }).click()
  assert.equal(await edit.locator('#tp-country').inputValue(), 'CN')
  await edit.locator('#tp-country').selectOption('')
  await edit.locator('button[type="submit"]').click()
  await edit.waitFor({ state: 'detached' })
  assert.equal(await a.page.locator('.tp-planhead').getByText(T.regionLabel).count(), 0, 'the place can be cleared')
  assert.equal(await a.page.locator('.tp-planhead__intro').innerText(), T.intro, 'the introduction stays')

  // Members: Bill Split's panel, on the trip's own bill.
  await a.page.locator('[data-tab="members"]').click()
  const people = a.page.locator('.bill-members')
  await people.locator('tbody tr').first().waitFor()
  const B = (lang === 'zh' ? zh : en).bill.members
  await people.getByRole('textbox').fill(T.guest)
  await people.getByRole('button', { name: B.addName }).click()
  await people.locator('tbody tr').nth(1).waitFor()
  const joiner = await browser.newContext()
  await joiner.request.post(`${base}/api/auth/login`, { data: { username: reader[0], password: reader[1] } })
  assert.equal((await joiner.request.post(`${base}/api/travel/plans/${planId}/save`, { data: {} })).status(), 200)
  await a.page.locator('[data-tab="plan"]').click()
  await a.page.locator('[data-tab="members"]').click()
  await people.locator('tbody tr').nth(2).waitFor()
  await a.page.locator('.app-toast').waitFor({ state: 'detached' })
  await shot(a.page, '04-members')
  assert.equal(await people.locator('tbody tr').nth(0).getByRole('button').count(), 1, 'the owner row has no controls')
  // Whoever saved the trip from its link gets a name to split on from the same picker.
  await people.getByRole('button', { name: B.fromFriends }).click()
  await people.locator('.bill-friends__row input').first().check()
  await people.locator('.bill-friends__actions .btn-primary').click()
  await people.locator('.bill-friends__panel').waitFor({ state: 'detached' })
  a.page.once('dialog', d => d.accept())
  await people.getByRole('button', { name: B.removeAria.replace('{name}', 'Leo') }).click()
  await a.page.waitForFunction(() => document.querySelectorAll('.bill-members tbody tr').length === 2)
  const theirs = await (await joiner.request.get(`${base}/api/travel/my`)).json()
  assert.ok(!theirs.plans.some(p => p.id === planId), 'and is off the trip when removed')
  await joiner.close()
  await a.page.locator('[data-tab="plan"]').click()

  await a.page.getByRole('button', { name: D.guide.open }).click()
  const dialog = a.page.getByRole('dialog').first()
  const start = dialog.getByRole('button', { name: D.guide.start, exact: true })
  await start.waitFor()
  assert.equal(await start.isDisabled(), true, 'the city is required')
  // Real clicks and keys, as a person picks: every choice can be changed or cleared.
  const pick = async (box, index) => {
    await box.click()
    await a.page.keyboard.press('Home')
    for (let i = 0; i < index; i++) await a.page.keyboard.press('ArrowDown')
    await a.page.keyboard.press('Enter')
    await a.page.waitForFunction(([id, i]) => document.getElementById(id)?.selectedIndex === i, [await box.getAttribute('id'), index])
  }
  const [land, place] = [dialog.locator('#tg-country'), dialog.locator('#tg-city')]
  const codes = await land.locator('option').evaluateAll(os => os.map(o => o.value))
  assert.ok(codes.length < 60 && codes.includes('US') && !codes.includes('EG'), 'a short list of countries')
  await pick(land, codes.indexOf('US'))
  assert.equal(await place.locator('option').count(), 52, '50 states, D.C. and the empty choice')
  assert.equal(await dialog.locator('#tg-city-own').count(), 0, 'a state is chosen, not typed')
  await pick(place, 3)
  assert.equal(await start.isDisabled(), false)
  await shot(a.page, '0-publish-us')
  await pick(place, 5)
  await pick(place, 0)
  assert.equal(await start.isDisabled(), true, 'the state can be cleared')
  await pick(land, 0)
  assert.equal(await place.count(), 0, 'so can the country')
  await land.selectOption(country)
  // Its regions and the places that have a guide come first; anything else is typed.
  await dialog.locator('#tg-city').selectOption({ label: D.guide.otherCity })
  await dialog.locator('#tg-city-own').fill(city)
  assert.equal(await dialog.locator('#tg-intro').inputValue(), T.intro, 'starts with the introduction of the trip')
  if (process.env.TG_COVER) {
    await dialog.locator('input[type="file"]').setInputFiles(process.env.TG_COVER)
    await a.page.getByRole('dialog').last().locator('.btn-primary').click()
    await dialog.locator('.tg-publish__cover img').waitFor()
  }
  await dialog.getByText(D.guide.crawlers).waitFor()
  await shot(a.page, '1-publish')
  await start.click()
  await dialog.getByRole('button', { name: D.guide.update }).waitFor()
  await dialog.getByText(D.guide.crawlers).waitFor()   // still there when updating
  await shot(a.page, '2-published')
  const usTrip = await maker(a.context)(`${T.us} ${tag}`, 1, [[1, 'attraction', 'Hot Springs', '', '', '', '']])
  const usGuide = await a.context.request.post(`${base}/api/travel/plans/${usTrip}/guide`, { multipart: { country: 'US', city: 'Arkansas' } })
  assert.equal(usGuide.status(), 200)
  const guidePath = await dialog.getByRole('link', { name: D.guide.view }).getAttribute('href')
  assert.ok(!guidePath.includes(planId))

  // Visitor: finds it by city and reads it. No notes, nothing private.
  const s = await open(width, lang)
  let body = ''
  s.page.on('response', async r => { if (r.url().includes('/api/travel/')) body += await r.text().catch(() => '') })
  await s.page.goto(`${base}/travel/guides`)
  await s.page.locator('.tg-card').first().waitFor()
  assert.equal(new URL(s.page.url()).pathname, '/travel/guides', 'no bounce to sign-in')
  await s.page.getByRole('link', { name: D.myPlans, exact: true }).click()
  await s.page.locator('.guest-prompt').waitFor()   // asks here, does not jump to /login
  assert.equal(new URL(s.page.url()).pathname, '/travel/guides')
  await s.page.locator('.guest-prompt button').last().click()
  await shot(s.page, '3-list')
  const box = s.page.getByRole('search', { name: D.guides.search }).getByRole('combobox')
  assert.equal(await box.nth(1).isDisabled(), true, 'the country comes first')
  assert.ok((await box.nth(0).locator('option').count()) < 10, 'only countries that have a guide')
  const clear = s.page.getByRole('button', { name: D.guides.clear, exact: true })
  assert.equal(await clear.count(), 0, 'nothing to clear yet')
  await box.nth(0).selectOption('US')
  assert.deepEqual(await box.nth(1).locator('option').allTextContents(), [D.guides.allStates, D.states.Arkansas])
  await box.nth(1).selectOption('Arkansas')
  await s.page.locator('.tg-card', { hasText: `${T.us} ${tag}` }).first().waitFor()
  await shot(s.page, '3a-search-us')
  await clear.click()
  await s.page.waitForURL(`${base}/travel/guides`)
  assert.equal(await box.nth(0).inputValue(), '')
  await box.nth(0).selectOption(country)
  await box.nth(1).selectOption(city)
  await s.page.waitForFunction(() => document.querySelectorAll('.tg-card').length === 1)
  await shot(s.page, '3b-search')
  const card = s.page.locator(`.tg-card[href="${guidePath}"]`)
  await card.waitFor()
  for (const text of [T.name, city, T.intro, D.guides.by.replace('{name}', 'Mia Chen')]) {
    assert.ok((await card.innerText()).includes(text), `card shows ${text}`)
  }
  await card.click()
  await s.page.locator('.tg-entry').first().waitFor()
  assert.deepEqual(await s.page.locator('.tg-day__title').allTextContents(), [1, 2, 3].map(n => D.dayN.replace('{n}', n)))
  assert.deepEqual(await s.page.locator('.tg-day').evaluateAll(ds => ds.map(d => d.querySelectorAll('.tg-entry').length)), [3, 3, 0])
  assert.ok((await s.page.locator('.page-head').innerText()).includes(D.guides.by.replace('{name}', 'Mia Chen')))
  const all = body + await s.page.content()
  for (const secret of [planId, owner[0], 'SECRET-77']) assert.ok(!all.includes(secret), `leaked ${secret}`)
  await shot(s.page, '4-guide-visitor')
  if (width === 390) {
    for (const b of await s.page.locator('.page-shell button').all()) assert.ok((await b.boundingBox()).height >= 44, 'tap target under 44px')
  }
  await s.page.evaluate(() => { document.documentElement.dataset.theme = document.documentElement.dataset.bsTheme = 'dark' })
  await shot(s.page, '5-guide-dark')
  await s.page.evaluate(() => { document.documentElement.dataset.theme = document.documentElement.dataset.bsTheme = 'light' })
  // A day button brings that day under the pinned strip, not behind it.
  await s.page.getByRole('navigation', { name: D.guides.jump }).getByRole('button').nth(1).click()
  await s.page.waitForTimeout(300)
  const [strip, title] = [await s.page.locator('.tp-days').boundingBox(), await s.page.locator('#day-2-title').boundingBox()]
  assert.ok(title.y >= strip.y + strip.height && title.y < VIEWPORTS[width].height, 'day 2 is in view')

  // Copying asks for an account and comes back to the same guide.
  await s.page.locator('.tg-entry__add').first().click()
  await s.page.waitForURL(/\/login\?next=/)
  await s.page.locator('input[autocomplete="username"], input[name="username"], #username').first().fill(reader[0])
  await s.page.locator('input[type="password"]').first().fill(reader[1])
  await s.page.locator('button[type="submit"]').click()
  await s.page.waitForURL(base + guidePath)
  await s.page.getByRole('button', { name: D.guides.merge, exact: true }).waitFor()
  await shot(s.page, '6-guide-member', true)

  const mine = `${T.mine} ${tag}`
  const mineId = await maker(s.context)(mine, 2, [[2, 'attraction', T.keep, '10:00', '', '', '']])
  const days = async id => {
    const { plan } = await (await s.context.request.get(`${base}/api/travel/plans/${id}`)).json()
    return Array.from({ length: plan.num_days }, (_, i) => plan.entries.filter(e => e.day_number === i + 1).map(e => e.name).sort())
  }
  const names = n => T.entries.filter(e => e[0] === n).map(e => e[2]).sort()
  const copy = s.page.getByRole('dialog')
  const submit = async () => { await copy.locator('button[type="submit"]').click(); await copy.waitFor({ state: 'detached' }) }

  // One day: a new day at the end.
  await s.page.getByRole('button', { name: D.guides.copyDay }).nth(1).click()
  await copy.locator('#tg-plan').selectOption({ label: mine })
  await copy.getByText(D.guides.appendDay.replace('{n}', 3)).waitFor()
  await shot(s.page, '7-copy-day')
  await submit()
  assert.deepEqual(await days(mineId), [[], [T.keep], names(2)])
  // One entry: onto a day that is there. The trip is remembered.
  await s.page.locator('.tg-entry__add').nth(1).click()
  await copy.locator('#tg-day').waitFor()
  assert.equal(await copy.locator('#tg-plan option:checked').textContent(), mine)
  assert.equal(await copy.locator('#tg-day option').count(), 3, 'only the days the trip has')
  assert.equal((await s.page.locator('.modal.show').boundingBox()).width, VIEWPORTS[width].width, 'the backdrop covers the page')
  await copy.locator('#tg-day').selectOption('1')
  await shot(s.page, '8-add-entry')
  await submit()
  assert.deepEqual(await days(mineId), [[T.entries[1][2]], [T.keep], names(2)])
  // The whole guide, into the same trip: after what is there.
  await s.page.getByRole('button', { name: D.guides.merge, exact: true }).click()
  await copy.getByText(D.guides.appendDays.replace('{from}', 4).replace('{to}', 6)).waitFor()
  await shot(s.page, '9-merge')
  await submit()
  assert.deepEqual(await days(mineId), [[T.entries[1][2]], [T.keep], names(2), names(1), names(2), []])
  // A trip that would pass 30 days says so and cannot be sent.
  await s.context.request.put(`${base}/api/travel/plans/${mineId}`, { data: { num_days: 28 } })
  await s.page.getByRole('button', { name: D.guides.merge, exact: true }).click()
  await copy.getByText((lang === 'zh' ? zh : en).errors.PLAN_FULL.replace('{max}', 30)).waitFor()
  assert.equal(await copy.locator('button[type="submit"]').isDisabled(), true)
  await s.page.keyboard.press('Escape')
  // The whole guide as a new trip, opened in the planner.
  await s.page.getByRole('button', { name: D.guides.copyAll }).click()
  await s.page.getByText(D.guides.copied).waitFor()
  await s.page.getByRole('button', { name: D.guide.open }).waitFor()
  const { plans } = await (await s.context.request.get(`${base}/api/travel/my`)).json()
  const fresh = plans.find(p => p.name === T.name && p.created_by === reader[0])
  assert.deepEqual(await days(fresh.id), [names(1), names(2), []])
  await s.page.goto(`${base}/travel`)
  await s.page.getByRole('link', { name: D.guides.tab }).waitFor()
  await shot(s.page, '10-my-trips')

  // Owner: a later edit stays private until the guide is updated.
  await a.context.request.put(`${base}/api/travel/plans/${planId}`, { data: { name: `${T.name} 2` } })
  await s.page.goto(base + guidePath)
  await s.page.getByRole('heading', { name: T.name, exact: true }).waitFor()
  await a.page.goto(`${base}/travel?join=${planId}`)
  await a.page.getByRole('button', { name: D.guide.isPublic }).click()
  await dialog.locator('#tg-city').waitFor()
  assert.equal(await dialog.locator('#tg-city').inputValue(), city, 'its city is one of the choices now')
  await dialog.getByText(D.guide.outdated.split('{date}')[1].trim(), { exact: false }).waitFor()
  await shot(a.page, '11-outdated')
  await dialog.locator('input[type="checkbox"]').check()
  await dialog.getByRole('button', { name: D.guide.update }).click()
  await dialog.getByText(D.guide.current.split('{date}')[1].trim(), { exact: false }).waitFor()
  await s.page.reload()
  await s.page.getByRole('heading', { name: `${T.name} 2` }).waitFor()
  await s.page.getByText('SECRET-77').waitFor()

  // Owner unpublishes: the guide is gone, the copies are not.
  await dialog.getByRole('button', { name: D.guide.stop }).click()
  await a.page.getByRole('dialog').locator('.btn-danger').click()
  await a.page.getByText(D.guide.stopped).waitFor()
  await s.page.reload()
  await s.page.getByRole('heading', { name: D.guides.goneTitle }).waitFor()
  await shot(s.page, '12-gone')
  assert.equal((await days(mineId)).length, 28)

  // The language switches in place. Signed out: an account would carry the
  // switch over to the run beside this one.
  const v = await open(width, lang)
  await v.page.goto(base + guidePath)
  await v.page.getByRole('heading', { name: D.guides.goneTitle }).waitFor()
  await v.page.evaluate(() => { window.__same = true })
  await v.page.locator('.lang-switch-btn').click()
  await v.page.getByText(lang === 'zh' ? 'English' : '中文', { exact: true }).click()
  await v.page.getByRole('heading', { name: (lang === 'zh' ? en : zh).travel.guides.goneTitle }).waitFor()
  assert.ok(await v.page.evaluate(() => window.__same), 'no reload')

  for (const [who, p] of [['owner', a], ['reader', s], ['visitor', v]]) {
    // The browser logs the one expected 404 itself.
    const errors = [...p.errors.pageerrors, ...p.errors.consoleErrors].filter(e => !/status of 404/.test(String(e)))
    assert.deepEqual(errors, [], `${who} ${tag}`)
    await p.context.close()
  }
  console.log(`PASS ${tag}`)
}

try {
  // The language is stored on the account and wins at sign-in, so it is set
  // first and the two languages take turns.
  for (const lang of ['zh', 'en']) {
    await (await open(390, lang, reader)).context.close()
    await Promise.all([390, 1440].map(width => run(width, lang)))
  }
} finally {
  await browser.close()
}
