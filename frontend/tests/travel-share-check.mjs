// A trip made public, read by a stranger, copied by a member, taken back.
//
// Nothing is mocked: it needs a running LOCAL instance serving the built app
// and two test accounts on it.
//
//   TEST_URL            the instance, e.g. http://127.0.0.1:5461
//                       (the owner's display name must be "Mia Chen")
//   TS_ACCOUNTS         JSON file {"owner name": "password", "reader name": "password"}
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
const out = process.env.SHOT_DIR || path.join(os.tmpdir(), 'travel-share-shots')
await fs.mkdir(out, { recursive: true })
const { chromium } = await loadPlaywright()
const browser = await launchBrowser(chromium)

const TRIP = {
  zh: {
    name: '京都三日慢慢走', entries: [
      [1, 'transport', '关西机场到京都站', '09:30', '11:00', '京都府京都市下京区東塩小路町', '订单号 SECRET-77'],
      [1, 'lunch', '锦市场吃小吃', '12:00', '13:30', '京都市中京区錦小路通', '玉子烧排队半小时，值得。'],
      [1, 'attraction', '清水寺', '15:00', '17:30', '京都市東山区清水1丁目294', ''],
      [2, 'hiking', '伏见稻荷大社，走到山顶再下来', '07:00', '10:00', '京都市伏見区深草藪之内町68', '早上七点前到，人少。'],
      [2, 'dinner', '先斗町晚饭', '18:30', '', '', ''], [2, 'leisure', '鸭川边散步', '', '', '', '']],
  },
  en: {
    name: 'Kyoto, three slow days', entries: [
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
    await context.request.patch(`${base}/api/auth/me/settings`, { data: { lang } })
  }
  const page = await context.newPage()
  page.setDefaultTimeout(12_000)
  await quietInit(page, lang)
  return { context, page, errors: collectErrors(page) }
}

async function fits(page, label) {
  const over = await page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth)
  assert.ok(over <= 0, `${label}: ${over}px sideways overflow`)
}

async function run(width, lang) {
  const D = (lang === 'zh' ? zh : en).travel
  const tag = `${width}-${lang}`
  const shot = async (page, name, fullPage = false) => {
    await page.mouse.move(0, 0)
    await page.waitForTimeout(400)   // let button and dialog transitions finish
    await page.screenshot({ path: path.join(out, `${name}-${tag}.png`), fullPage })
  }
  const a = await open(width, lang, owner)
  const post = async (url, data) => (await a.context.request.post(`${base}/api/travel/${url}`, { data })).json()
  const { plan } = await post('plans', { name: TRIP[lang].name })
  await a.context.request.put(`${base}/api/travel/plans/${plan.id}`, { data: { num_days: 3 } })
  for (const [day_number, type, name, time_start, time_end, address, notes] of TRIP[lang].entries) {
    assert.ok((await post(`plans/${plan.id}/entries`, { day_number, type, name, time_start, time_end, address, notes })).ok)
  }

  // Owner: open the dialog, make it public.
  await a.page.goto(`${base}/travel?join=${plan.id}`)
  await a.page.getByRole('button', { name: D.share.open }).click()
  const dialog = a.page.getByRole('dialog')
  await dialog.waitFor()
  await shot(a.page, 'owner-1-private')
  await dialog.getByRole('button', { name: D.share.start, exact: true }).click()
  const link = await dialog.getByLabel(D.share.link).inputValue()
  assert.match(link, new RegExp(`^${base}/travel/shared/[A-Z2-9]{20}$`))
  assert.ok(!link.includes(plan.id))
  await shot(a.page, 'owner-2-public')
  await fits(a.page, 'owner dialog')

  // Stranger: reads by day, no notes, nothing to edit, nothing private.
  const s = await open(width, lang)
  let body = ''
  s.page.on('response', async r => { if (r.url().includes('/api/travel/')) body += await r.text().catch(() => '') })
  await s.page.goto(link)
  await s.page.locator('.ts-entry').first().waitFor()
  assert.equal(new URL(s.page.url()).pathname, new URL(link).pathname, 'no bounce to sign-in')
  assert.deepEqual(await s.page.locator('.ts-day__title').allTextContents(), [1, 2, 3].map(n => D.dayN.replace('{n}', n)))
  assert.deepEqual(await s.page.locator('.ts-day').evaluateAll(ds => ds.map(d => d.querySelectorAll('.ts-entry').length)), [3, 3, 0])
  assert.equal(await s.page.locator('main input, .page-shell input, .page-shell textarea').count(), 0)
  const all = body + await s.page.content()
  for (const secret of [plan.id, owner[0], 'SECRET-77']) assert.ok(!all.includes(secret), `leaked ${secret}`)
  assert.ok((await s.page.locator('.page-head').innerText()).includes(D.shared.by.replace('{name}', 'Mia Chen')), 'says who shared it')
  await fits(s.page, 'public page')
  await shot(s.page, 'public', true)
  if (width === 390) {
    for (const b of await s.page.locator('.page-shell button').all()) assert.ok((await b.boundingBox()).height >= 44, 'tap target under 44px')
  }
  await s.page.evaluate(() => { document.documentElement.dataset.theme = document.documentElement.dataset.bsTheme = 'dark' })
  await shot(s.page, 'public-dark')
  await s.page.evaluate(() => { document.documentElement.dataset.theme = document.documentElement.dataset.bsTheme = 'light' })
  // A day button brings that day under the pinned strip, not behind it.
  await s.page.getByRole('navigation', { name: D.shared.jump }).getByRole('button').nth(2).click()
  await s.page.waitForTimeout(300)
  const [strip, title] = [await s.page.locator('.tp-days').boundingBox(), await s.page.locator('#day-3-title').boundingBox()]
  assert.ok(title.y >= strip.y + strip.height && title.y < VIEWPORTS[width].height, 'day 3 is in view')

  // Notes appear once the owner shows them.
  await Promise.all([a.page.waitForResponse(r => r.url().endsWith('/share')), dialog.getByLabel(D.share.showNotes).click()])
  assert.equal(await dialog.getByLabel(D.share.showNotes).evaluate(el => el === document.activeElement), true, 'saving keeps the focus')
  await s.page.reload()
  await s.page.getByText('SECRET-77').waitFor()

  // Adding asks for an account and comes back to the same trip.
  await s.page.locator('.ts-entry__add').first().click()
  await s.page.waitForURL(/\/login\?next=/)
  await s.page.locator('input[autocomplete="username"], input[name="username"], #username').first().fill(reader[0])
  await s.page.locator('input[type="password"]').first().fill(reader[1])
  await s.page.locator('button[type="submit"]').click()
  await s.page.waitForURL(link)

  // One entry into a trip of the reader's own.
  await s.page.locator('.ts-entry__add').nth(3).click()
  const add = s.page.getByRole('dialog')
  await add.locator('#ts-plan').selectOption('new')
  await add.locator('#ts-name').fill(`Mine ${tag}`)
  await add.locator('button[type="submit"]').click()
  await add.waitFor({ state: 'detached' })
  // The next one remembers the trip and can open a new day.
  await s.page.locator('.ts-entry__add').nth(4).click()
  await add.locator('#ts-day').waitFor()
  assert.equal(await add.locator('#ts-plan option:checked').textContent(), `Mine ${tag}`)
  assert.equal(await add.locator('#ts-day').inputValue(), '2')
  assert.equal((await s.page.locator('.modal.show').boundingBox()).width, VIEWPORTS[width].width, 'the backdrop covers the page')
  await shot(s.page, 'add-entry')
  await add.locator('button[type="submit"]').click()
  await add.waitFor({ state: 'detached' })

  // The whole trip, opened in the planner as the reader's own.
  await s.page.getByRole('button', { name: D.shared.copyAll }).click()
  await s.page.getByText(TRIP[lang].name).first().waitFor()
  await s.page.getByRole('button', { name: D.share.open }).waitFor()
  await s.page.getByText(D.shared.copied).waitFor()
  await shot(s.page, 'copied')
  const { plans } = await (await s.context.request.get(`${base}/api/travel/my`)).json()
  for (const [name, days] of [[TRIP[lang].name, 3], [`Mine ${tag}`, 2]]) {
    assert.ok(plans.some(p => p.name === name && p.num_days === days && p.created_by === reader[0]), name)
  }

  // Owner stops sharing: the old link is dead.
  await dialog.getByRole('button', { name: D.share.stop }).click()
  await a.page.getByRole('dialog').locator('.btn-danger').click()
  await a.page.getByText(D.share.stopped).waitFor()
  const late = await open(width, lang)
  await late.page.goto(link)
  await late.page.getByRole('heading', { name: D.shared.goneTitle }).waitFor()
  await shot(late.page, 'gone')

  // The language switches in place.
  if (lang === 'en') {
    await late.page.evaluate(() => { window.__same = true })
    await late.page.locator('.lang-switch-btn').click()
    await late.page.getByText('中文', { exact: true }).click()
    await late.page.getByRole('heading', { name: zh.travel.shared.goneTitle }).waitFor()
    assert.ok(await late.page.evaluate(() => window.__same), 'no reload')
  }
  for (const [who, p] of [['owner', a], ['stranger', s], ['late', late]]) {
    assert.deepEqual([...p.errors.pageerrors, ...p.errors.consoleErrors], [], `${who} ${tag}`)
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
