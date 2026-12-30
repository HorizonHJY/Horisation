// Poker chip scorer in the browser: a whole night at /fun/poker. Setup, the
// blinds moving hand by hand, loans from the bank, a player leaving the table, the count,
// who gives whom, a miscount, a reload and both resets. No backend is used
// by the page except the friend list, read when players are picked from it;
// the mocked API signs the visitor in and serves two friends. 390 and 1440, zh
// and en, light and dark. Also checks that no money wording is on the page.
//
//   PLAYWRIGHT_MODULE=/abs/playwright-core/index.mjs CHROME_PATH=/abs/chrome \
//     [SHOT_DIR=/abs/outside/the/repo] node tests/poker-check.mjs
//
// Starts Vite itself unless TEST_URL is set. Exits 1 on any FAIL.
import { mkdirSync } from 'node:fs'
import path from 'node:path'
import {
  collectErrors, ensureServer, launchBrowser, loadPlaywright, mockApi, quietInit, switchLang,
} from './smoke-lib.mjs'
import { translate } from '../src/i18n/dict.js'

const SHOTS = process.env.SHOT_DIR
if (SHOTS) mkdirSync(SHOTS, { recursive: true })

let failed = false
const check = (name, ok, detail = '') => {
  console.log(`${ok ? 'PASS' : 'FAIL'}  ${name}${ok || !detail ? '' : `  (${detail})`}`)
  if (!ok) failed = true
}

// Wording a chips-only page must not carry, in either language.
const MONEY = /[$¥€£]|usd|dollar|cash|pay|venmo|zelle|美元|美金|人民币|付款|支付|转账|汇率|兑换|金额|[\d]\s*元/i

async function run(browser, base, { width, height, lang, theme }) {
  const tag = `${width}-${lang}-${theme}`
  const tr = (key, params) => translate(lang, `games.poker.${key}`, params)
  const context = await browser.newContext({ viewport: { width, height }, deviceScaleFactor: 2 })
  await mockApi(context)
  const FRIENDS = lang === 'zh'
    ? [{ username: 'login_a', display_name: '小明', display_name_raw: '小明', avatar_url: null }, { username: 'login_b', display_name: '老周', display_name_raw: '老周', remark: '牌友', avatar_url: null }]
    : [{ username: 'login_a', display_name: 'Amy', display_name_raw: 'Amy', avatar_url: null }, { username: 'login_b', display_name: 'Zed', display_name_raw: 'Zed', remark: 'Card buddy', avatar_url: null }]
  await context.route('**/api/friends/list', route => route.fulfill({ contentType: 'application/json', body: JSON.stringify({ ok: true, friends: FRIENDS }) }))
  const page = await context.newPage()
  const errors = collectErrors(page)
  await quietInit(page, lang, theme)
  await page.goto(`${base}/fun/poker`)
  await page.waitForSelector('.pk-page')

  /* What the screen shows, not a stitched full page: the phone's bottom bar
     and a toast are fixed, and a full-page capture would paint them over the
     middle of the content. `-end` is the same page scrolled to its foot. */
  const shot = async (name) => {
    if (!SHOTS) return
    await page.waitForSelector('.app-toast', { state: 'detached' })
    await page.evaluate(() => window.scrollTo(0, 0))
    await page.screenshot({ path: path.join(SHOTS, `${name}-${tag}.png`) })
    const more = await page.evaluate(() => document.documentElement.scrollHeight - window.innerHeight)
    if (more <= 8) return
    await page.evaluate(() => window.scrollTo(0, document.documentElement.scrollHeight))
    await page.screenshot({ path: path.join(SHOTS, `${name}-${tag}-end.png`) })
    await page.evaluate(() => window.scrollTo(0, 0))
  }
  const overflow = async (where) => {
    const wide = await page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth)
    check(`${tag} ${where}: no horizontal overflow`, wide <= 0, `${wide}px`)
  }
  const text = (sel) => page.$$eval(sel, els => els.map(e => e.textContent.trim()))
  const seats = () => text('.pk-seat__name')
  const tab = (i) => page.locator('.pk-tabs .radio').nth(i).click()
  const fill = async (locator, value) => { await locator.fill(String(value)) }

  check(`${tag} title`, (await text('h1.page-title'))[0] === tr('title'))
  check(`${tag} title has the page icon`, !!(await page.$('h1.page-title svg')))
  check(`${tag} start is disabled with nobody at the table`, await page.locator('.pk-foot .pk-main').isDisabled())
  await shot('01-empty')

  // Setup: stack 2000, blinds 10 / 20, four players in seat order.
  const fields = page.locator('.pk-fields .pk-num')
  await fill(fields.nth(0), 2000)
  await fill(fields.nth(1), 10)
  await fill(fields.nth(2), 20)
  const NAMES = lang === 'zh' ? ['小明', '阿杰', '大卫', '思思'] : ['Amy', 'Bo', 'Cy', 'Di']
  for (const n of NAMES) {
    await page.fill('#pk-name', n)
    await page.keyboard.press('Enter')
  }
  check(`${tag} four players, each on the starting stack`,
    JSON.stringify(await page.$$eval('.pk-row .pk-num', els => els.map(e => e.value))) === JSON.stringify(['2000', '2000', '2000', '2000']))
  await page.fill('#pk-name', NAMES[0])
  await page.keyboard.press('Enter')
  check(`${tag} a duplicate name is refused`, (await page.locator('.pk-row').count()) === 4)
  await page.fill('#pk-name', '')

  // Players from the friend list: display names, never logins. The friend
  // whose name is already at the table is left out and named; the other sits.
  await page.locator('.pk-add__friends').click()
  await page.waitForSelector('#pk-friends .bill-friends__row')
  check(`${tag} friend list shows display names only`,
    JSON.stringify(await text('#pk-friends .bill-friends__name')) === JSON.stringify(FRIENDS.map(f => f.remark || f.display_name))
    && !(await page.innerText('#pk-friends')).includes('login_'))
  await overflow('friend list')
  await shot('08-friends')
  await page.locator('#pk-friends input[type=search]').fill(FRIENDS[0].display_name)
  await overflow('friend search')
  check(`${tag} a search narrows the friend list`, await page.locator('#pk-friends .bill-friends__row').count() === 1)
  await page.locator('#pk-friends input[type=checkbox]').check()
  for (const mine of [FRIENDS[1].remark, FRIENDS[1].display_name]) {
    await page.locator('#pk-friends input[type=search]').fill(mine)
    check(`${tag} a search finds a remark and the name behind it: ${mine}`, (await text('#pk-friends .bill-friends__name')).join() === FRIENDS[1].remark)
  }
  await page.locator('#pk-friends input[type=search]').fill('')
  check(`${tag} a pick made in a search is kept`, await page.locator('#pk-friends input:checked').count() === 1)
  for (const box of await page.locator('#pk-friends input[type=checkbox]').all()) await box.check()
  await page.locator('#pk-friends .bill-friends__actions .btn-primary').click()
  check(`${tag} one friend seated, the name clash left out`,
    (await page.locator('.pk-row').count()) === 5 && (await text('.pk-row__name'))[4] === FRIENDS[1].display_name
    && (await text('.app-toast')).join('').includes(FRIENDS[0].display_name))
  check(`${tag} a friend starts on the stack like anyone else`, (await page.locator('.pk-row .pk-num').nth(4).inputValue()) === '2000')
  await page.locator('.pk-add__friends').click()
  await page.waitForSelector('#pk-friends .bill-friends__row')
  check(`${tag} a seated friend is not offered again`,
    JSON.stringify(await text('#pk-friends .bill-friends__name')) === JSON.stringify([FRIENDS[0].display_name]))
  await page.locator('#pk-friends .bill-friends__actions .btn-outline-secondary').click()
  check(`${tag} cancel closes the friend list`, !(await page.$('#pk-friends')))
  await page.locator('.pk-row').nth(4).locator('.pk-icon-btn').click()
  check(`${tag} a friend can be removed like a typed player`, (await page.locator('.pk-row').count()) === 4)
  // A player's own chips survive the stack being retyped digit by digit.
  await fill(page.locator('.pk-row .pk-num').nth(1), 500)
  await fields.nth(0).fill('')
  await fields.nth(0).pressSequentially('5000')
  check(`${tag} retyping the stack keeps a hand-set buy-in`,
    JSON.stringify(await page.$$eval('.pk-row .pk-num', els => els.map(e => e.value))) === JSON.stringify(['5000', '500', '5000', '5000']))
  await fill(page.locator('.pk-row .pk-num').nth(1), 2000)
  await fill(fields.nth(0), 2000)
  await overflow('setup')
  await shot('02-setup')

  // Game: hand 1, the button on seat 1.
  await page.locator('.pk-foot .pk-main').click()
  await page.waitForSelector('.pk-hand')
  check(`${tag} hand 1`, (await text('.pk-hand__no'))[0] === tr('handNo', { n: 1 }))
  check(`${tag} hand 1 seats`, JSON.stringify(await seats()) === JSON.stringify([NAMES[0], NAMES[1], NAMES[2]]), (await seats()).join(','))
  check(`${tag} blind sizes shown`, JSON.stringify(await text('.pk-seat__amt')) === JSON.stringify(['10', '20']))
  await page.locator('.pk-hand__actions .pk-main').click()
  check(`${tag} hand 2 seats move one on`, JSON.stringify(await seats()) === JSON.stringify([NAMES[1], NAMES[2], NAMES[3]]), (await seats()).join(','))
  await page.locator('.pk-hand__actions .btn').first().click()
  check(`${tag} previous undoes it`, (await text('.pk-hand__no'))[0] === tr('handNo', { n: 1 }) && (await seats())[0] === NAMES[0])
  await page.locator('.pk-hand__actions .pk-main').click()

  // Seat 4 borrows from the bank twice (one default stack, then 500 typed in,
  // 1,500 by mistake and taken back); seat 3 leaves the table.
  const row = (i) => page.locator('.pk-row--play').nth(i)
  const borrowN = async (i, amount) => {
    await row(i).locator('.pk-row__actions .btn').first().click()
    if (amount !== undefined) await fill(row(i).locator('.pk-borrow .pk-num'), amount)
    await row(i).locator('.pk-borrow .btn').first().click()
  }
  check(`${tag} no loans yet`, (await text('.pk-empty')).includes(tr('noLoans')))
  await borrowN(3)
  await borrowN(3, 1500)
  await row(3).locator('.pk-row__actions .btn').first().click()
  await row(3).locator('.pk-borrow .pk-num').fill('500')
  await page.keyboard.press('Enter')
  check(`${tag} each loan is a line: who and how many`,
    JSON.stringify(await page.$$eval('.pk-loans li', els => els.map(li => `${li.querySelector('.pk-loans__name').textContent}:${li.querySelector('strong').textContent}`)))
      === JSON.stringify([`${NAMES[3]}:2,000`, `${NAMES[3]}:1,500`, `${NAMES[3]}:500`]))
  await page.locator('.pk-loans li').nth(1).locator('.pk-icon-btn').click()
  check(`${tag} a loan entered by mistake can be taken back`, (await page.locator('.pk-loans li').count()) === 2)
  check(`${tag} starting chips and loans are shown apart, with the total`,
    (await row(3).locator('.pk-row__sub').textContent()).trim() === tr('startPlusLoans', { start: '2,000', loans: '2,500' })
    && (await row(3).locator('.pk-total').textContent()).trim() === '4,500')
  await row(3).locator('.pk-row__actions .btn').first().click()
  await fill(row(3).locator('.pk-borrow .pk-num'), 0)
  await row(3).locator('.pk-borrow .btn').first().click()
  check(`${tag} a loan of 0 is refused`, (await page.locator('.pk-loans li').count()) === 2)
  await row(3).locator('.pk-borrow .btn').nth(1).click()
  await row(2).locator('.pk-row__actions .btn').nth(1).click()
  check(`${tag} leaving the table does not change this hand`, JSON.stringify(await seats()) === JSON.stringify([NAMES[1], NAMES[2], NAMES[3]]), (await seats()).join(','))
  await page.locator('.pk-hand__actions .pk-main').click()
  check(`${tag} the next hand skips the player who left`, JSON.stringify(await seats()) === JSON.stringify([NAMES[3], NAMES[0], NAMES[1]]), (await seats()).join(','))
  await overflow('game')
  await shot('03-game')

  const small = await page.$$eval('.pk-page button, .pk-page input', els => els
    .filter(e => e.offsetParent && e.type !== 'radio')
    .map(e => { const r = e.getBoundingClientRect(); return { h: Math.round(r.height), w: Math.round(r.width), c: e.className } })
    .filter(r => r.h < 44 || r.w < 44))
  check(`${tag} every control is at least 44 px`, !small.length, JSON.stringify(small).slice(0, 300))

  // A reload keeps the night.
  await page.reload()
  await page.waitForSelector('.pk-hand')
  check(`${tag} a reload keeps the hand and the buy-ins`,
    (await text('.pk-hand__no'))[0] === tr('handNo', { n: 3 }) && (await seats())[0] === NAMES[3] && (await row(3).locator('.pk-total').textContent()).trim() === '4,500' && (await page.locator('.pk-loans li').count()) === 2)

  // Settle: 8,000 to start and 2,500 borrowed. Count them.
  await page.locator('.pk-foot .pk-main').click()
  await page.waitForSelector('.pk-row--settle')
  check(`${tag} nothing is worked out before the count`, !(await page.$('.pk-transfers')) && (await text('.pk-check strong'))[0] === tr('check.pending'))
  const finals = page.locator('.pk-row--settle .pk-num')
  const FINALS = [5200, 2800, 0, 2400]
  for (let i = 0; i < 4; i++) await fill(finals.nth(i), FINALS[i])
  check(`${tag} a miscount is named`, (await text('.pk-check strong'))[0] === tr('check.short', { n: '100' }), (await text('.pk-check strong'))[0])
  check(`${tag} a miscount carries a warning over the result`, (await text('.pk-warn')).length === 1)
  await shot('05-miscount')
  await fill(finals.nth(3), 2500)
  check(`${tag} settle shows starting chips with loans apart from chips held`,
    (await page.locator('.pk-row--settle').nth(3).locator('.pk-row__sub').textContent()).trim() === tr('startWithLoans', { n: '4,500', loans: '2,500' }))
  check(`${tag} the count adds up`, (await text('.pk-check strong'))[0] === tr('check.ok'))
  check(`${tag} no warning when it adds up`, (await text('.pk-warn')).length === 0)
  const nets = await text('.pk-rank .pk-net')
  check(`${tag} nets, winner first`, JSON.stringify(nets) === JSON.stringify(['+3,200', '+800', '−2,000', '−2,000']), nets.join(' '))
  const who = await page.$$eval('.pk-transfers li', els => els.map(li => {
    const [from, to] = [...li.querySelectorAll('.pk-transfers__who > span')].map(s => s.textContent)
    return `${from}>${to}:${li.querySelector('strong').textContent}`
  }))
  const n = (v) => tr('chipsN', { n: v })
  const want = [
    `${NAMES[2]}>${NAMES[0]}:${n('2,000')}`,
    `${NAMES[3]}>${NAMES[0]}:${n('1,200')}`,
    `${NAMES[3]}>${NAMES[1]}:${n('800')}`,
  ]
  check(`${tag} who gives whom`, JSON.stringify(who) === JSON.stringify(want), who.join(' '))
  await overflow('settle')
  await shot('04-settle')

  // Chips only, everywhere on the page, in all three tabs.
  const seen = [await page.innerText('.pk-page')]
  await tab(1); seen.push(await page.innerText('.pk-page'))
  await tab(0); seen.push(await page.innerText('.pk-page'))
  const hit = seen.join('\n').match(MONEY)
  check(`${tag} no money wording on any tab`, !hit, hit ? hit[0] : '')
  await fill(page.locator('.pk-fields .pk-num').nth(0), 3000)
  check(`${tag} a new stack mid-game leaves chips already bought`,
    JSON.stringify(await page.$$eval('.pk-row .pk-num', els => els.map(e => e.value))) === JSON.stringify(['2000', '2000', '2000', '2000']))
  await fill(page.locator('.pk-fields .pk-num').nth(0), 2000)
  check(`${tag} a started game cannot drop a player from setup`, (await page.locator('.pk-icon-btn').count()) === 0)

  // Switching language in Settings, no reload: the copy changes, the table stays.
  const other = lang === 'zh' ? 'en' : 'zh'
  await switchLang(page, other)
  await page.waitForFunction((want) => document.querySelector('h1.page-title')?.textContent === want, translate(other, 'games.poker.title'))
  check(`${tag} language switch keeps the table`, (await page.locator('.pk-row').count()) === 4 && (await text('.pk-row__name'))[0] === NAMES[0])
  await shot('07-switched')

  // Same players again, then clear everything.
  await tab(2)
  await page.locator('.pk-foot--row .btn').nth(1).click()
  await page.waitForSelector('[role="dialog"]')
  await shot('06-confirm')
  await page.locator('[role="dialog"] .modal-footer .btn').last().click()
  await page.waitForSelector('.pk-fields')
  check(`${tag} same players again: four players back on one stack`,
    JSON.stringify(await page.$$eval('.pk-row .pk-num', els => els.map(e => e.value))) === JSON.stringify(['2000', '2000', '2000', '2000']))
  await page.locator('.pk-foot .pk-main').click()
  await page.waitForSelector('.pk-hand')
  await page.locator('.pk-foot .pk-main').click()
  await page.locator('.pk-foot--row .btn').nth(2).click()
  await page.waitForSelector('[role="dialog"]')
  await page.locator('[role="dialog"] .modal-footer .btn').last().click()
  await page.waitForSelector('.pk-fields')
  check(`${tag} clear everything empties the table`, (await page.locator('.pk-row').count()) === 0)

  const all = [...errors.pageerrors, ...errors.consoleErrors]
  check(`${tag} no page errors`, !all.length, all.join(' | ').slice(0, 400))
  await context.close()
}

const { chromium } = await loadPlaywright()
const server = await ensureServer()
const browser = await launchBrowser(chromium)
try {
  for (const c of [
    { width: 390, height: 844, lang: 'zh', theme: 'light' },
    { width: 1440, height: 900, lang: 'zh', theme: 'light' },
    { width: 390, height: 844, lang: 'en', theme: 'dark' },
    { width: 1440, height: 900, lang: 'en', theme: 'light' },
    { width: 1440, height: 900, lang: 'zh', theme: 'dark' },
  ]) await run(browser, server.base, c)
} finally {
  await browser.close()
  await server.stop()
}
process.exit(failed ? 1 : 0)
