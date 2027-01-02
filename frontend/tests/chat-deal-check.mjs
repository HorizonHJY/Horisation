// The bar on top of a private chat: reserve, mark sold, review, undo a sale; as
// the seller and as the buyer; then sharing one of my listings. On a phone and
// a desktop, light and dark.
// Mocked API (chat-fixtures.mjs) and socket (fake-socket-io.js).
// Env: PLAYWRIGHT_MODULE, TEST_URL, SHOT_DIR as in smoke-lib.mjs; BROWSER=chromium|webkit
import fs from 'node:fs/promises'
import path from 'node:path'
import os from 'node:os'
import { ensureServer, launchBrowser, loadPlaywright, quietInit, sleep } from './smoke-lib.mjs'
import { mockChat } from './chat-fixtures.mjs'

const BROWSER = process.env.BROWSER || 'chromium'
const OUT = path.resolve(process.env.SHOT_DIR || path.join(os.tmpdir(), 'chat-deal'), `deal-${BROWSER}`)
await fs.mkdir(OUT, { recursive: true })
const pw = await loadPlaywright()
const { base, stop } = await ensureServer()
const browser = await launchBrowser(pw[BROWSER] || pw.default[BROWSER])
let passed = 0
const failures = []

for (const { name, width, height, touch, theme, lang } of [
  { name: 'iphone', width: 390, height: 844, touch: true, theme: 'light', lang: 'zh' },
  { name: 'iphone-small-dark', width: 320, height: 568, touch: true, theme: 'dark', lang: 'en' },
  { name: 'desktop', width: 1440, height: 900, touch: false, theme: 'light', lang: 'zh' },
]) {
  const check = (ok, what) => { if (ok) passed++; else failures.push(`${BROWSER} ${name}: ${what}`) }
  const context = await browser.newContext({ viewport: { width, height }, hasTouch: touch, isMobile: touch, deviceScaleFactor: touch ? 2 : 1, serviceWorkers: 'block' })
  const mock = await mockChat(context)
  const page = await context.newPage()
  page.setDefaultTimeout(8000)
  const errors = []
  page.on('console', m => { if (m.type() === 'error' && !/Failed to load resource|interactive-widget/.test(m.text())) errors.push(m.text()) })
  page.on('pageerror', e => errors.push(String(e)))
  await quietInit(page, lang, theme)
  const shot = (what) => page.screenshot({ path: path.join(OUT, `${name}-${what}.png`) })
  const press = (sel) => touch ? sel.tap() : sel.click()
  const bar = page.locator('.fr-deal')
  const first = bar.first()
  const reviewCard = page.locator('.fr-msg', { has: page.locator('.fr-reserved-card .fa-star') }).last()
  const cardButton = page.locator('.fr-reserved-card + .fr-interest-actions button')
  const said = lang === 'zh' ? { mine: '你已评价对方', theirs: '对方已评价你', both: '双方都已评价', preview: '已评价：' }
    : { mine: 'You left a review', theirs: 'You got a review', both: 'Both reviewed', preview: 'Reviewed: ' }
  const button = (n) => first.locator('.btn').nth(n)
  const confirm = () => press(page.locator('.modal-footer .btn').last())
  const done = (action) => mock.calls.filter(c => c[1].endsWith(`/${action}`))
  const receive = (event, m) => page.evaluate(([event, m]) => window.__hzFakeSocket.receive(event, m), [event, m])
  const open = async (who) => {
    if (width < 1024 && await page.locator('.fr-back:visible').count()) await press(page.locator('.fr-back:visible'))
    await press(page.locator('.fr-conv', { hasText: who }).last())
    await page.waitForSelector('.fr-msgs .fr-msg')
  }
  // Title, item and buttons only, and the item has the same space above and below.
  const plain = (what) => page.locator('.modal-body').evaluate(body => {
    const [b, p] = [body, body.firstElementChild].map(el => el.getBoundingClientRect())
    return { only: body.children.length === 1, above: p.top - b.top, below: b.bottom - p.bottom }
  }).then(({ only, above, below }) => check(only && Math.abs(above - below) <= 1, `the ${what} dialog has more than the item, or a gap under it (${above} / ${below})`))
  const reviewing = () => page.waitForSelector('.modal .mk-review')

  try {
    await page.goto(base + '/friends', { waitUntil: 'networkidle' })

    // ── Seller: Leo asked about three things; the lamp is held for Mia ──
    await open('攀岩搭子')
    await first.locator('.fr-deal__more').waitFor()
    check(await bar.count() === 1 && (await first.textContent()).includes('实木书桌'), 'the bar does not show the latest item only')
    check((await first.locator('.fr-deal__more').textContent()).includes('+1'), 'the other item is not counted, or the one held for Mia is')
    if (touch) check(await first.locator('.btn').evaluateAll(b => b.every(x => x.getBoundingClientRect().height >= 44)), 'a button is under 44px')
    check(await page.evaluate(() => document.documentElement.scrollWidth <= document.documentElement.clientWidth), 'the page is wider than the screen')
    check(await first.evaluate(el => el.scrollWidth <= el.clientWidth && el.querySelector('b').clientWidth >= 48), 'the bar does not fit, or leaves no room for the title')
    await sleep(200)
    await shot('1-seller')
    await press(first.locator('.fr-deal__more'))
    await bar.nth(1).waitFor()
    check(await bar.count() === 2, 'the other item does not show')
    check(!(await bar.allTextContents()).join().includes('落地灯'), 'an item held for someone else can be sold here')
    await shot('2-two-items')
    await press(first.locator('.fr-deal__more'))

    const before = await first.boundingBox()
    await press(button(0))
    await first.locator('.fr-chip--good').waitFor()
    check(done('reserve').length === 1 && done('reserve')[0][2].buyer === 'leo', 'reserve is not sent for Leo')
    check(await first.locator('.btn').count() === 1, 'a held item can be reserved again')
    check((await first.boundingBox()).height === before.height, 'the bar changes height when the item is held')
    await shot('3-reserved')

    // Sold: asks first, and a cancelled question changes nothing.
    await press(button(0))
    await page.waitForSelector('.modal-footer')
    await plain('sold')
    await shot('4-confirm-sold')
    await page.keyboard.press('Escape')
    check(done('sold').length === 0, 'Escape sold the item')
    await press(button(0))
    await page.waitForSelector('.modal-footer')
    await page.locator('.modal-footer .btn').last().dblclick()       // an impatient second tap
    await reviewing()
    check(done('sold').length === 1 && done('sold')[0][2].buyer === 'leo', `sold was sent ${done('sold').length} times`)
    check(await page.locator('.modal').count() === 1, 'two dialogs are open')
    if (touch) check(await page.locator('.mk-review__star').evaluateAll(b => b.every(x => x.getBoundingClientRect().height >= 44)), 'a star is under 44px')
    await sleep(200)
    await shot('5-review')
    await page.keyboard.press('Escape')                               // later
    await receive('chat_message', mock.answer('GET', '/api/friends/leo/history').messages.at(-1))
    await page.locator('.fr-reserved-card').last().waitFor()
    await sleep(200)
    await shot('6-sold')
    check(await first.locator('.btn').count() === 2, 'after the sale there is no undo and review')

    // A sale by mistake.
    await press(button(0))
    await page.waitForSelector('.modal-footer')
    await plain('undo')
    await shot('7-confirm-undo')
    await confirm()
    await page.waitForFunction(() => !document.querySelector('.modal') && !document.querySelector('.fr-deal .fr-chip'))
    check(done('restore').length === 1, 'the sale is not undone')
    await receive('chat_message', mock.answer('GET', '/api/friends/leo/history').messages.at(-1))
    await page.locator('.fr-deal-note').waitFor()
    await sleep(200)
    await shot('8-undone')

    // Sold elsewhere meanwhile: the refusal shows, and the row goes.
    mock.listings.desk.status = 'sold'
    await press(button(1))
    await page.waitForSelector('.modal-footer')
    await confirm()
    await page.waitForFunction(() => !document.querySelector('.modal') && !document.querySelector('.fr-deal')?.textContent.includes('实木书桌'))
    check(await page.locator('.modal').count() === 0, 'a refused sale asks for a review')

    // The chair, and this time the review goes out.
    await press(button(1))
    await page.waitForSelector('.modal-footer')
    await confirm()
    await reviewing()
    await press(page.locator('.mk-review__star').nth(3))
    await press(page.locator('.mk-review button[type=submit]'))
    await page.waitForSelector('.modal', { state: 'detached' })
    check(done('review').length === 1 && done('review')[0][2].rating === 4, 'the review is not sent')
    await page.waitForSelector('.fr-deal', { state: 'detached' })
    await receive('chat_message', mock.answer('GET', '/api/friends/leo/history').messages.at(-1))
    await reviewCard.waitFor()
    check((await reviewCard.textContent()).includes(said.mine) && await cardButton.count() === 0, 'my review shows no card, or asks me for another one')
    await sleep(200)
    await shot('9-i-reviewed')
    if (width < 1024) await press(page.locator('.fr-back:visible'))
    check((await page.locator('.fr-conv', { hasText: '攀岩搭子' }).allTextContents()).some(row => row.includes(said.preview)), 'the chat list does not name the review')

    // ── Buyer: Mia marks her bike sold to me while the chat is open ──
    await open('Mia')
    await sleep(200)
    check(await bar.count() === 0, 'an item that no card in this chat is about shows')
    const { deal, message } = mock.sell('bike', 'horizon')
    await receive('chat_message', { ...message, sender: 'mia' })
    await receive('deal_review_pending', { deal_id: deal.id })
    await first.waitFor()
    check((await first.textContent()).includes('城市自行车') && await first.locator('.btn').count() === 1, 'the buyer does not get just the review button')
    await sleep(200)
    await shot('10-buyer')

    // Mia reviews first: her card opens the same form as the bar, until the sale is undone.
    await receive('chat_message', mock.theyReview(deal.id))
    await cardButton.waitFor()
    mock.restore('bike')
    await receive('deal_review_pending', { deal_id: deal.id })
    await cardButton.waitFor({ state: 'detached' })
    mock.sell('bike', 'horizon')
    await receive('deal_review_pending', { deal_id: deal.id })
    await cardButton.waitFor()
    check((await reviewCard.textContent()).includes(said.theirs), 'the card does not say that she reviewed')
    if (touch) check((await cardButton.boundingBox()).height >= 44, 'the review button on the card is under 44px')
    await sleep(200)
    check(await cardButton.evaluate(el => el.getBoundingClientRect().bottom <= el.closest('.fr-msgs').getBoundingClientRect().bottom), 'the review button on the card is below the fold')
    await shot('11-they-reviewed')
    await press(cardButton)
    await reviewing()
    await press(page.locator('.mk-review button[type=submit]'))
    await page.waitForSelector('.modal', { state: 'detached' })
    check(done('review').at(-1)[1].includes(deal.id), 'the card reviews another deal')
    await page.waitForSelector('.fr-deal', { state: 'detached' })
    check(await cardButton.count() === 0, 'her card still asks for the review I left')
    await receive('chat_message', mock.answer('GET', '/api/friends/mia/history').messages.at(-1))
    await page.waitForFunction(text => [...document.querySelectorAll('.fr-reserved-card')].at(-1).textContent.includes(text), said.both)
    await sleep(200)
    await shot('12-both-reviewed')

    // Another sale, reviewed on another device while the form is open.
    mock.listings.bike.status = 'active'
    const again = mock.sell('bike', 'horizon').deal
    await receive('deal_review_pending', { deal_id: again.id })
    await first.waitFor()
    await press(button(0))
    await reviewing()
    mock.answer('POST', `/api/market/deals/${again.id}/review`, {})    // reviewed on another device
    await press(page.locator('.mk-review button[type=submit]'))
    await page.waitForSelector('.mk-review .text-danger')
    check((await page.locator('.mk-review .text-danger').textContent()).length > 2, 'a second review says nothing')
    await page.keyboard.press('Escape')
    await page.waitForSelector('.modal', { state: 'detached' })
    check(await page.locator('.fr-msgs').isVisible(), 'Escape closes the chat behind the dialog')
    await page.waitForSelector('.fr-deal', { state: 'detached' })

    // ── I put one of my listings in the chat ──
    const shared = page.locator('.fr-msg .invite-card')
    const pick = async () => {
      await press(page.locator('.fr-compose__plus'))
      await page.waitForSelector('.fr-plus-wrap.is-open')
      await sleep(350)
      await shot('13-menu')
      await press(page.locator('.fr-plus-menu__item', { has: page.locator('.fa-tag') }))
      await page.waitForSelector('.invite-dialog :is(.bill-friends__row, .bill-friends__msg)')
    }
    for (const id of ['desk', 'chair']) mock.listings[id].status = 'active'
    await pick()
    const offered = await page.locator('.invite-dialog .bill-friends__row').allTextContents()
    check(offered.length === 2 && !offered.join().includes('落地灯'), `the picker offers more than what is for sale: ${offered}`)
    const send = page.locator('.invite-dialog .btn-primary')
    check(await send.isDisabled(), 'nothing is picked and it can be sent')
    await press(page.locator('.invite-dialog .bill-friends__row').first())
    await shot('14-pick')
    mock.listings.desk.status = mock.listings.chair.status = 'sold'      // sold on another device
    await press(send)
    await page.waitForSelector('.invite-dialog [role=alert]')
    mock.listings.desk.status = mock.listings.chair.status = 'active'
    await press(send)
    await page.waitForSelector('.invite-dialog', { state: 'detached' })
    const [, path_, sent] = done('share').at(-1)
    check(sent.to === 'mia' && await shared.count() === 1, 'the card is not sent to Mia, or not shown once')
    const id = path_.split('/').at(-2), item = mock.listings[id]
    await receive('chat_message', mock.answer('GET', '/api/friends/mia/history').messages.at(-1))
    await sleep(200)
    check(await shared.count() === 1, 'the echo shows the card twice')
    check((await shared.textContent()).includes(item.title) && await shared.getAttribute('href') === `/market/l/${id}`, 'the card does not name the listing or open it')
    check((await first.textContent()).includes(item.title), 'the bar does not pick up the shared listing')
    check(await page.evaluate(() => document.documentElement.scrollWidth <= document.documentElement.clientWidth), 'the card makes the page wider than the screen')
    await shot('15-shared')
    item.status = 'sold'
    await sleep(3200)                                                   // it asks again after 3 s at the earliest
    await page.evaluate(() => document.dispatchEvent(new Event('visibilitychange')))
    await shared.locator('.is-off').waitFor()
    await sleep(200)
    await shot('16-shared-sold')
    for (const l of Object.values(mock.listings)) l.status = 'sold'
    await pick()
    check(await page.locator('.invite-dialog a[href="/market?tab=create"]').count() === 1, 'with nothing for sale there is no way to post')
    await shot('17-none')
    await page.keyboard.press('Escape')
    await page.waitForSelector('.invite-dialog', { state: 'detached' })
    if (width < 1024) await press(page.locator('.fr-back:visible'))
    check((await page.locator('.fr-conv', { hasText: 'Mia' }).allTextContents()).some(row => row.includes(item.title)), 'the chat list does not name the shared listing')
  } catch (e) {
    failures.push(`${BROWSER} ${name}: stopped: ${e.message.split('\n')[0]}`)
    await shot('failed').catch(() => {})
  }
  check(errors.length === 0, `console: ${errors.slice(0, 3).join(' | ')}`)
  await context.close()
}

await browser.close()
await stop()
const annotate = (kind, text) => console.log(process.env.GITHUB_ACTIONS ? `::${kind}::${text}` : text)
for (const f of failures) annotate('error', f)
annotate('notice', `chat-deal ${BROWSER}: ${passed} passed, ${failures.length} failed`)
process.exit(failures.length ? 1 : 0)
