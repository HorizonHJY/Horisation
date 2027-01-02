// Chats: the list's three sections, clearing a private chat, quotes, reactions, recall,
// pasting and copying a picture, and the long press, on an iPhone-sized touch page and on a desktop, light and dark. The iOS app is
// the same site in a WebView, so this runs in Chromium and in WebKit (CI:
// .github/workflows/chat-check.yml); it is the gate for "a web change must not
// break the chat in the app". A real iPhone is still a separate check.
//
// Mocked API (chat-fixtures.mjs) and socket (fake-socket-io.js).
// Env: PLAYWRIGHT_MODULE, TEST_URL, SHOT_DIR as in smoke-lib.mjs; BROWSER=chromium|webkit
import fs from 'node:fs/promises'
import path from 'node:path'
import os from 'node:os'
import { ensureServer, launchBrowser, loadPlaywright, quietInit, sleep } from './smoke-lib.mjs'
import { ME, mockChat } from './chat-fixtures.mjs'

const BROWSER = process.env.BROWSER || 'chromium'
const OUT = path.resolve(process.env.SHOT_DIR || path.join(os.tmpdir(), 'chat-actions'), BROWSER)
await fs.mkdir(OUT, { recursive: true })
const pw = await loadPlaywright()
const { base, stop } = await ensureServer()
const browser = await launchBrowser(pw[BROWSER] || pw.default[BROWSER])
let passed = 0
const failures = []
const LONG = 121      // the long message from Mia
const PICTURE = await fs.readFile(new URL('../public/places/trail.webp', import.meta.url))
const MINE = 122      // my short answer, quoted by the message pushed below

for (const { name, width, height, touch, theme, lang } of [
  { name: 'iphone', width: 390, height: 844, touch: true, theme: 'light', lang: 'zh' },
  { name: 'iphone-dark', width: 390, height: 844, touch: true, theme: 'dark', lang: 'en' },
  { name: 'ipad', width: 834, height: 1112, touch: true, theme: 'light', lang: 'zh' },
  { name: 'desktop', width: 1440, height: 900, touch: false, theme: 'light', lang: 'zh' },
  { name: 'desktop-dark', width: 1440, height: 900, touch: false, theme: 'dark', lang: 'en' },
]) {
  const check = (ok, what) => { if (ok) passed++; else failures.push(`${BROWSER} ${name}: ${what}`) }
  const context = await browser.newContext({ viewport: { width, height }, hasTouch: touch, isMobile: touch, deviceScaleFactor: touch ? 2 : 1,
    serviceWorkers: 'block' })   // in WebKit, requests after the site's worker takes over skip the mock below
  const mock = await mockChat(context)
  // The picture host is another site, as in production: it allows CORS only for a request that says where it comes from.
  await context.route('https://pics.test/**', route => {
    const origin = route.request().headers().origin
    return route.fulfill({ contentType: 'image/webp', body: PICTURE, headers: origin ? { 'Access-Control-Allow-Origin': origin } : {} })
  })
  let uploads = 0, uploadWorks = false
  await context.route('**/api/friends/chat/upload', route => {
    uploads++
    return route.fulfill({ contentType: 'application/json', body: JSON.stringify(uploadWorks ? { ok: true, url: 'https://pics.test/chat/new.webp' } : { ok: false }) })
  })
  if (BROWSER === 'chromium') await context.grantPermissions(['clipboard-read', 'clipboard-write'])
  const page = await context.newPage()
  page.setDefaultTimeout(8000)
  const errors = []
  page.on('console', m => { if (m.type() === 'error' && !/Failed to load resource|interactive-widget/.test(m.text())) errors.push(m.text()) })
  page.on('pageerror', e => errors.push(String(e)))
  await quietInit(page, lang, theme)
  const shot = (what) => page.screenshot({ path: path.join(OUT, `${name}-${what}.png`) })
  const fits = async (where) => check(await page.evaluate(() => document.documentElement.scrollWidth <= document.documentElement.clientWidth), `${where}: the page is wider than the screen`)
  const bubble = (id) => page.locator(`#fr-msg-${id}`)
  const press = (sel) => touch ? sel.tap() : sel.click()

  /** A finger on the bubble for `ms`, `drift` px lower at the end. Real input in Chromium; WebKit's driver has only taps, so events there. */
  const finger = async (target, { ms = 650, drift = 0 } = {}) => {
    await target.scrollIntoViewIfNeeded()
    const b = await target.boundingBox()
    const x = b.x + Math.min(24, b.width / 2), y = b.y + 14
    if (BROWSER === 'chromium') {
      const cdp = await context.newCDPSession(page)
      const send = (type, dy = 0) => cdp.send('Input.dispatchTouchEvent', { type, touchPoints: type === 'touchEnd' ? [] : [{ x, y: y + dy }] })
      await send('touchStart')
      for (let dy = 8; dy <= drift; dy += 8) await send('touchMove', -dy)
      await sleep(ms)
      await send('touchEnd')
      await cdp.detach()
    } else {
      // As on iOS, a touchend that nobody prevented is followed by a click under the finger.
      const send = (type, dy = 0) => target.evaluate((el, [type, x, y]) => {
        const e = new Event(type, { bubbles: true, cancelable: true })
        e.touches = type === 'touchend' ? [] : [{ clientX: x, clientY: y }]
        if (el.dispatchEvent(e) && type === 'touchend') el.click()
      }, [type, x, y - dy])
      await send('touchstart')
      if (drift) await send('touchmove', drift)
      await sleep(ms)
      await send('touchend')
    }
    await sleep(80)
  }
  const openMenu = async (id) => {
    if (touch) await finger(bubble(id))
    else { await bubble(id).hover(); await bubble(id).locator('.fr-msg__more').click() }
    await page.waitForSelector('.fr-act__menu')
  }
  const pick = (n) => press(page.locator('.fr-act .fr-menu__item').nth(n))    // reply, copy, recall
  const last = () => mock.calls.at(-1)
  /** `check` for what comes after a request: a slow runner gets up to 3 s, not a fixed sleep. */
  const comes = async (ok, what) => {
    for (let n = 0; n < 60 && !await ok(); n++) await sleep(50)
    check(await ok(), what)
  }
  const [GROUPS, PRIVATE, FRIENDS] = [0, 1, 2].map(n => page.locator('.fr-sec--fold').nth(n))
  /** A finger across a row by `dx`. Real input in Chromium, pointer events in WebKit (see `finger`). */
  const swipe = async (row, dx) => {
    const b = await row.boundingBox()
    const x = b.x + b.width / 2, y = b.y + b.height / 2
    const steps = [1, 2, 3, 4].map(n => x + dx * n / 4)
    if (BROWSER === 'chromium') {
      const cdp = await context.newCDPSession(page)
      const send = (type, at) => cdp.send('Input.dispatchTouchEvent', { type, touchPoints: type === 'touchEnd' ? [] : [{ x: at, y }] })
      await send('touchStart', x)
      for (const at of steps) await send('touchMove', at)
      await send('touchEnd')
      await cdp.detach()
    } else {
      const send = (type, at) => row.evaluate((el, [type, clientX, clientY]) =>
        el.querySelector('.fr-swipe__row').dispatchEvent(new PointerEvent(type, { bubbles: true, pointerType: 'touch', clientX, clientY })), [type, at, y])
      await send('pointerdown', x)
      for (const at of steps) { await send('pointermove', at); await sleep(20) }
      await send('pointerup', x + dx)
    }
    await sleep(300)
  }

  try {
    // ── The list ──
    await page.goto(base + '/friends', { waitUntil: 'networkidle' })
    await page.waitForSelector('.fr-swipe')
    const rows = () => page.locator('.fr-list .fr-conv__name').allTextContents()
    let r = await rows()
    check(r.indexOf('读书会') < r.indexOf('Mia') && r.indexOf('周末爬山') < r.indexOf('读书会'), `groups are not above private chats: ${r}`)
    check(await page.locator('.fr-conv__reply').count() === 1, 'the group where someone replied to you does not say so')
    if (touch) check((await GROUPS.boundingBox()).height >= 44 && (await page.locator('.fr-sec__act').boundingBox()).height >= 44, 'the section heading is under 44px')
    await fits('list')
    await shot('1-list')
    await press(GROUPS)
    r = await rows()
    check(!r.includes('周末爬山') && r.includes('Mia'), `folding does not hide just the groups: ${r}`)
    check(await GROUPS.locator('.fr-conv__count').textContent() === '2', 'a folded section hides its unread count')
    await shot('2-list-folded')
    await page.reload({ waitUntil: 'networkidle' })
    await page.waitForSelector('.fr-swipe')
    check(!(await rows()).includes('周末爬山'), 'the fold is forgotten after a reload')
    await press(GROUPS)
    await press(PRIVATE)
    r = await rows()
    check(await page.locator('.fr-swipe').count() === 0 && r.includes('周末爬山') && r.includes('Ana'), `folding private chats does not hide just them: ${r}`)
    await press(FRIENDS)
    check(!(await rows()).includes('Ana'), 'friends do not fold')
    await press(PRIVATE)
    await press(FRIENDS)
    r = await rows()
    check(r.filter(n => n === 'Mia').length === 2 && r.includes('Ana'), `not every friend is under Friends: ${r}`)
    await page.locator('.fr-rail .search input').fill('周末')
    check(await GROUPS.isDisabled(), 'the heading can be folded while searching, with nothing to see')
    for (const q of ['攀岩', 'Leo']) {                 // my remark for a friend, and their own name
      await page.locator('.fr-rail .search input').fill(q)
      check(await page.locator('.fr-conv', { hasText: '攀岩搭子' }).count() === 1, `searching ${q} does not find the friend`)
    }
    await page.locator('.fr-rail .search input').fill('')

    // ── A private chat ──
    await press(page.locator('.fr-conv', { hasText: 'Mia' }).last())
    await page.waitForSelector('.fr-msg--card')
    await sleep(300)
    check(await page.locator('.fr-quote').count() === 2, 'quotes are missing')
    check(await page.locator('.fr-recalled').count() === 1, 'the recalled message is missing')
    await fits('chat')
    await shot('3-chat')

    if (touch) {
      const style = await bubble(LONG).evaluate(el => { const s = getComputedStyle(el); return [s.userSelect || s.webkitUserSelect, s.webkitTouchCallout] })
      check(style[0] === 'none', `a long press can mark text (user-select ${style[0]})`)
      check(style[1] === undefined || style[1] === 'none', `iOS can show its own callout (${style[1]})`)
      await finger(bubble(LONG), { ms: 150 })
      check(await page.locator('.fr-act').count() === 0, 'a tap opens the menu')
      await finger(bubble(LONG), { drift: 40 })
      check(await page.locator('.fr-act').count() === 0, 'scrolling with a finger down opens the menu')
      // Over a quote, the press must not also follow the quote.
      await finger(page.locator('.fr-quote').first())
      check(await page.locator('.fr-act').count() === 1, 'a long press on a quote does not open the menu')
      check(await page.locator('.is-flash').count() === 0, 'the long press also clicked the quote')
      await page.touchscreen.tap(4, height - 4)
      check(await page.locator('.fr-act').count() === 0, 'a tap outside does not close the menu')
    }

    await openMenu(LONG)
    check(await page.evaluate(() => getSelection().isCollapsed), 'opening the menu marked text')
    const inside = () => page.evaluate(() => {
      const m = document.querySelector('.fr-act__menu').getBoundingClientRect(), c = document.querySelector('.fr-msgs').getBoundingClientRect()
      const hit = (el) => { const b = el.getBoundingClientRect(); return el.contains(document.elementFromPoint(b.x + b.width / 2, b.y + b.height / 2)) }
      return m.left >= 0 && m.right <= innerWidth && m.top >= c.top && m.bottom <= c.bottom && [...document.querySelectorAll('.fr-act__menu button')].every(hit)
    })
    check(await inside(), 'part of the menu is out of reach')
    if (touch) check(await page.locator('.fr-act button').evaluateAll(b => b.every(x => x.getBoundingClientRect().height >= 44)), 'a menu row is under 44px')
    await shot('4-menu')
    const faces = page.locator('.fr-act__reacts button')
    check(await faces.count() === 8, 'not every reaction is offered, with the + after them')
    check(new Set(await faces.evaluateAll(b => b.map(x => x.getBoundingClientRect().top))).size === 1, 'the reactions wrap')
    // The + opens more emoji in the same menu, and closes them again.
    const plus = page.locator('.fr-act__reacts [aria-expanded]')
    const grid = page.locator('.fr-act__more')
    const onScreen = () => page.evaluate(() => {
      const m = document.querySelector('.fr-act__menu').getBoundingClientRect(), c = document.querySelector('.fr-msgs').getBoundingClientRect()
      return m.left >= 0 && m.right <= innerWidth && m.top >= c.top && m.bottom <= c.bottom
    })
    await press(plus)
    check(await grid.locator('button').count() % 8 === 0, 'the last row of emoji is not full')
    check(await onScreen(), 'the emoji are partly off the screen')
    check(await grid.evaluate(el => el.scrollWidth <= el.clientWidth && el.scrollHeight > el.clientHeight), 'the emoji do not scroll up and down only')
    check(new Set([...await faces.evaluateAll(b => b.map(x => Math.round(x.getBoundingClientRect().left))),
      ...await grid.locator('button').evaluateAll(b => b.map(x => Math.round(x.getBoundingClientRect().left)))]).size === 8, 'the emoji do not line up with the row above')
    await sleep(100)
    await shot('4b-more')
    if (BROWSER === 'chromium') {
      const g = await grid.boundingBox()
      if (touch) {
        const cdp = await context.newCDPSession(page)
        await cdp.send('Input.synthesizeScrollGesture', { x: g.x + 60, y: g.y + 180, yDistance: -120 })
        await cdp.detach()
      } else { await page.mouse.move(g.x + 60, g.y + 60); await page.mouse.wheel(0, 120) }
      await page.waitForFunction(() => document.querySelector('.fr-act__more').scrollTop > 60)
    }
    await press(plus)
    check(await grid.count() === 0 && await page.locator('.fr-act .fr-menu__item').count() === 2, 'the + does not close the emoji again')
    await press(plus)
    await press(grid.getByText('🎉', { exact: true }))
    await page.waitForSelector('.fr-act', { state: 'detached' })
    await comes(() => last()?.[1] === '/api/friends/messages/121/reaction' && last()[2].emoji === '🎉', 'the emoji is not sent')
    await comes(() => bubble(LONG).locator('.fr-react').allTextContents().then(x => x.join() === '🎉'), 'an emoji from the + does not show under the message')
    await shot('4c-emoji')
    await openMenu(LONG)
    await press(faces.nth(6))
    await page.waitForSelector('.fr-act', { state: 'detached' })
    await comes(() => last()?.[1] === '/api/friends/messages/121/reaction' && last()[2].emoji === 'question', 'the reaction is not sent')
    await comes(() => bubble(LONG).locator('.fr-react').allTextContents().then(x => x.length === 1 && x[0] !== '🎉'), 'a second reaction does not replace the first')
    await press(bubble(LONG).locator('.fr-react'))
    await comes(() => last()[2].emoji === null, 'pressing your own reaction does not take it back')

    // Low in the chat the menu is above the message; the + must not move away from the finger.
    await openMenu(125)
    const b = await plus.boundingBox()
    await press(plus)
    check(await page.evaluate(([x, y]) => !!document.elementFromPoint(x, y)?.closest('[aria-expanded="true"]'), [b.x + b.width / 2, b.y + b.height / 2]), 'the + moves away when it is pressed')
    check(await onScreen(), 'low in the chat the emoji are partly off the screen')
    await shot('4d-more-low')
    await page.keyboard.press('Escape')
    await sleep(80)

    // Reply: the quote waits over the composer, then goes with the message.
    await openMenu(LONG)
    await pick(0)
    await page.waitForSelector('.fr-draft__reply')
    check(await page.evaluate(() => document.activeElement?.classList.contains('fr-compose__in')), 'reply does not put the cursor in the box')
    await page.keyboard.type('OK 123')
    await fits('reply')
    await shot('5-reply')
    await page.keyboard.press('Enter')
    const sent = await page.evaluate(() => window.__hzFakeSocket.emitted.filter(e => e.event === 'chat_send').at(-1)?.args[0])
    check(sent?.reply_to === 121 && sent.content === 'OK 123', `the reply was sent without its quote: ${JSON.stringify(sent)}`)
    check(await page.locator('.fr-draft__reply').count() === 0, 'the reply bar stays after sending')
    check(await page.locator('.fr-msg', { hasText: 'OK 123' }).locator('.fr-quote').count() === 1, 'the sent reply shows no quote')

    // The other side: a reply comes in, then that message is recalled.
    const push = (event, m) => page.evaluate(([event, m]) => window.__hzFakeSocket.receive(event, m), [event, m])
    const msg = { id: 900, sender: 'mia', room_key: `${ME}:mia`, content: 'see you', created_at: new Date().toISOString(), deleted_at: null, reactions: [], reply_to: { id: 122, sender: ME, content: '可以啊' } }
    await push('chat_message', msg)
    await sleep(150)
    check(await bubble(900).locator('.fr-quote', { hasText: '可以啊' }).count() === 1, 'an incoming reply shows no quote')
    await push('chat_message_update', { ...msg, reactions: [{ username: 'mia', emoji: 'heart' }] })
    await sleep(100)
    check(await bubble(900).locator('.fr-react').count() === 1, 'a reaction from the other side does not show live')

    // Recall your own; it goes from the quote as well.
    await openMenu(900)
    if (!touch) {
      await page.keyboard.press('Shift+Tab')
      check(await page.evaluate(() => document.activeElement.matches('.fr-act .fr-menu__item:last-child')), 'Tab leaves the menu')
      await plus.focus()
      await page.keyboard.press('Enter')
      await page.keyboard.press('ArrowDown')
      await page.keyboard.press('ArrowDown')
      check(await page.evaluate(() => document.activeElement === document.querySelectorAll('.fr-act__more button')[15]), 'the down arrow does not go down a row')
    }
    await page.keyboard.press('Escape')
    await sleep(80)
    check(await page.locator('.fr-act').count() === 0 && await page.locator('.fr-compose').count() === 1, 'Escape closes more than the menu')
    await openMenu(MINE)
    check(await page.locator('.fr-act .fr-menu__item').count() === 3, 'your own message has no recall')
    await pick(2)
    await page.waitForFunction(() => document.querySelectorAll('.fr-recalled').length === 2)
    await comes(() => last()[0] === 'DELETE' && last()[1] === '/api/friends/messages/122', 'the recall is not sent')
    check(await bubble(900).locator('.fr-quote:disabled').count() === 1, 'a quote still shows the recalled text')
    await push('chat_message_update', { ...msg, content: '', deleted_at: new Date().toISOString() })
    await page.waitForFunction(() => document.querySelectorAll('.fr-recalled').length === 3)
    await sleep(100)
    await shot('6-recalled')

    // ── Pictures: copied out of a message, pasted into the box, looked at, sent ──
    await push('chat_message', { ...msg, id: 901, content: '[img]https://pics.test/chat/901.webp', reply_to: null })
    await page.waitForFunction(() => document.querySelector('#fr-msg-901 img')?.naturalWidth > 0)
    await sleep(150)
    // WebKit's driver has no clipboard to read back, so there the written item is kept.
    if (BROWSER === 'webkit') await page.evaluate(() => { navigator.clipboard.write = async items => { window.__copied = items; await items[0].getType('image/png') } })
    await openMenu(901)
    check(await page.locator('.fr-act .fr-menu__item').nth(1).textContent() === (lang === 'zh' ? '复制图片' : 'Copy image'), 'a picture has no copy row')
    await shot('6b-picture-menu')
    await pick(1)
    await page.waitForSelector('.app-toast')
    check(await page.locator('.app-toast.alert-danger').count() === 0, `copying the picture failed: ${await page.locator('.app-toast').textContent()}`)
    const copied = await page.evaluate(async () => {
      const [item] = window.__copied || await navigator.clipboard.read()
      const blob = await item.getType('image/png')
      const a = await createImageBitmap(blob), b = document.querySelector('#fr-msg-901 img')
      return { type: blob.type, same: a.width === b.naturalWidth && a.height === b.naturalHeight }
    })
    check(copied.type === 'image/png' && copied.same, `the clipboard holds something else: ${JSON.stringify(copied)}`)

    const box = page.locator('.fr-compose__in')
    const bar = page.locator('.fr-draft--picture')
    /** A paste event with one file and, beside it, words. */
    const paste = (text = '') => box.evaluate(async (el, text) => {
      const blob = await new Promise(done => Object.assign(document.createElement('canvas'), { width: 320, height: 200 }).toBlob(done))
      const data = new DataTransfer()
      data.items.add(new File([blob], 'image.png', { type: 'image/png' }))
      if (text) data.setData('text/plain', text)
      return el.dispatchEvent(new ClipboardEvent('paste', { clipboardData: data, bubbles: true, cancelable: true }))
    }, text)
    await box.focus()
    check(await paste('A1\tB1') && await bar.count() === 0, 'words copied with a picture of them are pasted as the picture')
    if (BROWSER === 'chromium') await page.keyboard.press('ControlOrMeta+V')    // the picture that the menu just copied
    else await paste()
    await bar.locator('img').waitFor()
    await page.waitForFunction(() => document.querySelector('.fr-draft--picture img').naturalWidth > 0)
    check(uploads === 0, 'pasting sends the picture at once')
    await fits('picture')
    await sleep(150)
    await shot('6c-picture-pasted')
    await page.keyboard.press('Escape')
    check(await bar.count() === 0 && await page.locator('.fr-compose').count() === 1, 'Escape does not just take the picture off')

    await paste()
    await bar.waitFor()
    await page.keyboard.type('look')
    await page.keyboard.press('Enter')
    await page.waitForFunction(() => document.querySelector('.app-toast.alert-danger'))
    check(await bar.waitFor({ timeout: 2000 }).then(() => uploads === 1, () => false), 'a picture that could not be uploaded is lost')
    uploadWorks = true
    await press(page.locator('.fr-compose button').last())
    await page.waitForFunction(() => document.querySelector('.fr-msg.is-me img[src="https://pics.test/chat/new.webp"]'))
    const lines = await page.evaluate(() => window.__hzFakeSocket.emitted.filter(e => e.event === 'chat_send').slice(-2).map(e => e.args[0].content))
    check(lines.join() === 'look,[img]https://pics.test/chat/new.webp' && await bar.count() === 0, `words and picture were sent as ${lines}`)
    await sleep(150)
    await shot('6d-picture-sent')
    if (!touch) {
      await paste()
      await bar.waitFor()
      await page.locator('.fr-conv', { hasText: '攀岩搭子' }).first().click()
      check(await page.waitForFunction(() => !document.querySelector('.fr-draft--picture'), null, { timeout: 2000 }).then(() => true, () => false), 'a pasted picture follows into another chat')
      await page.locator('.fr-conv', { hasText: 'Mia' }).first().click()
      await sleep(200)
      check(await bar.count() === 0, 'a pasted picture is back after another chat')
    }

    // With the keyboard up the column is short; the menu still has to fit in it.
    if (touch) {
      await page.setViewportSize({ width, height: 500 })
      await sleep(250)
      await openMenu(LONG)
      check(await inside(), 'with the keyboard up part of the menu is out of reach')
      await press(plus)
      check(await onScreen(), 'with the keyboard up the emoji are partly off the screen')
      await page.keyboard.press('Escape')
      await page.setViewportSize({ width, height })
      await sleep(150)
    }

    // ── A group ──
    if (width < 1024) await press(page.locator('.fr-back:visible'))
    await press(page.locator('.fr-conv', { hasText: '周末爬山' }))
    await page.waitForSelector('.fr-from .fr-quote')
    await sleep(300)
    await fits('group')
    await shot('7-group')
    await press(page.locator('.fr-quote').first())
    check(await page.waitForSelector('#fr-msg-3.is-flash', { timeout: 2000 }).then(() => true, () => false), 'a quote does not lead to its message')
    await openMenu(1)
    check(await page.locator('.fr-act .fr-menu__item').count() === 2, "someone else's message can be recalled")
    check(await inside(), 'group: part of the menu is out of reach')
    await press(plus)
    check(await onScreen(), 'group: the emoji are partly off the screen')
    await press(grid.locator('button').first())
    await comes(() => last()[1].endsWith('/messages/1/reaction') && last()[2].emoji === '😀', 'group: the emoji is not sent')
    await openMenu(1)
    await pick(0)
    await page.keyboard.type('OK 456')
    await page.keyboard.press('Enter')
    await page.waitForFunction(() => document.body.textContent.includes('OK 456'))
    const g = mock.calls.find(c => c[0] === 'POST' && c[1].endsWith('/messages'))
    check(g?.[2].reply_to === 1, `group reply sent without its quote: ${JSON.stringify(g)}`)

    // ── Clearing private chats ──
    if (width < 1024) await press(page.locator('.fr-back:visible'))
    const chats = page.locator('.fr-swipe')
    const row = chats.filter({ hasText: 'Mia' })
    const act = row.locator('.fr-swipe__act')
    const dialog = page.locator('.modal-footer .btn')
    const cleared = () => mock.calls.filter(c => c[0] === 'DELETE' && /history$|conversations$/.test(c[1])).map(c => c[1])
    const gone = async (left, what) => check(await page.waitForFunction(n => document.querySelectorAll('.fr-swipe').length === n && !document.querySelector('.modal-footer'), left, { timeout: 3000 }).then(() => true, () => false), what)
    await row.waitFor()
    if (touch) {
      await swipe(row, -30)
      check(await page.locator('.fr-swipe.is-open').count() === 0, 'a short swipe opens the row')
      for (const dx of [90, -90]) {
        await swipe(row, dx)
        check(await act.isVisible(), `a swipe by ${dx} does not show the button`)
        if (dx < 0) { await fits('swipe'); await shot('8-swipe') }
        check(await dialog.count() === 0 && cleared().length === 0, 'the swipe alone clears')
        const b = await row.boundingBox()
        await page.touchscreen.tap(b.x + b.width / 2, b.y + b.height / 2)
        await sleep(300)
        check(await page.locator('.fr-swipe.is-open').count() === 0 && await page.locator('.fr-compose:visible').count() === 0, 'a tap on an open row does not just close it')
      }
      await swipe(row, -90)
    } else {
      await row.hover()
      await sleep(100)
      check(await act.evaluate(el => getComputedStyle(el).opacity) === '1', 'the button does not show on hover')
      await shot('8-hover')
    }
    await press(act)
    await sleep(200)
    await shot('9-confirm')
    await press(dialog.first())
    await sleep(100)
    check(cleared().length === 0 && await chats.count() === 2, 'Cancel clears the chat')
    if (touch) await swipe(row, -90); else await row.hover()
    await press(act)
    await press(dialog.last())
    await gone(1, 'the cleared chat stays in the list')
    check(cleared().join() === '/api/friends/mia/history', `clearing one chat sent ${cleared()}`)
    await press(page.locator('.fr-sec__act'))
    await press(dialog.last())
    await gone(0, 'clearing all leaves a chat in the list')
    check(cleared()[1] === '/api/friends/conversations', `clearing all sent ${cleared()}`)
    r = await rows()
    check(['周末爬山', 'Mia', 'Ana', '攀岩搭子'].every(n => r.includes(n)), `clearing took a group or a friend with it: ${r}`)
    await shot('10-cleared')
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
annotate('notice', `chat-actions ${BROWSER}: ${passed} passed, ${failures.length} failed`)
process.exit(failures.length ? 1 : 0)
