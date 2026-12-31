import fs from 'node:fs/promises'
import path from 'node:path'
import { mockApi, quietInit, loadPlaywright, DECK, json, sleep } from './smoke-lib.mjs'
import { mockWeather } from './weather-fixtures.mjs'
const BASE = process.env.TEST_URL, OUT = process.env.SHOT_DIR
const pw = await loadPlaywright()
const B = 'https://raw.githubusercontent.com/KhronosGroup/glTF-Sample-Assets/main/Models'
const L = [['StainedGlassLamp','彩色玻璃台灯，灯罩完好',45,80,'hot','阿禾','cat'],['SheenChair','橙色单人椅，坐了半年',60,null,'fresh','Mia','fox'],['GlamVelvetSofa','深蓝丝绒沙发',180,320,'rotate','老周','fish'],['BoomBox','复古收音机，能正常用',25,null,null,'Leo','moon'],['DiffuseTransmissionPlant','秋海棠，连陶盆一起',15,null,null,'小满','bloom']]
const items = L.map(([m,title,price,op,slot,name,av],i)=>({ id:'l'+i,title,description:'',price,original_price:op,slot,condition:'good',pickup_available:true,delivery_available:i===2,seller_username:'u'+i,seller_display:name,seller_avatar:`/avatars/${av}.png`,images:[{url:`${B}/${m}/screenshot/screenshot.jpg`}] }))
const pics = {}
for (const it of items) { const u = it.images[0].url; pics[u] = Buffer.from(await (await fetch(u)).arrayBuffer()) }
const user = { id: 9, username: 'azhou', display_name: '阿舟', role: 'member', lang: null, avatar_url: '/avatars/bear.png', needs_terms: false }
const sun = DECK.find(c => c.name === 'The Sun')
const POLL = { ok: true, poll: { id: 7, question: '周末聚餐选哪天？', remaining_seconds: 86400, total_votes: 0, my_vote: null, counts_visible: false, options: [{ id: 1, text: '周五' }, { id: 2, text: '周六' }] } }
async function open(browser, { w = 390, h = 844, guest = false, poll = false, reduce = false, dpr = 2, fold, mobile = true } = {}) {
  const c = await browser.newContext({ viewport: { width: w, height: h }, deviceScaleFactor: dpr, isMobile: mobile, hasTouch: mobile, serviceWorkers: 'block', locale: 'zh-CN', timezoneId: 'America/Chicago', reducedMotion: reduce ? 'reduce' : 'no-preference' })
  await mockApi(c, { loggedIn: !guest, user })
  await mockWeather(c)
  await c.route('**/api/tarot/daily', json({ ok: true, daily: { day: '2026-12-31', card: { ...sun }, upright: true, revealed: true, faces: { due: false, step: 3, reward_days: [3, 5, 7] }, source: 'ai', text: '今天适合把搁着的事摊开来说。先做最小的一件，剩下的会跟着动起来。' } }))
  await c.route('**/api/market/rail/deck', json({ ok: true, items, limit: 5 }))
  await c.route('**/api/polls/current', json(poll ? POLL : { ok: true, poll: null }))
  await c.route('https://raw.githubusercontent.com/**', r => r.fulfill({ contentType: 'image/jpeg', body: pics[r.request().url()] }))
  const p = await c.newPage()
  p.on('pageerror', e => console.log('PAGEERROR', String(e).slice(0, 200)))
  await quietInit(p, 'zh')
  await p.addInitScript(([g, f]) => { if (g) localStorage.setItem('archbay.guest', '1'); if (f) window.__fold = f }, [guest, fold])
  await p.goto(BASE + '/home', { waitUntil: 'load' })
  await p.waitForSelector('.stall-stack .swipe-card--0', { timeout: 20000 })
  await p.evaluate(() => document.fonts.ready)
  await sleep(1500)
  return { c, p }
}
const probe = p => p.evaluate(async () => {
  const q = s => document.querySelector(s), st = q('.stall-stack'), tick = () => new Promise(r => requestAnimationFrame(() => requestAnimationFrame(() => setTimeout(r, 20))))
  const go = async y => { scrollTo({ top: y, behavior: 'instant' }); await tick() }
  const at = () => { const r = st.getBoundingClientRect(), box = s => { const e = q(s)?.getBoundingClientRect(); return e && [Math.round(e.top), Math.round(e.bottom)] }
    return { y: Math.round(scrollY), open: st.classList.contains('is-seen'), stack: [Math.round(r.top), Math.round(r.bottom)], onScreen: +(Math.max(0, Math.min(innerHeight, r.bottom) - Math.max(0, r.top)) / r.height).toFixed(2), weather: box('.awc-card'), tarot: (e => e && [Math.round(e.top), Math.round(e.bottom)])(q('.daily-ask')?.parentElement.closest('.home-stack > *, [class*=daily-card], .soft-card')?.getBoundingClientRect()), rail: box('.market-rail__head'), dockTop: Math.round(q('.glass-dock')?.getBoundingClientRect().top || 0) } }
  const out = { load: at() }; const max = document.documentElement.scrollHeight - innerHeight
  let y = 0; for (; y <= max; y += 6) { await go(y); if (st.classList.contains('is-seen')) break } out.opened = at()
  await go(max); out.bottom = at()
  for (y = max; y >= 0; y -= 6) { await go(y); if (!st.classList.contains('is-seen')) break } out.folded = at()
  // A finger resting at the fold point: 30px either way, ten times.
  let flips = 0; const mo = new MutationObserver(m => { flips += m.length }); mo.observe(st, { attributes: true, attributeFilter: ['class'] })
  const y0 = scrollY; for (let i = 0; i < 10; i++) { await go(y0 + 30); await go(Math.max(0, y0 - 30)) } out.flipsWhileJittering = flips
  await go(0); out.top = at(); await go(max); out.again = at().open
  // Leaving over the top: make the page longer.
  st.closest('.home-stack').style.paddingBottom = '2000px'; await go(max + 1500); out.overTheTop = at(); mo.disconnect()
  return out
})
for (const engine of ['chromium', 'webkit']) {
  const b = await pw[engine].launch(engine === 'chromium' ? { executablePath: process.env.CHROME_PATH } : {})
  await Promise.all([['member', {}], ['mini', { w: 375, h: 667 }], ['member+poll', { poll: true }], ['member-safari', { h: 664 }], ['guest', { guest: true }], ['guest-safari', { guest: true, h: 664 }], ['member-big', { w: 430, h: 932 }], ['guest-big', { w: 430, h: 932, guest: true }], ['landscape', { w: 844, h: 340 }], ['desktop', { w: 1440, h: 900, mobile: false }], ['reduced', { reduce: true }]].map(async ([n, o]) => {
    const { c, p } = await open(b, { ...o, dpr: 1 })
    const r = await probe(p)
    if (n === 'reduced') { await p.evaluate(() => scrollTo({ top: 0, behavior: 'instant' })); await sleep(300); r.turnedAtTop = await p.evaluate(() => getComputedStyle(document.querySelector('.stall-stack .swipe-card--1')).transform) }
    console.log(engine, n, JSON.stringify(r)); await c.close()
  }))
  await b.close()
}
// One finger: down, a smooth move over d px, a short rest, up (so there is no fling).
const finger = cdp => async (d, speed) => {
  const y0 = d < 0 ? 720 : 180, ms = Math.abs(d) / speed * 1000, t0 = performance.now(), pt = y => [{ x: 30, y: Math.round(y) }]
  await cdp.send('Input.dispatchTouchEvent', { type: 'touchStart', touchPoints: pt(y0) })
  for (let k = 0; k < 1;) { k = Math.min(1, (performance.now() - t0) / ms); await cdp.send('Input.dispatchTouchEvent', { type: 'touchMove', touchPoints: pt(y0 + d * (3 * k * k - 2 * k * k * k)) }); await sleep(8) }
  await sleep(120); await cdp.send('Input.dispatchTouchEvent', { type: 'touchEnd', touchPoints: [] })
}
const b = await pw.chromium.launch({ executablePath: process.env.CHROME_PATH })
{
  const { c, p } = await open(b), cdp = await c.newCDPSession(p)
  await p.evaluate(() => { const st = document.querySelector('.stall-stack'), a = n => { const m = new DOMMatrix(getComputedStyle(st.querySelector('.swipe-card--' + n)).transform); return +(Math.atan2(m.b, m.a) * 180 / Math.PI).toFixed(3) }
    window.__t = []; const t0 = performance.now(); (function f() { window.__t.push([Math.round(performance.now() - t0), +scrollY.toFixed(1), +st.classList.contains('is-seen'), a(1), a(2)]); requestAnimationFrame(f) })() })
  const swipe = finger(cdp)
  await sleep(700)
  for (const up of [[360, 420], [450, 620]]) { await swipe(-420, 620); await swipe(-420, 620); await sleep(1300); await swipe(...up); if (up[0] === 360) await sleep(1300); await swipe(420, 620); await sleep(800) }
  await swipe(-420, 620); await swipe(-420, 620); await sleep(1500)
  const t = await p.evaluate(() => window.__t)
  let toggles = 0; t.forEach((r, i) => { if (i && r[2] !== t[i - 1][2]) toggles++ })
  console.log('TRACE', t.length, 'frames', toggles, 'toggles'); for (let i = 0; i < t.length; i += 60) console.log('T ' + t.slice(i, i + 60).map(r => r.join(',')).join(';'))
  await c.close()
}
// Recordings: a finger-like scroll on the compositor.
for (const [name, o] of [['fold', {}]]) {
  const { c, p } = await open(b, o)
  const cdp = await c.newCDPSession(p), dir = path.join(OUT, name); await fs.mkdir(dir, { recursive: true })
  const frames = []
  cdp.on('Page.screencastFrame', ({ data, metadata, sessionId }) => { frames.push({ data, at: metadata.timestamp }); cdp.send('Page.screencastFrameAck', { sessionId }).catch(() => {}) })
  await cdp.send('Page.startScreencast', { format: 'jpeg', quality: 90 })
  const swipe = finger(cdp)
  await sleep(700)
  for (const up of [[360, 420], [450, 620]]) { await swipe(-420, 620); await swipe(-420, 620); await sleep(1300); await swipe(...up); if (up[0] === 360) await sleep(1300); await swipe(420, 620); await sleep(800) }
  await swipe(-420, 620); await swipe(-420, 620); await sleep(1500)
  await cdp.send('Page.stopScreencast')
  const nm = i => String(i).padStart(5, '0') + '.jpg'
  await Promise.all(frames.map((f, i) => fs.writeFile(path.join(dir, nm(i)), f.data, 'base64')))
  await fs.writeFile(path.join(dir, 'frames.txt'), frames.slice(0, -1).map((f, i) => `file ${nm(i)}\nduration ${(frames[i + 1].at - f.at).toFixed(4)}\n`).join(''))
  console.log(name, frames.length, 'frames', (frames.at(-1).at - frames[0].at).toFixed(1), 's')
  await c.close()
}
for (const [n, o] of [['390-open', {}], ['390-folded', {}], ['1440-open', { w: 1440, h: 900, mobile: false }]]) {
  const { c, p } = await open(b, o)
  await p.evaluate(() => scrollTo({ top: 1e5, behavior: 'instant' })); await sleep(900)
  if (n === '390-folded') { await p.evaluate(async () => { const st = document.querySelector('.stall-stack'); for (let y = scrollY; y > 0 && st.classList.contains('is-seen'); y -= 4) { scrollTo({ top: y, behavior: 'instant' }); await new Promise(r => setTimeout(r, 30)) } }); await sleep(900) }
  await p.screenshot({ path: path.join(OUT, n + '.png') }); await c.close()
}
await b.close()
