// The member's cat in the shell (components/PetCompanion.jsx), in a real browser.
// Mocked API, no Flask. Takes PLAYWRIGHT_MODULE, CHROME_PATH, TEST_URL, SHOT_DIR
// like glass-dock-check.mjs. RECORD=1 also writes one round as timed frames, one
// folder each: ffmpeg -f concat -i <folder>/frames.txt -pix_fmt yuv420p out.mp4
//
// Exit 1 when a check fails. What it checks:
// - nothing for a guest (not even a request), a member without a cat, or on /pet;
// - asleep on the bar at 390 and 1440, both themes and languages; one cat at a time;
// - every control of the bars can still be hit, no sideways scroll, same top bar height;
// - nothing during a holiday, or with the switch on /pet off; the switch saves on the account;
// - a closed sidebar and the swipe deck send the cat to the top bar;
// - reduced motion: one still cat, asleep.
import fs from 'node:fs/promises'
import path from 'node:path'
import { USER, VIEWPORTS, collectErrors, ensureServer, json, launchBrowser, loadPlaywright, mockApi, quietInit, sleep } from './smoke-lib.mjs'

const OUT = process.env.SHOT_DIR
if (OUT) await fs.mkdir(OUT, { recursive: true })
const server = await ensureServer()
const browser = await launchBrowser((await loadPlaywright()).chromium)
let failed = 0
const check = (name, ok, extra = '') => { if (!ok) failed++; console.log(`${ok ? 'ok  ' : 'FAIL'} ${name} ${ok ? '' : extra}`) }

async function open({ width = 390, theme = 'light', lang = 'zh', breed = 'tuxedo', loggedIn = true, nav = 'open', holiday = 'none', to = '/home', motion = 'no-preference', roam = '' } = {}) {
  const context = await browser.newContext({ viewport: VIEWPORTS[width], deviceScaleFactor: width === 390 ? 3 : 2, reducedMotion: motion })
  await mockApi(context, { loggedIn, user: { ...USER, pet_roam: roam } })
  const saved = []
  await context.route('**/api/auth/me/settings', (route) => {
    const { pet_roam } = route.request().postDataJSON() || {}
    if (pet_roam) saved.push(pet_roam)
    return json({ ok: true })(route)
  })
  let asked = 0
  await context.route('**/api/pet/me', (route) => {
    asked++
    return json({ ok: true, pet: breed && { breed, name: 'Mochi', stage: 'adult', level: 4, hunger: 70, mood: 70, bond: 60, today: {} } })(route)
  })
  const page = await context.newPage(), errors = collectErrors(page)
  await quietInit(page, lang, theme)
  await page.addInitScript(([nav, guest]) => {
    localStorage.setItem('archbay.nav', nav)
    if (guest) localStorage.setItem('archbay.guest', '1')
  }, [nav, !loggedIn])
  await page.goto(`${server.base}${to}?holiday=${holiday}`, { waitUntil: 'networkidle' })
  await sleep(700)
  return { context, page, errors, saved, asked: () => asked }
}

const look = (page) => page.evaluate(() => {
  const cats = [...document.querySelectorAll('.pet-lane__cat')].filter(c => getComputedStyle(c).visibility !== 'hidden')
  const blocked = [...document.querySelectorAll('.topbar :is(a,button), .sidebar :is(a,button), .glass-dock :is(a,button)')].filter(el => {
    const r = el.getBoundingClientRect()
    if (!r.width || r.top < 0 || r.bottom > innerHeight || r.left < 0) return false
    const box = el.closest('.sidebar-nav')?.getBoundingClientRect()
    if (box && r.bottom > box.bottom) return false
    const hit = document.elementFromPoint(r.left + r.width / 2, r.top + r.height / 2)
    return hit?.closest('.pet-lane') || (hit && !el.contains(hit) && !hit.contains(el))
  }).map(el => el.outerHTML.slice(0, 80))
  return {
    lanes: document.querySelectorAll('.pet-lane').length,
    cats: cats.map(c => c.parentElement.className.replace('pet-lane pet-lane--', '')).join(),
    at: cats[0]?.style.transform, pixels: cats[0]?.firstChild.toDataURL(),
    blocked, over: document.documentElement.scrollWidth - innerWidth,
    bar: document.querySelector('.topbar')?.offsetHeight,
  }
})
const shot = (page, name) => OUT && page.screenshot({ path: path.join(OUT, `${name}.png`) })

async function nobody(name, options, requests) {
  const { context, page, asked } = await open(options), s = await look(page)
  check(`${name}: nothing`, s.bar > 0 && s.lanes === 0, `${s.bar} ${s.lanes}`)
  if (options.holiday) check(`${name}: the holiday has the top bar`, await page.locator('.topbar .holiday-decor').count() === 1)
  await shot(page, name.replaceAll(/\W+/g, '-'))
  if (requests !== undefined) check(`${name}: ${requests} request`, asked() === requests, asked())
  await context.close()
  return s
}

async function nap(options, name) {
  const { context, page, errors, asked } = await open(options), s = await look(page)
  console.log(name, JSON.stringify(await page.evaluate(() => Object.fromEntries(['.topbar', '.pet-lane--topbar', '.pet-lane--nav', '.glass-dock', '.sidebar-footer']
    .map(c => [c, document.querySelector(c)?.getBoundingClientRect()]).filter(([, r]) => r).map(([c, r]) => [c, [r.x, r.y, r.width, r.height].map(Math.round)])))))
  check(`${name}: asleep on the bar`, s.cats === 'nav', s.cats)
  check(`${name}: controls free`, !s.blocked.length, s.blocked.join(' | '))
  check(`${name}: no sideways scroll`, s.over <= 0, s.over)
  check(`${name}: asked once`, asked() === 1, asked())
  await shot(page, `nap-${name}`)
  const seen = new Set()
  let most = 0, blocked = []
  // One round, there and back.
  for (const end = Date.now() + 80_000; Date.now() < end;) {
    await sleep(300)
    const now = await look(page)
    if (seen.has('topbar') && now.cats === 'nav') { seen.add('back'); break }
    seen.add(now.cats)
    most = Math.max(most, now.cats ? now.cats.split(',').length : 0)
    blocked = blocked.concat(now.blocked)
  }
  check(`${name}: goes to the top bar and back`, seen.has('back'), [...seen])
  check(`${name}: one cat at a time`, most === 1, most)
  check(`${name}: controls free all round`, !blocked.length, blocked[0])
  check(`${name}: no errors`, !errors.pageerrors.length && !errors.consoleErrors.length, JSON.stringify(errors))
  await context.close()
  return s
}

const none = await nobody('no cat 390', { breed: null }, 1)
await nobody('no cat 1440', { breed: null, width: 1440 })
await nobody('guest', { loggedIn: false, to: '/market' }, 0)
for (const [name, options] of [['390-light', {}], ['390-dark', { theme: 'dark', lang: 'en' }], ['1440-light', { width: 1440 }], ['1440-dark', { width: 1440, theme: 'dark' }]]) {
  await nobody(`off ${name}`, { ...options, roam: 'off' })
  await nobody(`holiday ${name}`, { ...options, roam: 'on', holiday: options.width ? 'springFestival' : 'christmas' })
  const { context, page, saved } = await open({ ...options, to: '/pet' }), knob = page.locator('.pet-roam [role=switch]')
  const now = () => knob.getAttribute('aria-checked')
  check(`/pet ${name}: no cat in the shell, roaming is on`, (await look(page)).lanes === 0 && await now() === 'true', await now())
  await knob.scrollIntoViewIfNeeded()
  await shot(page, `switch-on-${name}`)
  await knob.click()
  await sleep(300)
  check(`/pet ${name}: switched off and saved`, await now() === 'false' && saved.join() === 'off', saved.join())
  await shot(page, `switch-off-${name}`)
  await page.evaluate(() => { history.pushState({}, '', '/home'); dispatchEvent(new PopStateEvent('popstate')) })
  await sleep(700)
  check(`/pet ${name}: the cat stays there`, (await look(page)).lanes === 0)
  await context.close()
}
const [phone] = await Promise.all([
  nap({}, '390-light-zh'),
  nap({ width: 1440, theme: 'dark', lang: 'en', breed: 'golden' }, '1440-dark-en'),
])
await Promise.all([
  nap({ theme: 'dark', lang: 'en', breed: 'black' }, '390-dark-en'),
  nap({ width: 1440 }, '1440-light-zh'),
])
for (const [options, wait, expected, name] of [
  [{ width: 1440, nav: 'closed' }, 6000, 'topbar', 'sidebar-closed-1440'],
  [{ to: '/market/swipe' }, 5000, 'topbar', 'swipe-390'],
]) {
  const { context, page } = await open(options)
  await sleep(wait)
  const s = await look(page)
  check(`${name}: in the right place`, s.cats === expected, s.cats)
  await shot(page, name)
  await context.close()
}
{
  const { context, page } = await open({ motion: 'reduce' }), a = await look(page)
  await sleep(3000)
  const b = await look(page)
  check('reduced motion: one still cat', a.cats === 'nav' && b.cats === 'nav' && a.at === b.at && a.pixels === b.pixels)
  await context.close()
}
check('the top bar keeps its height', none.bar === phone.bar, `${none.bar} ${phone.bar}`)

if (process.env.RECORD && OUT) {
  for (const [name, options] of [['phone-light', {}], ['phone-dark', { theme: 'dark', lang: 'en', breed: 'black' }], ['desktop-light', { width: 1440, breed: 'calico' }]]) {
    const { context, page } = await open(options)
    const dir = path.join(OUT, name), cdp = await context.newCDPSession(page), frames = []
    await fs.mkdir(dir, { recursive: true })
    cdp.on('Page.screencastFrame', ({ data, metadata, sessionId }) => {
      frames.push({ data, at: metadata.timestamp })
      cdp.send('Page.screencastFrameAck', { sessionId }).catch(() => {})
    })
    await sleep(6000)
    await cdp.send('Page.startScreencast', { format: 'jpeg', quality: 92 })
    await sleep(options.width ? 48000 : 26000)
    await cdp.send('Page.stopScreencast')
    const file = (i) => `${String(i).padStart(5, '0')}.jpg`
    await Promise.all(frames.map((f, i) => fs.writeFile(path.join(dir, file(i)), f.data, 'base64')))
    await fs.writeFile(path.join(dir, 'frames.txt'), frames.slice(0, -1)
      .map((f, i) => `file ${file(i)}\nduration ${(frames[i + 1].at - f.at).toFixed(4)}\n`).join(''))
    console.log(`${name}: ${frames.length} frames`)
    await context.close()
  }
  // What it costs a slow phone: script time per second with the CPU held back four times.
  for (const breed of [null, 'tuxedo']) {
    const { context, page } = await open({ breed }), cdp = await context.newCDPSession(page)
    await page.evaluate(() => { window.drawn = 0; window.ImageData = class extends ImageData { constructor(...a) { super(...a); window.drawn++ } } })
    await cdp.send('Performance.enable')
    await cdp.send('Emulation.setCPUThrottlingRate', { rate: 4 })
    const spent = async () => [(await cdp.send('Performance.getMetrics')).metrics.find(m => m.name === 'ScriptDuration').value, await page.evaluate(() => window.drawn)]
    for (let i = 0; i < 9; i++) {
      const [ms, n] = await spent()
      await sleep(3000)
      const [ms2, n2] = await spent()
      const at = await page.evaluate(() => [...document.querySelectorAll('.pet-lane__cat')].find(c => c.style.visibility !== 'hidden')?.parentElement.className.slice(19) || 'no cat')
      console.log(`4x slower CPU, ${at}: script ${Math.round((ms2 - ms) / 3 * 1000)} ms and ${Math.round((n2 - n) / 3)} pictures drawn per second`)
    }
    await context.close()
  }
}

await browser.close()
await server.stop()
console.log(failed ? `${failed} failed` : 'all ok')
process.exit(failed ? 1 : 0)
