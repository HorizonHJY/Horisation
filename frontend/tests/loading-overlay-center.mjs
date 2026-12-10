// Loading overlay → centred in the visible viewport (390×844 + 1440×900).
// Fixture page tests/loading-overlay.html on the main Vite server.
//
// The overlay used to be `position: fixed; inset: 0`, i.e. the layout
// viewport. On iOS that box keeps the on-screen keyboard and the browser
// chrome inside it, so the card was centred on a taller box than the one on
// screen. Now LoadingOverlay.jsx sizes the overlay from visualViewport and
// the padding follows the safe-area insets, so the card is centred in what
// the user can see between the notch and the home indicator.
//
// Headless Chromium has neither a notch nor a keyboard: the insets come
// from CDP (`Emulation.setSafeAreaInsetsOverride`, top 47 / bottom 34 like
// an iPhone 13) and the visual viewport from an init script that overrides
// VisualViewport.prototype.height / offsetTop and dispatches a real
// `resize` / `scroll` event, so the component's own listener does the work.
//
//  390×844, light + dark:
//   - keyboard down: overlay rect 0–844, card centre x 195, card centre y
//     the centre of the safe band (47 … 810) = 428.5; animation box centred
//     in the card and every dot inside the animation box at every sampled
//     frame; the default animation is the pulse (no Newton's cradle);
//   - keyboard up (visualViewport 544): overlay rect 0–544, card centre y
//     the centre of 47 … 544−34 = 278.5, card bottom above 544;
//   - panned visual viewport (offsetTop 100, height 544): overlay 100–644;
//   - reduced motion: static dots, no animation element;
//   - label contrast ≥ 4.5 on the card.
//  1440×900 light: overlay 0–900, card centre (720, 450), dots inside.
//
// Env: PLAYWRIGHT_MODULE, CHROME_PATH, TEST_URL (default :5181), SHOT_DIR
//   npx vite --host 127.0.0.1 --port 5181
import fs from 'node:fs/promises'
import path from 'node:path'
import { fileURLToPath } from 'node:url'

const PW = process.env.PLAYWRIGHT_MODULE
const EXE = process.env.CHROME_PATH
if (!PW || !EXE) { console.error('Set PLAYWRIGHT_MODULE and CHROME_PATH'); process.exit(2) }
const { chromium } = await import(PW)
const HERE = path.dirname(fileURLToPath(import.meta.url))
const BASE = process.env.TEST_URL || 'http://127.0.0.1:5181'
const OUT = process.env.SHOT_DIR || path.resolve(HERE, '../../Doc/fix-shots/20261209')
await fs.mkdir(OUT, { recursive: true })

const browser = await chromium.launch({ headless: true, executablePath: EXE })
const failures = []
const report = []
const near = (a, b, tol = 1) => Math.abs(a - b) <= tol

async function openFixture({ width, height, theme, insets, reducedMotion }) {
  const context = await browser.newContext({ viewport: { width, height }, reducedMotion: reducedMotion ? 'reduce' : 'no-preference' })
  const page = await context.newPage()
  const errors = []
  page.on('pageerror', e => errors.push(String(e)))
  page.on('console', m => { if (m.type() === 'error') errors.push(m.text()) })
  await page.addInitScript((th) => {
    localStorage.setItem('theme', th)
    const proto = window.VisualViewport && window.VisualViewport.prototype
    if (proto) {
      for (const key of ['height', 'offsetTop']) {
        const real = Object.getOwnPropertyDescriptor(proto, key).get
        Object.defineProperty(proto, key, { configurable: true, get() { return window.__vv && window.__vv[key] != null ? window.__vv[key] : real.call(this) } })
      }
    }
  }, theme)
  if (insets) {
    const cdp = await context.newCDPSession(page)
    await cdp.send('Emulation.setSafeAreaInsetsOverride', { insets: { top: insets.top, topMax: insets.top, left: 0, leftMax: 0, right: 0, rightMax: 0, bottom: insets.bottom, bottomMax: insets.bottom } })
  }
  await page.goto(`${BASE}/tests/loading-overlay.html`)
  await page.waitForFunction(() => window.loadingTest)
  return { context, page, errors }
}

const setViewport = (page, vv, event) => page.evaluate(([vv, event]) => {
  window.__vv = vv
  window.visualViewport.dispatchEvent(new Event(event))
}, [vv, event])

const measure = (page) => page.evaluate(() => {
  const q = (s) => document.querySelector(s)
  const r = (n) => n ? n.getBoundingClientRect().toJSON() : null
  const overlay = q('.loading-overlay'), card = q('.loading-overlay__card'), anim = q('.loading-overlay__animation')
  const dots = [...document.querySelectorAll('.loading-overlay__pulse > span')].map(d => r(d))
  const cs = overlay ? getComputedStyle(overlay) : null
  const probe = document.createElement('div')
  probe.style.cssText = 'position:fixed;top:0;left:0;width:1px;height:env(safe-area-inset-top,0px);padding-bottom:env(safe-area-inset-bottom,0px);visibility:hidden'
  document.body.appendChild(probe)
  const pcs = getComputedStyle(probe)
  const env = { top: parseFloat(pcs.height), bottom: parseFloat(pcs.paddingBottom) }
  probe.remove()
  const text = card ? getComputedStyle(card) : null
  return {
    overlay: r(overlay), card: r(card), anim: r(anim), dots, env,
    padding: cs ? [cs.paddingTop, cs.paddingRight, cs.paddingBottom, cs.paddingLeft] : null,
    pulse: !!q('.loading-overlay__pulse'), cradle: !!q('.loading-overlay .newtons-cradle'), staticDots: !!q('.loading-overlay__dots'),
    focused: document.activeElement === card, role: card ? card.getAttribute('role') : null, live: card ? card.getAttribute('aria-live') : null, busy: document.body.getAttribute('aria-busy'),
    colors: text ? { color: text.color, background: text.backgroundColor } : null,
    bodyPos: document.body.style.position || '',
  }
})

const luminance = (color) => {
  const v = color.match(/\d+(\.\d+)?/g).slice(0, 3).map(Number).map(x => x / 255).map(x => x <= .04045 ? x / 12.92 : ((x + .055) / 1.055) ** 2.4)
  return .2126 * v[0] + .7152 * v[1] + .0722 * v[2]
}
const contrast = (a, b) => { const l1 = luminance(a), l2 = luminance(b); return (Math.max(l1, l2) + .05) / (Math.min(l1, l2) + .05) }
const centre = (r) => ({ x: r.left + r.width / 2, y: r.top + r.height / 2 })

// Sample the animation at several frames: every dot must stay inside the
// animation box, which is what keeps the card looking centred mid-swing.
async function dotsInside(page, frames = 6) {
  let worst = 0
  for (let i = 0; i < frames; i++) {
    const m = await measure(page)
    for (const d of m.dots) {
      worst = Math.max(worst, m.anim.left - d.left, d.right - m.anim.right, m.anim.top - d.top, d.bottom - m.anim.bottom)
    }
    await page.waitForTimeout(90)
  }
  return worst
}

async function phone(theme) {
  const width = 390, height = 844, insets = { top: 47, bottom: 34 }
  const tag = `${theme}@390`
  const check = (cond, msg) => { if (!cond) failures.push(`${tag}: ${msg}`) }
  const { context, page, errors } = await openFixture({ width, height, theme, insets })
  await page.evaluate(() => window.loadingTest.show('Saving…'))
  await page.locator('.loading-overlay').waitFor()
  await page.waitForTimeout(250)

  const down = await measure(page)
  check(down.env.top === insets.top && down.env.bottom === insets.bottom, `safe-area emulation not active (${JSON.stringify(down.env)})`)
  check(near(down.overlay.top, 0) && near(down.overlay.bottom, height) && near(down.overlay.left, 0) && near(down.overlay.right, width), `overlay ${JSON.stringify(down.overlay)} does not cover 0–${height}`)
  check(down.padding[0] === `${insets.top}px` && down.padding[2] === `${insets.bottom}px` && down.padding[1] === '24px' && down.padding[3] === '24px', `overlay padding ${down.padding}`)
  const safeMidDown = (insets.top + (height - insets.bottom)) / 2
  check(near(centre(down.card).x, width / 2), `card centre x ${centre(down.card).x}, wanted ${width / 2}`)
  check(near(centre(down.card).y, safeMidDown), `card centre y ${centre(down.card).y}, wanted ${safeMidDown} (centre of the safe band)`)
  check(near(centre(down.anim).x, centre(down.card).x), `animation box off the card centre (${centre(down.anim).x} vs ${centre(down.card).x})`)
  check(down.pulse && !down.cradle, `default animation is not the pulse (pulse ${down.pulse}, cradle ${down.cradle})`)
  check(down.dots.length === 3, `${down.dots.length} dots`)
  const dotRow = down.dots.length ? (down.dots[0].left + down.dots[2].right) / 2 : NaN
  check(near(dotRow, centre(down.anim).x), `dot row centre ${dotRow} vs animation centre ${centre(down.anim).x}`)
  const overshootDown = await dotsInside(page)
  check(overshootDown <= 0.5, `a dot leaves the animation box by ${overshootDown.toFixed(1)}px`)
  check(down.focused && down.role === 'status' && down.live === 'polite' && down.busy === 'true', `a11y state changed (focused ${down.focused}, role ${down.role}, live ${down.live}, busy ${down.busy})`)
  check(down.bodyPos === 'fixed', `scroll lock missing (${down.bodyPos})`)
  const ratio = contrast(down.colors.color, down.colors.background)
  check(ratio >= 4.5, `card contrast ${ratio.toFixed(2)}`)
  await page.screenshot({ path: path.join(OUT, `loading-center-${theme}-390.png`) })

  // Keyboard up: visible viewport 544 tall.
  await setViewport(page, { height: 544 }, 'resize')
  await page.waitForTimeout(150)
  const up = await measure(page)
  check(near(up.overlay.top, 0) && near(up.overlay.bottom, 544), `overlay ${up.overlay.top}–${up.overlay.bottom} with the keyboard up, wanted 0–544`)
  const safeMidUp = (insets.top + (544 - insets.bottom)) / 2
  check(near(centre(up.card).y, safeMidUp), `card centre y ${centre(up.card).y} with the keyboard up, wanted ${safeMidUp}`)
  check(up.card.bottom <= 544 - insets.bottom + 0.5, `card bottom ${up.card.bottom} under the keyboard line`)
  check(near(centre(up.card).x, width / 2), `card centre x ${centre(up.card).x} with the keyboard up`)
  await page.screenshot({ path: path.join(OUT, `loading-center-${theme}-390-keyboard.png`) })

  // Panned visual viewport (iOS revealing an input): the overlay follows.
  await setViewport(page, { height: 544, offsetTop: 100 }, 'scroll')
  await page.waitForTimeout(150)
  const panned = await measure(page)
  check(near(panned.overlay.top, 100) && near(panned.overlay.bottom, 644), `overlay ${panned.overlay.top}–${panned.overlay.bottom} after a 100px pan, wanted 100–644`)
  check(near(centre(panned.card).y, 100 + safeMidUp), `card centre y ${centre(panned.card).y} after the pan, wanted ${100 + safeMidUp}`)

  await setViewport(page, null, 'resize')
  await page.waitForTimeout(100)
  const back = await measure(page)
  check(near(back.overlay.bottom, height) && near(centre(back.card).y, safeMidDown), `overlay did not return after the keyboard (${back.overlay.bottom}, ${centre(back.card).y})`)

  await page.evaluate(() => window.loadingTest.hide())
  await page.locator('.loading-overlay').waitFor({ state: 'detached' })
  const after = await page.evaluate(() => ({ busy: document.body.getAttribute('aria-busy'), bodyPos: document.body.style.position || '' }))
  check(after.busy === null && after.bodyPos === '', `cleanup (${JSON.stringify(after)})`)
  check(errors.length === 0, `console: ${errors.join(' | ')}`)
  const rect = (r) => r && { top: +r.top.toFixed(1), bottom: +r.bottom.toFixed(1), left: +r.left.toFixed(1), right: +r.right.toFixed(1) }
  report.push({ tag, env: down.env, padding: down.padding, keyboardDown: { overlay: rect(down.overlay), card: rect(down.card), cardCentre: centre(down.card), anim: rect(down.anim), dotOvershoot: +overshootDown.toFixed(2), contrast: +ratio.toFixed(2) }, keyboardUp: { overlay: rect(up.overlay), card: rect(up.card), cardCentre: centre(up.card) }, panned: { overlay: rect(panned.overlay), cardCentre: centre(panned.card) }, errors: errors.length })
  await context.close()
}

async function reduced() {
  const tag = 'reduced-motion@390'
  const check = (cond, msg) => { if (!cond) failures.push(`${tag}: ${msg}`) }
  const { context, page, errors } = await openFixture({ width: 390, height: 844, theme: 'light', insets: { top: 47, bottom: 34 }, reducedMotion: true })
  await page.evaluate(() => window.loadingTest.show('Saving…'))
  await page.locator('.loading-overlay').waitFor()
  await page.waitForTimeout(150)
  const m = await measure(page)
  check(m.staticDots && !m.pulse, `reduced motion: static ${m.staticDots}, pulse ${m.pulse}`)
  check(near(centre(m.card).x, 195) && near(centre(m.card).y, (47 + 810) / 2), `reduced-motion card centre ${JSON.stringify(centre(m.card))}`)
  await page.screenshot({ path: path.join(OUT, 'loading-center-reduced-390.png') })
  check(errors.length === 0, `console: ${errors.join(' | ')}`)
  report.push({ tag, staticDots: m.staticDots, cardCentre: centre(m.card) })
  await context.close()
}

async function desktop() {
  const width = 1440, height = 900
  const tag = 'light@1440'
  const check = (cond, msg) => { if (!cond) failures.push(`${tag}: ${msg}`) }
  const { context, page, errors } = await openFixture({ width, height, theme: 'light' })
  await page.evaluate(() => window.loadingTest.show('Saving…'))
  await page.locator('.loading-overlay').waitFor()
  await page.waitForTimeout(250)
  const m = await measure(page)
  check(near(m.overlay.top, 0) && near(m.overlay.bottom, height) && near(m.overlay.right, width), `overlay ${JSON.stringify(m.overlay)}`)
  check(near(centre(m.card).x, width / 2) && near(centre(m.card).y, height / 2), `card centre ${JSON.stringify(centre(m.card))}, wanted (${width / 2}, ${height / 2})`)
  check(m.padding.every(p => p === '24px'), `desktop padding ${m.padding}`)
  const overshoot = await dotsInside(page)
  check(overshoot <= 0.5, `a dot leaves the animation box by ${overshoot.toFixed(1)}px`)
  await page.screenshot({ path: path.join(OUT, 'loading-center-light-1440.png') })
  await page.evaluate(() => window.loadingTest.hide())
  await page.locator('.loading-overlay').waitFor({ state: 'detached' })
  check(errors.length === 0, `console: ${errors.join(' | ')}`)
  report.push({ tag, overlay: m.overlay, cardCentre: centre(m.card), dotOvershoot: +overshoot.toFixed(2), errors: errors.length })
  await context.close()
}

await phone('light')
await phone('dark')
await reduced()
await desktop()
await browser.close()
console.log(JSON.stringify(report, null, 2))
if (failures.length) { console.error('FAILURES:\n' + failures.join('\n')); process.exit(1) }
console.log(`OK — screenshots in ${OUT}`)
