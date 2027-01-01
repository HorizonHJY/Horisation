// Run with: npm test (from frontend/). GlassDock is JSX, so it is compiled
// through the project's own Vite config (ssrLoadModule) and rendered with
// react-dom/server. What the markup says, plus the promises the stylesheet
// makes (fallbacks, safe area, desktop off). Taps, the sliding thumb and the
// obstacles are covered in a real browser by tests/glass-dock-check.mjs.
import { test, after } from 'node:test'
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { resolve, dirname } from 'node:path'
import { fileURLToPath } from 'node:url'
import React from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { StaticRouter } from 'react-router-dom/server.js'
import { createServer } from 'vite'

const ROOT = resolve(dirname(fileURLToPath(import.meta.url)), '../../..')   // frontend/
const vite = await createServer({
  configFile: resolve(ROOT, 'vite.config.js'),
  root: ROOT,
  appType: 'custom',
  logLevel: 'error',
  server: { middlewareMode: true, hmr: false, watch: null },
  optimizeDeps: { noDiscovery: true, include: [] },
})
after(() => vite.close())
const { default: GlassDock, DOCK_OBSTACLES } = await vite.ssrLoadModule('/src/components/GlassDock.jsx')
const { LangProvider } = await vite.ssrLoadModule('/src/i18n/index.jsx')
const { AuthContext } = await vite.ssrLoadModule('/src/App.jsx')
const { setMyPet } = await vite.ssrLoadModule('/src/lib/myPet.js')
const { writeSetting } = await vite.ssrLoadModule('/src/lib/displaySettings.js')

const HORIZON = { username: 'horizon', role: 'horizon' }
const render = (path, props = {}, siteTheme) => renderToStaticMarkup(
  React.createElement(StaticRouter, { location: path },
    React.createElement(AuthContext.Provider, { value: { siteTheme } },
      React.createElement(LangProvider, { user: null },
        React.createElement(GlassDock, { user: HORIZON, ...props })))),
)
// the bar comes first in the markup, then the menu its logo raises
const parts = (html) => { const at = html.indexOf('<nav id="dock-menu"'); return { bar: html.slice(0, at), menu: html.slice(at) } }
const links = (html) => [...html.matchAll(/<a [^>]*href="([^"]+)"[^>]*>/g)].map(m => ({ href: m[1], tag: m[0] }))
const inBar = (html) => links(parts(html).bar), inMenu = (html) => links(parts(html).menu)
const logo = (html) => html.match(/<button[^>]*class="glass-dock__logo"[^>]*>/)[0]

test('in a section: its pages in one labelled nav, its name under the logo', () => {
  const html = render('/tasks')
  assert.match(html, /<nav class="glass-dock__pages" aria-label="Community pages"/)
  assert.match(html, /data-section="community"/)
  assert.match(html, /glass-dock__where">Community</)
  assert.deepEqual(inBar(html).map(l => l.href), ['/market', '/tasks', '/sublets', '/fx'])
  assert.deepEqual(inBar(render('/farm')).map(l => l.href), ['/fun/tests', '/fun/games', '/fun/party'])
})

test('the current page, and only it, is marked, and the pill stands on it', () => {
  const html = render('/sublets')
  for (const mark of ['aria-current="page"', 'is-active']) assert.deepEqual(inBar(html).filter(l => l.tag.includes(mark)).map(l => l.href), ['/sublets'])
  assert.match(html, /glass-dock__thumb" aria-hidden="true" style="transform:translateX\(200%\)"/)
  assert.deepEqual(inBar(render('/farm')).filter(l => l.tag.includes('is-active')).map(l => l.href), ['/fun/games'])
})

test('on Home and in Settings: the sections, none marked, no pill', () => {
  for (const [path, name] of [['/home', 'Home'], ['/profile', 'Settings'], ['/admin/system', 'Settings'], ['/u/mia', 'Home']]) {
    const html = render(path)
    assert.match(html, /glass-dock__pages is-sections/, path)
    assert.ok(html.includes(`glass-dock__where">${name}<`), path)
    assert.deepEqual(inBar(html).map(l => l.tag.match(/aria-label="([^"]+)"/)[1]), ['Community', 'Social', 'Fun', 'Tools'], path)
    assert.ok(!html.includes('glass-dock__thumb') && !parts(html).bar.includes('aria-current'), path)
  }
})

test('the menu: Home, every section, Settings; the row you are in marked; shut and out of reach at first', () => {
  const html = render('/friends')
  assert.deepEqual(inMenu(html).map(l => l.href), ['/home', '/market', '/friends', '/fun/tests', '/hormemo', '/profile'])
  assert.deepEqual(inMenu(html).filter(l => l.tag.includes('aria-current')).map(l => l.href), ['/friends'])
  assert.match(html, /<nav id="dock-menu"[^>]*inert=""/)
  assert.match(logo(html), /aria-expanded="false" aria-controls="dock-menu" aria-label="Social, Open the menu"/)
})

test('counts: on their page, on their section, capped at 99+, and a dot on the logo for what is elsewhere', () => {
  const counts = { '/friends': 3, '/market': 0 }
  const there = render('/feedback', { counts })
  assert.match(inBar(there).find(l => l.href === '/friends').tag, /aria-label="Chats, 3 waiting"/)
  assert.equal((parts(there).bar.match(/glass-dock__count/g) || []).length, 1)
  assert.ok(!there.includes('glass-dock__dot'))
  const elsewhere = render('/market', { counts })
  assert.match(elsewhere, /glass-dock__dot/)
  assert.match(logo(elsewhere), /aria-label="Community, Open the menu, 3 waiting"/)
  assert.match(parts(elsewhere).menu, /dock-menu__count" aria-label="3 waiting">3</)
  const home = render('/home', { counts })
  assert.match(inBar(home).find(l => l.href === '/friends').tag, /aria-label="Social, 3 waiting"/)
  assert.ok(!home.includes('glass-dock__dot'))
  assert.match(render('/market', { counts: { '/market': 250 } }), />99\+</)
})

test('a role without Bill Split gets the other two tools; a guest gets no Settings', () => {
  const html = render('/travel', { user: { username: 'u', role: 'user' } })
  assert.deepEqual(inBar(html).map(l => l.href), ['/hormemo', '/travel'])
  assert.match(html, /--dock-slots:2/)
  assert.ok(!inMenu(render('/market', { user: null })).some(l => l.href === '/profile'))
})

test('the cat: on the dock, not on its own page, not during a holiday, not when switched off', () => {
  const cat = (path, siteTheme) => render(path, {}, siteTheme).includes('pet-lane--nav')
  globalThis.window = {}                       // a holiday is only looked up in a browser
  setMyPet('horizon', { breed: 'tuxedo', stage: 'adult' })
  assert.deepEqual([cat('/home', 'none'), cat('/pet', 'none'), cat('/home', 'christmas')], [true, false, false])
  writeSetting('pet_roam', 'off')
  assert.deepEqual([cat('/home', 'none'), cat('/home', 'christmas')], [false, false])
  writeSetting('pet_roam', 'on')
  assert.ok(cat('/home', 'none'))
  setMyPet(null, null)
  delete globalThis.window
})

test('short names are used where the menu name is long, the full one is read out', () => {
  assert.ok(render('/travel').includes('>Travel</span>'))
  assert.match(inBar(render('/feedback'))[1].tag, /aria-label="Message Board"/)
})

test('the obstacle list names the chat, the batch bar and the game rooms', () => {
  for (const sel of ['.fr-page.is-chat', '.market-bulk-bar', '.gk-room', '.cp-play', '.ct-stage.is-round']) assert.ok(DOCK_OBSTACLES.includes(sel), sel)
})

test('the stylesheet keeps its promises', () => {
  const css = readFileSync(resolve(ROOT, 'src/components/GlassDock.css'), 'utf8').replace(/\r\n/g, '\n')
  const tokens = readFileSync(resolve(ROOT, 'src/index.css'), 'utf8').replace(/\r\n/g, '\n')
  // real glass: blur, and the standard property after the prefixed one
  // Literal values, never var(): some iPhone Safari versions drop a custom
  // property in -webkit-backdrop-filter. Light on the base rule, dark on its own.
  const light = 'blur(5px) saturate(190%) contrast(0.46) brightness(1.34)', darkBlur = 'blur(5px) saturate(190%) brightness(0.42)'
  const base = css.slice(css.indexOf('\n.glass-dock {'), css.indexOf('\n}', css.indexOf('\n.glass-dock {')))
  assert.ok(base.includes(`\n  -webkit-backdrop-filter: ${light};\n  backdrop-filter: ${light};`), 'light blur, prefixed first')
  const darkRule = css.match(/\[data-theme="dark"\] \.glass-dock \{([^}]*)\}/)[1]
  assert.ok(darkRule.includes(`\n  -webkit-backdrop-filter: ${darkBlur};\n  backdrop-filter: ${darkBlur};`), 'dark blur, prefixed first')
  assert.ok(!/backdrop-filter:\s*var\(/.test(css), 'no variable in a backdrop-filter')
  assert.ok(!/--dock-(blur|backdrop)/.test(css + tokens), 'the blur variables are gone')
  // the fallback must beat the dark rule too
  assert.match(css, /\.glass-dock,\s*\[data-theme="dark"\] \.glass-dock \{\s*-webkit-backdrop-filter: none;\s*backdrop-filter: none;/)
  // descenders (the g of Housing) fit inside the clipped label
  assert.ok(Number(css.match(/\.glass-dock__label \{[^}]*line-height:\s*([\d.]+)/)[1]) >= 1.3)
  // see-through: the light wash was 0.68 to 0.76 and looked solid
  for (const name of ['hi', 'lo']) assert.ok(Number(tokens.match(new RegExp(`--dock-tint-${name}:\\s*rgba\\([^)]*, ([\\d.]+)\\)`))[1]) <= 0.4, name)
  // fallbacks
  assert.match(css, /@supports not \(\(backdrop-filter: blur\(1px\)\) or \(-webkit-backdrop-filter: blur\(1px\)\)\)/)
  assert.match(css, /@media \(prefers-reduced-transparency: reduce\), \(prefers-contrast: more\)/)
  assert.match(css, /@media \(prefers-reduced-motion: reduce\)/)
  // phone only, clear of the home indicator
  assert.match(css, /@media \(min-width: 768px\) \{\s*\.dock \{ display: none; \}/)
  assert.match(css, /bottom: calc\(var\(--dock-gap\) \+ env\(safe-area-inset-bottom, 0px\)\)/)
  // the page makes room
  assert.match(css, /body\.has-dock \.page-content::after/)
  // every colour is a token defined for both themes; no literal in the component sheet
  assert.ok(!/#[0-9a-f]{3,8}\b|rgba?\(|hsla?\(/i.test(css), 'no colour literals in GlassDock.css')
  const used = [...new Set([...css.matchAll(/var\((--dock-(?:tint|edge|sheen|glow|rim|shadow|thumb|ink|line|menu|veil)[a-z-]*)/g)].map(m => m[1]))]
  assert.ok(used.length >= 10)
  const dark = tokens.slice(tokens.indexOf('[data-theme="dark"] {'))
  for (const name of used) {
    assert.ok(tokens.includes(`\n  ${name}:`), `${name} defined`)
    assert.ok(dark.includes(`\n  ${name}:`), `${name} defined for dark`)
  }
})
