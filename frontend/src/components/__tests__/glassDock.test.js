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

const HORIZON = { username: 'horizon', role: 'horizon' }
const render = (path, props = {}) => renderToStaticMarkup(
  React.createElement(StaticRouter, { location: path },
    React.createElement(LangProvider, { user: null },
      React.createElement(GlassDock, { user: HORIZON, ...props }))),
)
const links = (html) => [...html.matchAll(/<a [^>]*href="([^"]+)"[^>]*>/g)].map(m => ({ href: m[1], tag: m[0] }))

test('a group page renders one labelled nav with its three pages', () => {
  const html = render('/tasks')
  assert.equal((html.match(/<nav /g) || []).length, 1)
  assert.match(html, /aria-label="Trade pages"/)
  assert.match(html, /data-group="trade"/)
  assert.deepEqual(links(html).map(l => l.href), ['/market', '/tasks', '/sublets'])
  for (const label of ['Market', 'Tasks', 'Housing']) assert.ok(html.includes(`>${label}</span>`), label)
})

test('the current page, and only it, is marked; the thumb is told where to sit', () => {
  const html = render('/tasks')
  const current = links(html).filter(l => l.tag.includes('aria-current="page"'))
  assert.deepEqual(current.map(l => l.href), ['/tasks'])
  assert.equal((html.match(/glass-dock__item is-active/g) || []).length, 1)
  assert.match(html, /--dock-n:3/)
  assert.match(html, /--dock-i:1/)
  assert.ok(!html.includes('is-idle'))
})

test('on FX the trade bar shows with nothing selected', () => {
  const html = render('/fx')
  assert.deepEqual(links(html).map(l => l.href), ['/market', '/tasks', '/sublets'])
  assert.ok(!html.includes('aria-current'))
  assert.match(html, /glass-dock__thumb is-idle/)
})

test('short names are used where the menu name is long', () => {
  const game = render('/fun/undercover')
  assert.ok(game.includes('>Gomoku</span>') && game.includes('>Undercover</span>'))
  assert.ok(render('/travel').includes('>Travel</span>'))
})

test('a role without Gomoku gets a two-page bar', () => {
  const html = render('/fun/undercover', { user: { username: 'u', role: 'user' } })
  assert.deepEqual(links(html).map(l => l.href), ['/fun/truth-or-dare', '/fun/undercover'])
  assert.match(html, /--dock-n:2/)
  assert.match(html, /--dock-i:1/)
})

test('nothing is rendered on Home, when suppressed, or with one page left', () => {
  assert.equal(render('/home'), '')
  assert.equal(render('/profile'), '')
  assert.equal(render('/market', { suppressed: true }), '')
  assert.equal(render('/feedback', { user: null }), '')
})

test('counts show on their page only, capped at 99+', () => {
  const html = render('/feedback', { counts: { '/friends': 3, '/market': 0 } })
  assert.equal((html.match(/glass-dock__count/g) || []).length, 1)
  assert.match(html, /glass-dock__count" aria-hidden="true">3</)
  assert.match(html, /class="visually-hidden">3 waiting</)
  assert.match(render('/market', { counts: { '/market': 250 } }), />99\+</)
})

test('away keeps the bar mounted but out of reach (the phone drawer)', () => {
  const html = render('/market', { away: true })
  assert.match(html, /class="glass-dock is-away"/)
  assert.match(html, /<nav [^>]*inert=""/)
})

test('the obstacle list names the chat, the group input and the batch bar', () => {
  for (const sel of ['.fr-page.is-chat', '.gr-chat__input', '.market-bulk-bar', '.gk-room', '.ct-stage.is-round']) assert.ok(DOCK_OBSTACLES.includes(sel), sel)
})

test('the stylesheet keeps its promises', () => {
  const css = readFileSync(resolve(ROOT, 'src/components/GlassDock.css'), 'utf8').replace(/\r\n/g, '\n')
  const tokens = readFileSync(resolve(ROOT, 'src/index.css'), 'utf8').replace(/\r\n/g, '\n')
  // real glass: blur, and the standard property after the prefixed one
  // Literal values, never var(): some iPhone Safari versions drop a custom
  // property in -webkit-backdrop-filter. Light on the base rule, dark on its own.
  const light = 'blur(22px) saturate(175%)', darkBlur = 'blur(22px) saturate(180%) brightness(0.3)'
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
  // fallbacks
  assert.match(css, /@supports not \(\(backdrop-filter: blur\(1px\)\) or \(-webkit-backdrop-filter: blur\(1px\)\)\)/)
  assert.match(css, /@media \(prefers-reduced-transparency: reduce\), \(prefers-contrast: more\)/)
  assert.match(css, /@media \(prefers-reduced-motion: reduce\)/)
  // phone only, clear of the home indicator
  assert.match(css, /@media \(min-width: 768px\) \{\s*\.glass-dock \{ display: none; \}/)
  assert.match(css, /bottom: calc\(var\(--dock-gap\) \+ env\(safe-area-inset-bottom, 0px\)\)/)
  // the page makes room
  assert.match(css, /body\.has-dock \.page-content::after/)
  // every colour is a token defined for both themes; no literal in the component sheet
  assert.ok(!/#[0-9a-f]{3,8}\b|rgba?\(|hsla?\(/i.test(css), 'no colour literals in GlassDock.css')
  const used = [...new Set([...css.matchAll(/var\((--dock-(?:backdrop|tint|edge|sheen|rim|shadow|thumb|ink)[a-z-]*)/g)].map(m => m[1]))]
  assert.ok(used.length >= 10)
  const dark = tokens.slice(tokens.indexOf('[data-theme="dark"] {'))
  for (const name of used) {
    assert.ok(tokens.includes(`\n  ${name}:`), `${name} defined`)
    assert.ok(dark.includes(`\n  ${name}:`), `${name} defined for dark`)
  }
})
