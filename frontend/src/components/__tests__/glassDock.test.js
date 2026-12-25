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
// the pages, without the ring's second pictures (is-twin)
const links = (html) => [...html.matchAll(/<a [^>]*href="([^"]+)"[^>]*>/g)].map(m => ({ href: m[1], tag: m[0] })).filter(l => !l.tag.includes('is-twin'))
const LAYOUTS = ['ring', 'row']

for (const layout of LAYOUTS) {
  test(`${layout}: one labelled nav with every page of the group`, () => {
    const html = render('/tasks', { layout })
    assert.equal((html.match(/<nav /g) || []).length, 1)
    assert.match(html, /aria-label="Trade pages"/)
    assert.match(html, /data-group="trade"/)
    assert.ok(html.includes(`data-layout="${layout}"`))
    assert.deepEqual(links(html).map(l => l.href), ['/market', '/tasks', '/sublets', '/fx'])
    assert.equal(links(render('/farm', { layout })).length, 5)
  })

  test(`${layout}: an icon without visible text still has its full name`, () => {
    const names = links(render('/fun/undercover', { layout })).map(l => l.tag.match(/aria-label="([^"]+)"/)?.[1])
    assert.deepEqual(names, ['Online Gomoku', 'Truth or Dare', 'Who Is Undercover', 'Cheese Thief'])
  })

  test(`${layout}: the current page, and only it, is marked`, () => {
    const html = render('/fx', { layout })
    assert.deepEqual(links(html).filter(l => l.tag.includes('aria-current="page"')).map(l => l.href), ['/fx'])
    assert.deepEqual(links(html).filter(l => l.tag.includes('is-active')).map(l => l.href), ['/fx'])
  })

  test(`${layout}: counts show on their page only, are read out, and are capped at 99+`, () => {
    const html = render('/feedback', { layout, counts: { '/friends': 3, '/market': 0 } })
    const friends = links(html).find(l => l.href === '/friends').tag
    assert.match(friends, /aria-label="Friends, 3 waiting"/)
    assert.equal((html.match(/glass-dock__count/g) || []).length, layout === 'ring' ? 2 : 1)   // the ring draws each page twice
    assert.match(html, /glass-dock__count" aria-hidden="true">3</)
    assert.match(render('/market', { layout, counts: { '/market': 250 } }), />99\+</)
  })

  test(`${layout}: a role without Gomoku gets the other three games`, () => {
    const html = render('/fun/undercover', { layout, user: { username: 'u', role: 'user' } })
    assert.deepEqual(links(html).map(l => l.href), ['/fun/truth-or-dare', '/fun/undercover', '/fun/cheese-thief'])
    assert.match(html, /--dock-slots:3/)
  })
}

test('ring: the second picture of a page is hidden from readers and the tab order', () => {
  const twins = [...render('/market', { layout: 'ring' }).matchAll(/<a [^>]*is-twin[^>]*>/g)].map(m => m[0])
  assert.equal(twins.length, 4)
  for (const tag of twins) { assert.match(tag, /aria-hidden="true"/); assert.match(tag, /tabindex="-1"/); assert.ok(!/aria-(current|label)/.test(tag)) }
})

test('row: the pill is told which place to take', () => {
  assert.match(render('/sublets', { layout: 'row' }), /glass-dock__thumb" aria-hidden="true" style="transform:translateX\(200%\)"/)
})

test('short names are used where the menu name is long', () => {
  const game = render('/fun/undercover')
  assert.ok(game.includes('>Gomoku</span>') && game.includes('>Undercover</span>'))
  assert.ok(render('/travel').includes('>Travel</span>'))
})

test('nothing is rendered on Home, when suppressed, or with one page left', () => {
  assert.equal(render('/home'), '')
  assert.equal(render('/profile'), '')
  assert.equal(render('/market', { suppressed: true }), '')
  assert.equal(render('/feedback', { user: null }), '')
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
  const light = 'blur(5px) saturate(190%) contrast(0.56) brightness(1.28)', darkBlur = 'blur(5px) saturate(190%) brightness(0.42)'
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
  assert.match(css, /@media \(min-width: 768px\) \{\s*\.glass-dock \{ display: none; \}/)
  assert.match(css, /bottom: calc\(var\(--dock-gap\) \+ env\(safe-area-inset-bottom, 0px\)\)/)
  // the page makes room
  assert.match(css, /body\.has-dock \.page-content::after/)
  // every colour is a token defined for both themes; no literal in the component sheet
  assert.ok(!/#[0-9a-f]{3,8}\b|rgba?\(|hsla?\(/i.test(css), 'no colour literals in GlassDock.css')
  const used = [...new Set([...css.matchAll(/var\((--dock-(?:tint|edge|sheen|glow|rim|shadow|thumb|ink)[a-z-]*)/g)].map(m => m[1]))]
  assert.ok(used.length >= 10)
  const dark = tokens.slice(tokens.indexOf('[data-theme="dark"] {'))
  for (const name of used) {
    assert.ok(tokens.includes(`\n  ${name}:`), `${name} defined`)
    assert.ok(dark.includes(`\n  ${name}:`), `${name} defined for dark`)
  }
})
