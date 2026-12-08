// Run with: npm test (from frontend/). The component is JSX, so it is
// compiled through the project's own Vite config (ssrLoadModule) and
// rendered with react-dom/server — no bundler step, no extra dependency.
import { test, after } from 'node:test'
import assert from 'node:assert/strict'
import { resolve, dirname } from 'node:path'
import { fileURLToPath } from 'node:url'
import React from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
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
const { default: ProfileListings, EMPTY_TEXT } = await vite.ssrLoadModule('/src/components/ProfileListings.jsx')
// The component reads `t` and `fmt` from the language provider; a guest
// (no user) renders English, which is what the public profile shows.
const { LangProvider } = await vite.ssrLoadModule('/src/i18n/index.jsx')

const row = (id, status, over = {}) => ({
  id, status, title: `Item ${id}`, description: 'd', price: 10, original_price: null, category: 'furniture',
  images: [{ url: `https://photos.test/${id}.jpg` }], contact: 'wechat: x', ...over,
})
const render = props => renderToStaticMarkup(
  React.createElement(LangProvider, { user: null }, React.createElement(ProfileListings, props)),
)

test('a sold listing renders with the Sold mask, stamp and badge', () => {
  const html = render({ listings: [row('a', 'active'), row('s', 'sold'), row('r', 'reserved')] })
  const cards = html.split('<div class="col">').slice(1)
  assert.equal(cards.length, 3)
  const [active, sold, reserved] = cards
  assert.ok(sold.includes('market-card__img market-card__img--sold'), 'sold cover gets the grey wash class')
  // The stamp's Chinese gloss, written as escapes so this file stays out of the CJK budget.
  const gloss = String.fromCharCode(0x5df2, 0x552e, 0x51fa)
  assert.ok(sold.includes(`market-card__sold-mark">Sold<span class="zh">${gloss}</span>`), 'rotated bilingual stamp')
  assert.ok(sold.includes('market-card__sold-badge">Sold<'), 'Sold badge in the meta row')
  assert.ok(sold.includes('data-listing-status="sold"'))
  assert.ok(!active.includes('market-card__img--sold') && !active.includes('Sold'), 'active card carries no sold marker')
  assert.ok(reserved.includes('>Reserved<') && !reserved.includes('Sold'), 'reserved card shows Reserved only')
  assert.ok(!html.includes('wechat: x'), 'contact text is never rendered on a profile card')
})

test('image + title are one button that opens the listing; price goes through fmt.money', () => {
  const html = render({ listings: [row('p', 'active', { price: 12.5, original_price: 30 })] })
  assert.ok(html.includes('<button type="button" class="market-card__open"'), 'card has the Market open control')
  assert.ok(html.includes('aria-label="Open listing: Item p"'))
  assert.ok(html.includes('$12.50') && html.includes('$30.00'), 'price and original price in dollars')
  assert.ok(!html.includes('¥'), 'no hard-coded yen sign')
  assert.ok(html.includes('text-decoration:line-through'), 'original price struck through')
})

test('order is the server order and the empty state reads "No listings yet."', () => {
  const html = render({ listings: [row('new', 'active'), row('old', 'sold'), row('older', 'sold')] })
  assert.ok(html.indexOf('Item new') < html.indexOf('Item old') && html.indexOf('Item old') < html.indexOf('Item older'))
  const empty = render({ listings: [] })
  assert.ok(empty.includes('data-profile-empty'))
  assert.ok(empty.includes(EMPTY_TEXT))
  assert.equal(EMPTY_TEXT, 'No listings yet.')
  assert.ok(render({ listings: [], isMe: true }).includes('No listings yet'))
  assert.ok(render({ listings: [], emptyText: 'Nothing sold yet.' }).includes('Nothing sold yet.'))
})
