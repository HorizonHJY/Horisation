// Run with: npm test (from frontend/). Rendered through Vite's ssrLoadModule,
// like profileListings.test.js.
import { test, after } from 'node:test'
import assert from 'node:assert/strict'
import { resolve, dirname } from 'node:path'
import { fileURLToPath } from 'node:url'
import React from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { MemoryRouter } from 'react-router-dom'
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
const { default: SwipeDeck } = await vite.ssrLoadModule('/src/components/SwipeDeck.jsx')
const { default: StallStack } = await vite.ssrLoadModule('/src/components/StallStack.jsx')
const { LangProvider } = await vite.ssrLoadModule('/src/i18n/index.jsx')

const SLOTS = ['hot', 'fresh', 'rotate']
const items = Array.from({ length: 5 }, (_, i) => ({
  id: `l${i}`, slot: SLOTS[i] || null, title: `Item ${i}`, description: `About item ${i}`,
  price: 10 + i, original_price: i === 0 ? 40 : null, condition: 'new',
  pickup_available: true, delivery_available: i === 1,
  seller_username: 'sam', seller_display: 'Sam', seller_avatar: null,
  images: [{ url: `https://photos.test/${i}.jpg` }],
}))
const render = (Component, props) => renderToStaticMarkup(
  React.createElement(MemoryRouter, null,
    React.createElement(LangProvider, { user: null }, React.createElement(Component, props))),
)
const text = html => html.replace(/<[^>]+>/g, ' ').replace(/\s+/g, ' ').trim()

test('the deck shows the top card and the next two, each a real listing with its photo', () => {
  const html = render(SwipeDeck, { items, onSwipe() {} })
  const cards = html.split('<a ').slice(1)
  assert.equal(cards.length, 3)
  cards.forEach((card, depth) => {
    assert.ok(card.includes(`swipe-card swipe-card--${depth}`))
    assert.ok(card.includes(`href="/market/l/l${depth}?from=rail"`))
    assert.ok(card.includes(`src="https://photos.test/${depth}.jpg"`))
    assert.ok(card.includes('draggable="false"'))
    assert.equal(card.includes('tabindex="-1"'), depth > 0, 'only the top card takes focus')
  })
  assert.ok(html.includes('data-nodrag'), 'the page-wide mouse drag scroll leaves the deck alone')
  assert.ok(cards[0].includes('<s>$40'), 'the original price is struck')
})

test('a card says only what the listing says: no hints, no instructions', () => {
  const html = render(SwipeDeck, { items: items.slice(3), onSwipe() {} })
  assert.equal(text(html), '$13.00 Item 3 About item 3 S Sam Brand new Pickup $14.00 Item 4 About item 4 S Sam Brand new Pickup')
  assert.ok(!html.includes('swipe-face__slot'), 'only the rail picks carry a slot tag')
  assert.equal((render(SwipeDeck, { items, onSwipe() {} }).match(/swipe-face__slot/g) || []).length, 3)
})

test('the home stack is the same face, still, five deep, and every card leads to the swipe page', () => {
  const html = render(StallStack, { items })
  assert.ok(html.startsWith('<div class="stall-stack is-seen">'), 'fanned out where nothing can tell when it is seen')
  assert.ok(html.includes('swipe-deck swipe-deck--still'))
  const links = html.match(/href="[^"]+"/g)
  assert.deepEqual(links, Array(5).fill('href="/market/swipe"'))
  assert.equal((html.match(/tabindex="-1" aria-hidden="true"/g) || []).length, 4, 'only the top card is focusable and read out')
})
