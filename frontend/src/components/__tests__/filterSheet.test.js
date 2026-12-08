// Run with: npm test (from frontend/). FilterSheet is JSX, so it is compiled
// through the project's own Vite config (ssrLoadModule) and rendered with
// react-dom/server — no bundler step, no extra dependency. Interaction
// (tap, apply, reset, Escape) is covered by tests/filter-ux-check.mjs in a
// real browser; this file proves what the markup says before anyone taps.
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
const { default: FilterSheet, FilterTrigger, FilterChips } = await vite.ssrLoadModule('/src/components/FilterSheet.jsx')
const { marketBrowseSchema, wantedBrowseSchema } = await vite.ssrLoadModule('/src/lib/marketFilters.js')
const { FALLBACK_CATEGORIES } = await vite.ssrLoadModule('/src/lib/marketEnums.js')
const { translate } = await vite.ssrLoadModule('/src/i18n/dict.js')
const { LangProvider } = await vite.ssrLoadModule('/src/i18n/index.jsx')

const t = (key, vars) => translate('en', key, vars)
const schema = marketBrowseSchema({ t, lang: 'en', categories: FALLBACK_CATEGORIES })
const render = (Comp, props) => renderToStaticMarkup(
  React.createElement(LangProvider, { user: null }, React.createElement(Comp, props)),
)
const sectionOf = (html, key) => {
  const a = html.indexOf(`data-filter-section="${key}"`)
  assert.ok(a >= 0, `section ${key} rendered`)
  const b = html.indexOf('</fieldset>', a)
  return html.slice(a, b)
}

test('sheet: one dialog, four visible sections in order, New under Condition only', () => {
  const html = render(FilterSheet, { schema, value: {}, onApply() {}, onClose() {} })
  assert.ok(html.includes('role="dialog"') && html.includes('aria-modal="true"'), 'is a modal dialog')
  assert.ok(html.includes('aria-labelledby='), 'labelled by its title')
  assert.ok(html.includes('class="modal-dialog modal-dialog-centered  modal-dialog-scrollable filter-sheet"'), 'scrollable body / fixed footer shell')
  const order = ['category', 'condition', 'delivery', 'justListed'].map(k => html.indexOf(`data-filter-section="${k}"`))
  assert.ok(order.every((i, n) => i >= 0 && (n === 0 || i > order[n - 1])), 'sections render in schema order')
  const condition = sectionOf(html, 'condition')
  const delivery  = sectionOf(html, 'delivery')
  assert.ok(condition.includes('>Brand new<') || condition.includes('Brand new</button>'), 'Brand new is a Condition option')
  assert.ok(condition.includes('Used ~6 months') && condition.includes('Used 1 year+'))
  assert.ok(!delivery.includes('Brand new') && !delivery.includes('New'), 'Delivery holds Pickup / Delivery only')
  assert.ok(delivery.includes('>Pickup</button>') || delivery.includes('Pickup</button>'))
  assert.ok(delivery.includes('Delivery</button>'))
  assert.ok(/<legend[^>]*>Condition<\/legend>/.test(condition) && /<legend[^>]*>Delivery<\/legend>/.test(delivery))
  const quick = sectionOf(html, 'justListed')
  assert.ok(quick.includes('role="switch"') && quick.includes('aria-checked="false"') && quick.includes('Just listed'))
  assert.ok(html.includes('class="modal-footer filter-sheet__footer"'))
  assert.ok(html.includes('>Reset</button>') && html.includes('>Apply</button>'))
  assert.ok(html.includes('aria-label="Close"'))
  assert.ok(!html.includes('overflow-x') && !html.includes('overflowX'), 'nothing in the sheet scrolls sideways')
})

test('sheet: the draft opens as a copy of the applied value; count and preview follow it', () => {
  const value = { category: ['furniture'], condition: ['new'], delivery: [], justListed: true }
  const html = render(FilterSheet, { schema, value, onApply() {}, onClose() {}, previewCount: () => 7 })
  const condition = sectionOf(html, 'condition')
  assert.ok(/aria-pressed="true"[^>]*>(<i[^>]*><\/i>)?Brand new/.test(condition), 'Brand new is pressed')
  assert.ok(/aria-pressed="false"[^>]*>(<i[^>]*><\/i>)?Used ~6 months/.test(condition))
  assert.ok(/aria-pressed="true"[^>]*>(<i[^>]*><\/i>)?Furniture/.test(sectionOf(html, 'category')))
  assert.ok(sectionOf(html, 'justListed').includes('aria-checked="true"'))
  assert.ok(html.includes('aria-label="Filters, 3 active"'), 'header count = 3 (defaults excluded)')
  assert.ok(html.includes('>Show 7 results</button>'), 'Apply previews the draft result count')
  assert.ok(!html.includes('disabled=""'), 'Reset is enabled when the draft is non-default')
})

test('sheet: an all-default draft disables Reset and shows plain Apply', () => {
  const html = render(FilterSheet, { schema, value: { category: [], condition: [], delivery: [], justListed: false }, onApply() {}, onClose() {} })
  assert.ok(/filter-sheet__reset" disabled=""/.test(html), 'Reset disabled when nothing to reset')
  assert.ok(html.includes('>Apply</button>'))
  assert.ok(!html.includes('aria-label="Filters, '), 'no count badge at zero')
})

test('trigger shows the applied count and chips offer one-tap removal + Clear all', () => {
  const value = { category: ['kitchen'], condition: ['new'], delivery: ['pickup'], justListed: false }
  const trigger = render(FilterTrigger, { schema, value, open: false, onClick() {} })
  assert.ok(trigger.includes('aria-haspopup="dialog"') && trigger.includes('aria-expanded="false"'))
  assert.ok(trigger.includes('aria-label="Filters, 3 active"') && trigger.includes('filter-trigger__count'))
  assert.ok(trigger.includes('>3</span>'))
  const none = render(FilterTrigger, { schema, value: {}, open: false, onClick() {} })
  assert.ok(none.includes('aria-label="Filters"') && !none.includes('filter-trigger__count'))

  const chips = render(FilterChips, { schema, value, onChange() {}, summary: '4 results' })
  assert.ok(chips.includes('aria-label="Active filters"'))
  assert.ok(chips.includes('>4 results</span>'))
  for (const label of ['Kitchen', 'Brand new', 'Pickup']) {
    assert.ok(chips.includes(`aria-label="Remove filter: ${label}"`), `${label} chip removable`)
  }
  assert.ok(chips.includes('filter-chip filter-chip--good') && chips.includes('filter-chip filter-chip--info'))
  assert.ok(chips.includes('>Clear all</button>'))
  assert.equal(render(FilterChips, { schema, value: {}, onChange() {} }), '', 'nothing applied → nothing rendered')
})

test('Wanted sheet: radio groups for category and condition; the sub-panel keeps its own state', () => {
  const ws = wantedBrowseSchema({ t, lang: 'en', categories: FALLBACK_CATEGORIES })
  const html = render(FilterSheet, { schema: ws, value: { category: 'beauty', condition: 'any' }, onApply() {}, onClose() {} })
  assert.equal((html.match(/role="radiogroup"/g) || []).length, 2)
  assert.ok(/role="radio" aria-checked="true"[^>]*>(<i[^>]*><\/i>)?Beauty/.test(html))
  assert.ok(/role="radio" aria-checked="true"[^>]*>Any condition/.test(html))
  assert.ok(html.includes('All categories') && html.includes('>New</button>') && html.includes('>Used</button>'))
  assert.ok(!html.includes('data-filter-section="delivery"'), 'Wanted has no delivery section')
})
