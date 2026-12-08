// Run with: npm test (from frontend/) — plain ES modules, no bundler needed.
//
// The draft / apply / reset contract of the filter sheet lives in pure
// functions so it can be proven here without a DOM; the browser check
// (tests/filter-ux-check.mjs) then exercises the same contract end to end.
import { test } from 'node:test'
import assert from 'node:assert/strict'
import { translate } from '../../i18n/dict.js'
import {
  emptyValue, normalizeValue, countActive, activeChips, toggleOption, removeChip, toParams, fromParams,
} from '../filterState.js'
import {
  marketBrowseSchema, wantedBrowseSchema, listingMatches, wantedMatches, justListedCutoff,
} from '../marketFilters.js'
import { FALLBACK_CATEGORIES } from '../marketEnums.js'

const t = (key, vars) => translate('en', key, vars)
const tz = (key, vars) => translate('zh', key, vars)
const schema = marketBrowseSchema({ t, lang: 'en', categories: FALLBACK_CATEGORIES })
const byKey = key => schema.find(s => s.key === key)

test('Market schema: Brand new is a Condition option and never a Delivery option', () => {
  assert.deepEqual(schema.map(s => s.key), ['category', 'condition', 'delivery', 'justListed'])
  const condition = byKey('condition').options.map(o => o.value)
  const delivery  = byKey('delivery').options.map(o => o.value)
  assert.deepEqual(condition, ['new', 'used_6m', 'used_1y', 'used_1y_plus'])
  assert.deepEqual(delivery, ['pickup', 'delivery'])
  assert.ok(!delivery.includes('new'), 'New must not sit in the Delivery group')
  assert.equal(byKey('condition').options[0].label, 'Brand new')
  assert.equal(byKey('justListed').type, 'toggle')
  assert.equal(byKey('justListed').options[0].label, 'Just listed')
  // Chinese written as escapes so this file stays out of the CJK budget.
  const zhSchema = marketBrowseSchema({ t: tz, lang: 'zh', categories: FALLBACK_CATEGORIES })
  assert.equal(zhSchema.find(s => s.key === 'condition').options[0].label, '\u5168\u65b0')
  assert.equal(zhSchema.find(s => s.key === 'condition').title, '\u6210\u8272')
})

test('Market schema is bound to the URL: cat / cond / del / new', () => {
  assert.deepEqual(schema.map(s => s.param), ['cat', 'cond', 'del', 'new'])
})

test('draft edits never touch the applied value; apply is the only commit', () => {
  const applied = fromParams(schema, k => ({ cat: 'furniture' })[k] ?? null)
  const snapshot = JSON.stringify(applied)
  // Opening the sheet copies the applied value into a draft.
  let draft = normalizeValue(schema, applied)
  draft = toggleOption(schema, draft, 'condition', 'new')
  draft = toggleOption(schema, draft, 'delivery', 'pickup')
  draft = toggleOption(schema, draft, 'justListed', true)
  assert.equal(JSON.stringify(applied), snapshot, 'applied value is untouched while editing')
  assert.deepEqual(draft, { category: ['furniture'], condition: ['new'], delivery: ['pickup'], justListed: true })
  // Toggling again removes the code; the same object is never mutated.
  const before = draft
  draft = toggleOption(schema, draft, 'delivery', 'pickup')
  assert.deepEqual(before.delivery, ['pickup'])
  assert.deepEqual(draft.delivery, [])
  // Apply = the draft becomes the URL patch.
  assert.deepEqual(toParams(schema, draft), { cat: 'furniture', cond: 'new', del: '', new: '1' })
})

test('reset yields every section at its default and an active count of zero', () => {
  const draft = { category: ['kitchen', 'beauty'], condition: ['used_1y'], delivery: ['delivery'], justListed: true }
  assert.equal(countActive(schema, draft), 5)
  const reset = emptyValue(schema)
  assert.deepEqual(reset, { category: [], condition: [], delivery: [], justListed: false })
  assert.equal(countActive(schema, reset), 0)
  assert.deepEqual(toParams(schema, reset), { cat: '', cond: '', del: '', new: '' }, 'every param is dropped')
})

test('active count excludes defaults and matches the chips shown', () => {
  const v = { category: ['clothing'], condition: [], delivery: ['pickup', 'delivery'], justListed: false }
  assert.equal(countActive(schema, v), 3)
  const chips = activeChips(schema, v)
  assert.equal(chips.length, 3)
  assert.deepEqual(chips.map(c => c.label), ['Clothing', 'Pickup', 'Delivery'])
  assert.deepEqual(chips.map(c => c.tone), [undefined, 'info', 'info'])
  // Removing one chip leaves the rest.
  const after = removeChip(schema, v, 'delivery', 'pickup')
  assert.deepEqual(after.delivery, ['delivery'])
  assert.equal(countActive(schema, after), 2)
  // Unknown codes from a hand-edited URL are dropped, not counted.
  assert.equal(countActive(schema, { category: ['ghost'], condition: ['mint'] }), 0)
})

test('URL round trip, including the legacy cond=new link', () => {
  const get = params => k => Object.prototype.hasOwnProperty.call(params, k) ? params[k] : null
  const legacy = fromParams(schema, get({ cond: 'new' }))
  assert.deepEqual(legacy.condition, ['new'])
  assert.equal(countActive(schema, legacy), 1)
  const v = fromParams(schema, get({ cat: 'furniture,kitchen', cond: 'new,used_6m', del: 'pickup', new: '1' }))
  assert.deepEqual(v, { category: ['furniture', 'kitchen'], condition: ['new', 'used_6m'], delivery: ['pickup'], justListed: true })
  assert.deepEqual(toParams(schema, v), { cat: 'furniture,kitchen', cond: 'new,used_6m', del: 'pickup', new: '1' })
  assert.deepEqual(fromParams(schema, get({})), emptyValue(schema))
  assert.deepEqual(fromParams(schema, get({ cat: ',,' })).category, [])
})

test('listingMatches applies condition, delivery (OR), category, search and the moving window', () => {
  const day = 24 * 60 * 60 * 1000
  const now = Date.now()
  const rows = [
    { id: 'a', title: 'Desk lamp', description: '', category: 'furniture', condition: 'new', pickup_available: true, delivery_available: false, created_at: new Date(now).toISOString() },
    { id: 'b', title: 'Old chair', description: 'wooden', category: 'furniture', condition: 'used_1y', pickup_available: false, delivery_available: true, created_at: new Date(now - 10 * day).toISOString() },
    { id: 'c', title: 'Kettle', description: '', category: 'kitchen', condition: undefined, delivery_type: 'both', created_at: new Date(now - 2 * day).toISOString() },
  ]
  const cutoff = justListedCutoff(rows)
  const ids = (filters, query = '') => rows.filter(l => listingMatches(l, filters, { query, newCutoff: cutoff })).map(l => l.id)
  assert.deepEqual(ids(emptyValue(schema)), ['a', 'b', 'c'])
  assert.deepEqual(ids({ condition: ['new'] }), ['a', 'c'], 'a missing condition counts as new, as before')
  assert.deepEqual(ids({ condition: ['used_1y'] }), ['b'])
  assert.deepEqual(ids({ delivery: ['pickup'] }), ['a', 'c'])
  assert.deepEqual(ids({ delivery: ['delivery'] }), ['b', 'c'])
  assert.deepEqual(ids({ delivery: ['pickup', 'delivery'] }), ['a', 'b', 'c'], 'two delivery chips mean either')
  assert.deepEqual(ids({ category: ['kitchen'] }), ['c'])
  assert.deepEqual(ids({ justListed: true }), ['a', 'c'], '7 days back from the newest listing')
  assert.deepEqual(ids({ condition: ['new'], delivery: ['pickup'], category: ['furniture'] }), ['a'])
  assert.deepEqual(ids({}, 'WOOD'), ['b'])
  assert.deepEqual(ids({}, 'nothing here'), [])
})

test('Wanted schema: single category (All) + single condition (Any); exact condition match', () => {
  const ws = wantedBrowseSchema({ t, lang: 'en', categories: FALLBACK_CATEGORIES })
  assert.deepEqual(ws.map(s => [s.key, s.type]), [['category', 'single'], ['condition', 'single']])
  assert.deepEqual(emptyValue(ws), { category: '', condition: 'any' })
  assert.equal(ws[0].options[0].label, 'All categories')
  assert.deepEqual(ws[1].options.map(o => o.value), ['any', 'new', 'used'])
  assert.equal(countActive(ws, emptyValue(ws)), 0)
  let v = toggleOption(ws, emptyValue(ws), 'category', 'kitchen')
  v = toggleOption(ws, v, 'condition', 'used')
  assert.equal(countActive(ws, v), 2)
  assert.deepEqual(activeChips(ws, v).map(c => c.label), ['Kitchen', 'Used'])
  assert.deepEqual(removeChip(ws, v, 'condition', 'used'), { category: 'kitchen', condition: 'any' })
  assert.deepEqual(toParams(ws, v), {}, 'Wanted filters live in state, not the URL')
  const posts = [{ id: 1, category: 'kitchen', condition: 'used' }, { id: 2, category: 'kitchen', condition: 'any' }, { id: 3, category: 'beauty', condition: 'new' }]
  assert.deepEqual(posts.filter(w => wantedMatches(w, v)).map(w => w.id), [1])
  assert.deepEqual(posts.filter(w => wantedMatches(w, { category: '', condition: 'any' })).map(w => w.id), [1, 2, 3])
  assert.deepEqual(posts.filter(w => wantedMatches(w, { category: '', condition: 'new' })).map(w => w.id), [3])
})

test('filter sheet copy exists in both languages', () => {
  assert.equal(t('market.filters.showResults', { count: 1, n: '1' }), 'Show 1 result')
  assert.equal(t('market.filters.showResults', { count: 12, n: '12' }), 'Show 12 results')
  assert.equal(t('market.filters.activeCount', { n: '2' }), 'Filters, 2 active')
  assert.equal(t('market.filters.remove', { label: 'Pickup' }), 'Remove filter: Pickup')
  assert.ok(tz('market.filters.showResults', { count: 3, n: '3' }).includes('3'))
  for (const key of ['title', 'button', 'reset', 'apply', 'condition', 'quick', 'justListedHint', 'applied']) {
    assert.ok(!/\p{Script=Han}/u.test(t(`market.filters.${key}`)), `en ${key} has no CJK`)
    assert.ok(/\p{Script=Han}/u.test(tz(`market.filters.${key}`)), `zh ${key} is Chinese`)
  }
  assert.ok(/\p{Script=Han}/u.test(tz('market.wanted.emptyFiltered')))
})
