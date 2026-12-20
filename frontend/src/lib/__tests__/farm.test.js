import { test } from 'node:test'
import assert from 'node:assert/strict'
import { plotState, secondsLeft, fmtDuration, groupShop, sellTotal, canSteal, dayPhase, chicagoDayPhase, tutorialStep } from '../farm.js'
import { translate } from '../../i18n/dict.js'

const now = Date.UTC(2026, 11, 19, 12)
const ready = new Date(now + 3600000).toISOString()
test('countdowns clamp elapsed and invalid timestamps, preserve UTC and long durations', () => {
  assert.equal(secondsLeft(ready, now), 3600)
  assert.equal(secondsLeft(ready.slice(0, -1), now), 3600)
  assert.equal(secondsLeft('bad', now), 0)
  assert.equal(secondsLeft(null, now), 0)
  assert.equal(secondsLeft(ready, now + 3600001), 0)
  assert.equal(fmtDuration(172801), '48:00:01')
})
test('only server state enables harvest; expired cosmetic countdown asks for reconciliation', () => {
  assert.equal(plotState({ crop: null, state: 'empty' }, now), 'empty')
  assert.equal(plotState({ crop: null, state: 'withered_cleared' }, now), 'withered_cleared')
  assert.equal(plotState({ crop: 'carrot', state: 'growing', ready_at: ready }, now), 'growing')
  assert.equal(plotState({ crop: 'carrot', state: 'growing', ready_at: ready }, now + 3600001), 'checking')
  assert.equal(plotState({ crop: 'carrot', state: 'ripe', ready_at: ready }, now), 'ripe')
  assert.equal(plotState({ crop: 'durian', state: 'growing', ready_at: new Date(now - 1).toISOString(), durian: { next_fruit_at: ready } }, now), 'growing')
})
test('shop retains server order and prices; sell totals use supplied unit prices', () => {
  const categories = [{ key: 'grain', items: [{ slug: 'wheat' }] }, { key: 'fruit', items: [] }]
  assert.deepEqual(groupShop({ categories }), categories)
  assert.deepEqual(groupShop(null), [])
  assert.equal(sellTotal([{ crop: 'carrot', quantity: 5 }, { crop: 'wheat', quantity: 3 }], { carrot: 1, wheat: 2 }), 11)
  assert.equal(sellTotal([], {}), 0)
})
test('stealing requires explicit permission, ripe state, inventory space and daily allowance', () => {
  const plot = { state: 'ripe', stealable: true, stolen_by_me: false }
  const me = { steals_today: 9, steal_cap: 10, warehouse_count: 199, warehouse_cap: 200 }
  assert.ok(canSteal(plot, me))
  for (const change of [{ state: 'growing' }, { stealable: false }, { stealable: undefined }, { stolen_by_me: true }]) assert.equal(canSteal({ ...plot, ...change }, me), false)
  assert.equal(canSteal(plot, { ...me, steals_today: 10 }), false)
  assert.equal(canSteal(plot, { ...me, warehouse_count: 200 }), false)
})
test('every farm API error and crop name resolves in both languages', () => {
  const codes = 'FARM_NOT_VISIBLE BAD_SLOT PLOT_LOCKED PLOT_NOT_EMPTY UNKNOWN_CROP CROP_LOCKED CROP_LIMIT_EXCEEDED INSUFFICIENT_COINS RATE_LIMITED NOT_RIPE PLOT_EMPTY WAREHOUSE_FULL ALREADY_HARVESTED SELF_STEAL PROTECTED ALREADY_STOLEN OWNER_PROTECTED DAILY_LIMIT BAD_ITEMS NOT_ENOUGH_STOCK BAD_ITEM ALREADY_UNLOCKED MAX_PLOTS LEVEL_ONLY_CROP ALREADY_RIPE ITEM_ALREADY_USED NO_ITEM BAD_EVENT'.split(' ')
  for (const lang of ['en', 'zh']) {
    for (const code of codes) assert.notEqual(translate(lang, `errors.${code}`), `errors.${code}`)
    for (const crop of 'carrot wheat soybean corn rapeseed sunflower cotton strawberry watermelon grape mango durian'.split(' ')) assert.notEqual(translate(lang, `farm.crop.${crop}`), `farm.crop.${crop}`)
  }
})

test('standalone shop plot title and ripe-friend plurals render without raw placeholders', () => {
  assert.equal(translate('en', 'farm.plotItem'), 'Plot')
  assert.equal(translate('zh', 'farm.plotItem'), '\u5730\u5757')
  assert.equal(translate('en', 'farm.friendRipe', { n: 1, count: 1 }), '1 ripe plot')
  assert.equal(translate('en', 'farm.friendRipe', { n: 2, count: 2 }), '2 ripe plots')
  assert.equal(translate('zh', 'farm.friendRipe', { n: 1, count: 1 }), '1 \u5757\u5730\u5df2\u6210\u719f')
})


test('Chicago day/night boundaries are independent of browser timezone and DST', () => {
  for (const hour of [0, 5, 18, 23]) assert.equal(dayPhase(hour), 'night')
  for (const hour of [6, 12, 17]) assert.equal(dayPhase(hour), 'day')
  assert.equal(chicagoDayPhase(Date.parse('2026-12-20T11:59:00Z')), 'night')
  assert.equal(chicagoDayPhase(Date.parse('2026-12-20T12:00:00Z')), 'day')
  assert.equal(chicagoDayPhase(Date.parse('2026-07-20T11:00:00Z')), 'day')
  assert.equal(chicagoDayPhase(Date.parse('2026-07-20T23:00:00Z')), 'night')
})
test('tutorial resumes only from server plots and warehouse, never cosmetic time', () => {
  const empty = { slot: 0, crop: null, state: 'empty', crop_seq: 0 }
  const warehouse = { items: [] }
  assert.equal(tutorialStep({}), null)
  assert.equal(tutorialStep({ plots: [empty], warehouse }), 'plant')
  assert.equal(tutorialStep({ plots: [{ ...empty, crop: 'carrot', state: 'growing', ready_at: '2000-01-01T00:00:00Z', crop_seq: 1 }], warehouse }), 'grow')
  assert.equal(tutorialStep({ plots: [{ ...empty, crop: 'carrot', state: 'ripe', crop_seq: 1 }], warehouse }), 'harvest')
  assert.equal(tutorialStep({ plots: [{ ...empty, crop_seq: 1 }] }), null)
  assert.equal(tutorialStep({ plots: [{ ...empty, crop_seq: 1 }], warehouse: { items: [{ crop: 'carrot', quantity: 10 }] } }), 'sell')
  assert.equal(tutorialStep({ plots: [{ ...empty, crop_seq: 1 }], warehouse }), 'complete')
})
