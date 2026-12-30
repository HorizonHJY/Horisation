import { test } from 'node:test'
import assert from 'node:assert/strict'
import { plotState, secondsLeft, fmtDuration, groupShop, sellTotal, canSteal, skyPhase, chicagoSkyPhase, tutorialStep, growthInfo, artStage, isWilting, plotDetails, menuModel, stolenBubbles, detailText, plotLabel, stagesFor, isPit, fieldPlots, pitOf } from '../farm.js'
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
test("a friend's plot says what is growing and when, never how much", () => {
  const now = Date.parse('2026-12-25T12:00:00Z'), at = ms => new Date(now + ms).toISOString()
  const ripe = { crop: 'corn', state: 'ripe', ready_at: at(-36e5), wither_at: at(40 * 36e5), protected_until: at(-18e5), stolen_by_me: false, yield_left: 987654 }
  const keys = plot => plotDetails(plot, now, true).map(line => line.key)
  assert.deepEqual(keys(ripe), ['farm.detail.witherIn'])
  assert.deepEqual(keys({ ...ripe, stolen_by_me: true }), ['farm.taken', 'farm.detail.witherIn'])
  assert.deepEqual(keys({ ...ripe, protected_until: at(6e5) }), ['farm.detail.protected', 'farm.detail.witherIn'])
  assert.ok(!JSON.stringify(plotDetails(ripe, now, true)).includes('987654'))
})
test('every farm API error and crop name resolves in both languages', () => {
  const codes = 'FARM_NOT_VISIBLE BAD_SLOT PLOT_LOCKED PLOT_NOT_EMPTY UNKNOWN_CROP CROP_LOCKED TREE_NEEDS_PIT PIT_WRONG_CROP INSUFFICIENT_COINS RATE_LIMITED NOT_RIPE PLOT_EMPTY WAREHOUSE_FULL ALREADY_HARVESTED SELF_STEAL PROTECTED ALREADY_STOLEN OWNER_PROTECTED NOTHING_TO_STEAL DAILY_LIMIT BAD_ITEMS NOT_ENOUGH_STOCK BAD_ITEM ALREADY_UNLOCKED MAX_PLOTS LEVEL_ONLY_CROP ALREADY_RIPE ITEM_ALREADY_USED NO_ITEM PIT_NO_SOIL SOIL_MAX NEED_ALL_PLOTS'.split(' ')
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


test('Chicago day/dusk/night boundaries are independent of browser timezone and DST', () => {
  for (const hour of [0, 5, 19, 23]) assert.equal(skyPhase(hour), 'night')
  for (const hour of [6, 12, 16]) assert.equal(skyPhase(hour), 'day')
  for (const hour of [17, 18]) assert.equal(skyPhase(hour), 'dusk')
  assert.equal(chicagoSkyPhase(Date.parse('2026-12-20T11:59:00Z')), 'night')
  assert.equal(chicagoSkyPhase(Date.parse('2026-12-20T12:00:00Z')), 'day')
  assert.equal(chicagoSkyPhase(Date.parse('2026-12-20T23:30:00Z')), 'dusk')
  assert.equal(chicagoSkyPhase(Date.parse('2026-07-20T11:00:00Z')), 'day')
  assert.equal(chicagoSkyPhase(Date.parse('2026-07-20T22:00:00Z')), 'dusk')
  assert.equal(chicagoSkyPhase(Date.parse('2026-07-21T00:00:00Z')), 'night')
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

const iso = offset => new Date(now + offset).toISOString()
const grow = (crop, plantedAgo, readyIn, extra = {}) => ({ slot: 0, crop, state: 'growing', planted_at: iso(-plantedAgo), ready_at: iso(readyIn), ...extra })
test('growth stages follow elapsed share of the growth time and ripe is only the server word', () => {
  assert.equal(growthInfo({ crop: null, state: 'empty' }, now), null)
  const fresh = growthInfo(grow('wheat', 0, 3600000), now)
  assert.deepEqual([fresh.stage, fresh.next, fresh.secondsToNext, fresh.secondsToRipe, fresh.checking], ['sprout', 'growing', 1080, 3600, false])
  const justUnder = growthInfo(grow('wheat', 1079000, 2521000), now)
  assert.deepEqual([justUnder.stage, justUnder.secondsToNext], ['sprout', 1])
  const third = growthInfo(grow('wheat', 1080000, 2520000), now)
  assert.deepEqual([third.stage, third.next, third.secondsToNext, third.secondsToRipe], ['growing', 'ripe', 2520, 2520])
  const nearly = growthInfo(grow('wheat', 3599000, 1000), now)
  assert.deepEqual([nearly.stage, nearly.secondsToRipe, nearly.checking], ['growing', 1, false])
  // The local clock ran out but the server has not said ripe: stay growing, flag checking.
  const zero = growthInfo(grow('wheat', 3600000, 0), now)
  assert.deepEqual([zero.stage, zero.checking, zero.progress], ['growing', true, 1])
  assert.equal(artStage(grow('wheat', 3600000, -5000), now), 'growing')
  const ripe = growthInfo({ crop: 'wheat', state: 'ripe', planted_at: iso(-10), ready_at: iso(-1) }, now)
  assert.deepEqual([ripe.stage, ripe.next, ripe.secondsToRipe, ripe.progress], ['ripe', null, 0, 1])
})
test('fertilizer and the first 60-second carrot use the latest server timestamps', () => {
  // Fertilizer pulls ready_at forward: one hour in, two hours left becomes thirty minutes left.
  assert.equal(growthInfo(grow('corn', 3600000, 7200000), now).stage, 'growing')
  const before = growthInfo(grow('corn', 600000, 7200000), now)
  const after = growthInfo(grow('corn', 600000, 1200000), now)
  assert.deepEqual([before.stage, after.stage, after.secondsToRipe], ['sprout', 'growing', 1200])
  const carrot = at => growthInfo({ crop: 'carrot', state: 'growing', planted_at: iso(0), ready_at: iso(60000) }, now + at)
  assert.deepEqual([carrot(0).stage, carrot(0).secondsToNext, carrot(17000).stage, carrot(18000).stage, carrot(59000).secondsToRipe], ['sprout', 18, 'sprout', 'growing', 1])
  // Missing planted_at cannot divide: fall back to the countdown alone.
  const bare = growthInfo({ crop: 'corn', state: 'growing', ready_at: iso(5000) }, now)
  assert.deepEqual([bare.stage, bare.secondsToNext, bare.checking], ['sprout', 5, false])
})
test('a durian grows in three stages once and then stays a grown tree between fruits', () => {
  const first = growthInfo(grow('durian', 1000, 9000, { durian: { fruits_taken: 0, next_fruit_at: iso(9000) } }), now)
  assert.deepEqual([first.stage, first.mature], ['sprout', false])
  const later = growthInfo(grow('durian', 90000000, -1, { durian: { fruits_taken: 2, next_fruit_at: iso(7200000) } }), now)
  assert.deepEqual([later.stage, later.next, later.mature, later.secondsToNext, later.secondsToRipe, later.checking], ['growing', 'ripe', true, 7200, 7200, false])
  assert.equal(stagesFor('durian').at(-1).key, 'ripe')
  assert.equal(artStage({ crop: null, state: 'withered_cleared' }, now), 'withered')
  assert.equal(artStage({ crop: null, state: 'empty' }, now), 'seed')
})
test('details name the next stage, the ripe time, the yield and the last twelve hours', () => {
  const en = (key, params) => translate('en', key, params), zh = (key, params) => translate('zh', key, params)
  const lines = plotDetails(grow('wheat', 0, 3600000), now)
  assert.deepEqual(lines.map(l => l.key), ['farm.detail.toNext', 'farm.detail.toRipe'])
  assert.deepEqual(plotDetails(grow('wheat', 1800000, 1800000), now).map(l => l.key), ['farm.detail.toRipe'])
  assert.deepEqual(plotDetails(grow('wheat', 3600000, 0), now), [{ key: 'farm.menu.checking' }])
  assert.deepEqual(plotDetails({ crop: null, state: 'empty' }, now), [{ key: 'farm.detail.tapEmpty' }])
  const ripe = { slot: 2, crop: 'wheat', state: 'ripe', yield_left: 8, wither_at: iso(13 * 3600000) }
  assert.equal(isWilting(ripe, now), false)
  assert.deepEqual(plotDetails(ripe, now).map(l => l.key), ['farm.yield', 'farm.detail.witherIn'])
  const late = { ...ripe, wither_at: iso(12 * 3600000) }
  assert.equal(isWilting(late, now), true)
  assert.deepEqual(plotDetails(late, now).map(l => l.key), ['farm.yield', 'farm.detail.wilting'])
  assert.equal(isWilting({ crop: 'durian', state: 'ripe' }, now), false)
  for (const t of [en, zh]) for (const line of [...lines, ...plotDetails(late, now), { key: 'farm.menu.checking' }]) {
    const text = detailText(line, t)
    assert.ok(text && text !== line.key && !/[{}]/.test(text), text)
  }
  assert.equal(plotLabel(grow('wheat', 0, 3600000, { slot: 2 }), now, en), 'Plot 3 · Wheat · ' + en('farm.stage.sprout'))
  assert.match(plotLabel({ slot: 0, crop: null, state: 'empty' }, now, zh), /1/)
})
const crops = [
  { slug: 'carrot', seed: 5, hours: 0.02, planted_now: 9, limit: null },
  { slug: 'wheat', seed: 20, hours: 1, planted_now: 0, limit: null },
  { slug: 'durian', seed: 500, hours: 48, planted_now: 1, limit: null, tree: true },
  { slug: 'mango', seed: 90, hours: 12, planted_now: 0, limit: null, tree: true },
  { slug: 'ghost', seed: null, hours: 1, planted_now: 0, limit: null },
]
const tree_pits = [{ slot: 12, level: 5, crops: ['mango'], unlocked: true }, { slot: 13, level: 6, crops: ['durian'], unlocked: true }]
const me = { coins: 50, unlocked: ['carrot', 'wheat', 'durian', 'mango', 'ghost'], free_seeds: { carrot: 1 }, items: { fertilizer: 2 }, tree_pits }
test('menu: an empty plot offers unlocked seeds and greys the tools', () => {
  for (const plot of [{ crop: null, state: 'empty' }, { crop: null, state: 'withered_cleared' }]) {
    const menu = menuModel({ plot, me, crops, now })
    // No planting limit: nine plots of carrot already, and the seed is still offered. Trees are not field seeds.
    assert.deepEqual(menu.seeds.map(s => s.slug), ['carrot', 'wheat'])
    assert.deepEqual(menu.seeds.map(s => [s.free, s.price, s.disabled, s.reason]), [[true, 0, false, null], [false, 20, false, null]])
    assert.deepEqual([menu.fertilizer, menu.shovel.disabled, menu.hand.disabled, menu.close.disabled], [null, true, true, false])
  }
  assert.ok(menuModel({ plot: { crop: null, state: 'empty' }, me, crops, now, busy: true }).seeds.every(s => s.disabled))
  assert.deepEqual(menuModel({ plot: { crop: null, state: 'empty' }, me: { ...me, unlocked: ['wheat'] }, crops, now }).seeds.map(s => s.slug), ['wheat'])
})
test('menu: a tree pit offers only its own tree, and trees never appear in the field', () => {
  const pit = slot => ({ slot, kind: 'tree', crop: null, state: 'empty' })
  const mango = menuModel({ plot: pit(12), me, crops, now }).seeds
  assert.deepEqual(mango.map(s => [s.slug, s.price, s.disabled, s.reason, s.short]), [['mango', 90, true, 'coins', 40]])
  assert.deepEqual(menuModel({ plot: pit(13), me: { ...me, coins: 500 }, crops, now }).seeds.map(s => [s.slug, s.disabled]), [['durian', false]])
  assert.deepEqual(menuModel({ plot: pit(13), me: { ...me, free_seeds: { durian: 1 } }, crops, now }).seeds.map(s => [s.free, s.price, s.disabled]), [[true, 0, false]])
  // A server that does not send the tree flag: the pit list alone keeps trees out of the field.
  const bare = crops.map(({ tree, ...c }) => c)
  assert.deepEqual(menuModel({ plot: { slot: 0, crop: null, state: 'empty' }, me, crops: bare, now }).seeds.map(s => s.slug), ['carrot', 'wheat'])
  // An older server with neither pits nor flag still offers everything, limit included.
  const old = menuModel({ plot: { slot: 0, crop: null, state: 'empty' }, me: { ...me, tree_pits: undefined, coins: 9999 }, crops: bare.map(c => c.slug === 'durian' ? { ...c, limit: 1 } : c), now }).seeds
  assert.deepEqual(old.map(s => [s.slug, s.reason]), [['carrot', null], ['wheat', null], ['durian', 'limit'], ['mango', null]])
  assert.deepEqual([isPit(pit(12)), isPit({ slot: 3 }), fieldPlots([{ slot: 0 }, pit(12)]).length, pitOf(pit(13), me).level, pitOf({ slot: 13 }, me)], [true, false, 1, 6, null])
  assert.equal(plotLabel(pit(12), now, key => key), 'farm.pit.name · farm.state.empty')
})
test('menu: growing offers fertilizer and the shovel, ripe only the hand, checking only close', () => {
  const growing = menuModel({ plot: grow('wheat', 1000, 3600000), me, crops, now })
  assert.deepEqual([growing.state, growing.seeds.length, growing.fertilizer, growing.shovel.disabled, growing.hand.disabled, growing.hand.reason], ['growing', 0, { count: 2, disabled: false, reason: null }, false, true, 'growing'])
  assert.deepEqual(menuModel({ plot: grow('wheat', 1000, 3600000, { fertilizer_used: true }), me, crops, now }).fertilizer, { count: 2, disabled: true, reason: 'used' })
  assert.deepEqual(menuModel({ plot: grow('wheat', 1000, 3600000), me: { ...me, items: {} }, crops, now }).fertilizer, { count: 0, disabled: true, reason: 'none' })
  const busy = menuModel({ plot: grow('wheat', 1000, 3600000), me, crops, now, busy: true })
  assert.deepEqual([busy.fertilizer.disabled, busy.shovel.disabled], [true, true])
  const ripe = menuModel({ plot: { crop: 'wheat', state: 'ripe', yield_left: 8 }, me, crops, now })
  assert.deepEqual([ripe.seeds.length, ripe.fertilizer, ripe.hand.disabled, ripe.shovel.disabled, ripe.shovel.reason], [0, null, false, true, 'ripe'])
  const checking = menuModel({ plot: grow('wheat', 3600000, 0), me, crops, now })
  assert.deepEqual([checking.state, checking.seeds.length, checking.fertilizer, checking.shovel.reason, checking.hand.reason, checking.close.disabled], ['checking', 0, null, 'checking', 'checking', false])
})
test('menu: soil goes up one level at a time, only in a field that is all owned', () => {
  const soils = [{ price: 0, bonus: 0, hours_pct: 100 }, { price: 2500, bonus: 1, hours_pct: 100 }, { price: 8000, bonus: 2, hours_pct: 90 }, { price: 25000, bonus: 3, hours_pct: 80 }]
  const plots = Array.from({ length: 12 }, (_, slot) => ({ slot, crop: null, state: 'empty' })), pit = { slot: 12, kind: 'tree', crop: null, state: 'empty' }
  const me = { coins: 8000, unlocked: ['wheat'], items: {}, soils, plots: [...plots, pit], tree_pits: [{ slot: 12, crops: ['mango'] }] }
  const up = (plot, change) => menuModel({ plot, me: { ...me, ...change }, now }).upgrade
  assert.deepEqual(up(plots[0]), { level: 1, price: 2500, bonus: 1, faster: 0, disabled: false, reason: null })
  assert.deepEqual(up({ ...plots[0], soil: 1 }), { level: 2, price: 8000, bonus: 2, faster: 10, disabled: false, reason: null })
  const short = up({ ...plots[0], soil: 2 })
  assert.deepEqual([short.disabled, short.reason, short.short], [true, 'coins', 17000])
  assert.equal(up({ ...plots[0], soil: 3 }), null)
  assert.equal(up(pit), null)
  // A tree pit is not one of the twelve.
  const early = up(plots[0], { plots: [...plots.slice(0, 11), pit] })
  assert.deepEqual([early.disabled, early.reason, early.missing], [true, 'plots', 1])
  assert.equal(up(plots[0], { soils: undefined }), null)
  assert.equal(menuModel({ plot: plots[0], me, now, busy: true }).upgrade.disabled, true)
  // The hours beside a seed are the ones this soil will take.
  const crops = [{ slug: 'wheat', seed: 2, hours: 2 }]
  assert.deepEqual([0, 1, 2, 3].map(soil => menuModel({ plot: { ...plots[0], soil }, me, crops, now }).seeds[0].hours), [2, 2, 1.8, 1.6])
  assert.equal(plotLabel({ ...plots[0], soil: 3 }, now, key => key), 'farm.plot · farm.soil.3 · farm.state.empty')
})
test('stolen bubbles report only thefts newer than the watermark, one per plot', () => {
  const events = [
    { id: 9, kind: 'steal', actor: 'bo', actor_display: 'Bo', slot: 1, amount: 1 },
    { id: 8, kind: 'steal', actor: 'cy', actor_display: ' ', slot: 1, amount: 2 },
    { id: 7, kind: 'steal', actor: 'bo', actor_display: 'Bo', slot: 3, amount: 1 },
    { id: 6, kind: 'harvest', actor: 'me', slot: 2, amount: 4 },
    { id: 5, kind: 'steal', actor: 'bo', actor_display: 'Bo', slot: 0, amount: 1 },
    { id: 10, kind: 'steal', actor: 'me', actor_display: 'Me', slot: 4, amount: 1 },
  ]
  const { maxId, bubbles } = stolenBubbles(events, 5, 'me')
  assert.equal(maxId, 10)
  assert.deepEqual(bubbles, [{ slot: 3, amount: 1, name: 'Bo', count: 1 }, { slot: 1, amount: 3, name: 'Bo', count: 2 }])
  assert.deepEqual(stolenBubbles(events, 10, 'me'), { maxId: 10, bubbles: [] })
  assert.deepEqual(stolenBubbles([], 4, 'me'), { maxId: 4, bubbles: [] })
})
test('a bubble for several thieves counts everyone once in both languages', () => {
  const params = { name: 'Bo', count: 2, n: 3 }
  assert.equal(translate('en', 'farm.stolenBubbleMany', params), '2 people, including Bo, took 3')
  assert.match(translate('zh', 'farm.stolenBubbleMany', params), /Bo.*2.*3/)
  assert.equal(translate('en', 'farm.stolenBubble', { name: 'Bo', n: 1 }), 'Bo took 1')
})
test('every new farm string exists in both languages', () => {
  const keys = 'farm.stage.sprout farm.stage.growing farm.stage.ripe farm.detail.tapEmpty farm.detail.toNext farm.detail.toRipe farm.detail.witherIn farm.detail.wilting farm.menu.checking farm.locked.label farm.stolenBubble farm.stolenBubbleMany farm.sound.on farm.sound.off farm.scene.dusk farm.fx.uproot farm.fx.unlock farm.soil.1 farm.soil.2 farm.soil.3 farm.upgraded farm.menu.upgrade farm.menu.upgradeShort farm.menu.upgradeYes farm.menu.upgradeConfirm farm.menu.upgradeFaster farm.menu.upgradeNext farm.menu.upgradeFinal errors.PLOT_CHANGED'.split(' ')
  for (const lang of ['en', 'zh']) for (const key of keys) assert.notEqual(translate(lang, key), key, lang + ' ' + key)
})
