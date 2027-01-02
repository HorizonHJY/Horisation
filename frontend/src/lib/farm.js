import { parseTs } from '../i18n/fmt.js'
import { fmtCountdown } from './countdown.js'

export function secondsLeft(timestamp, now = Date.now()) {
  const time = parseTs(timestamp)?.getTime()
  return Number.isFinite(time) ? Math.max(0, Math.ceil((time - Number(now)) / 1000)) : 0
}

// A local clock can ask for a refresh, but can never authorize a harvest.
export function plotState(plot, now = Date.now()) {
  if (!plot.crop) return plot.state === 'withered_cleared' ? 'withered_cleared' : 'empty'
  if (plot.state === 'growing' && secondsLeft(plot.durian?.next_fruit_at || plot.ready_at, now) === 0) return 'checking'
  return plot.state
}

export const fmtDuration = fmtCountdown
export const groupShop = shop => shop?.categories || []
export const sellTotal = (items, prices) => items.reduce((sum, item) => sum + item.quantity * (prices[item.crop] ?? 0), 0)

export function canSteal(plot, me) {
  return plot.state === 'ripe' && plot.stealable === true && !plot.stolen_by_me &&
    me.steals_today < me.steal_cap && me.warehouse_count < me.warehouse_cap
}

const chicagoClock = new Intl.DateTimeFormat('en-US', { timeZone: 'America/Chicago', hour: 'numeric', hourCycle: 'h23' })

// Only persisted server state advances the guide; a local zero is not ripe.
export function tutorialStep({ plots = [], warehouse }) {
  if (!plots.length) return null
  const carrot = plots.find(plot => plot.crop === 'carrot')
  if (carrot) return carrot.state === 'ripe' ? 'harvest' : 'grow'
  if (plots.every(plot => plot.crop_seq === 0)) return 'plant'
  if (!warehouse) return null
  return warehouse.items.some(item => item.crop === 'carrot' && item.quantity > 0) ? 'sell' : 'complete'
}

// Chicago hour → sky. Dusk is a presentation phase only; no rule depends on it.
export const skyPhase = chicagoHour => chicagoHour >= 6 && chicagoHour < 17 ? 'day' : chicagoHour >= 17 && chicagoHour < 19 ? 'dusk' : 'night'
export const chicagoSkyPhase = now => skyPhase(Number(chicagoClock.format(new Date(now))))

// Mirrors farm_config.MAX_PLOTS: every plot not bought yet is drawn as locked ground.
export const MAX_PLOTS = 12
export const WILT_SECONDS = 12 * 3600

// Growth stages as configuration: `at` is the share of the growth time at which
// the stage begins. A crop with four or five stages only needs another entry
// here (and its art); the last entry is always the server-confirmed ripe stage.
const THREE_STAGES = [{ key: 'sprout', at: 0 }, { key: 'growing', at: 0.3 }, { key: 'ripe', at: 1 }]
export const GROWTH_STAGES = { default: THREE_STAGES }
export const stagesFor = crop => GROWTH_STAGES[crop] || GROWTH_STAGES.default

const ms = timestamp => parseTs(timestamp)?.getTime()

/** Where a planted crop is in its growth. Ripe is only ever the server's word:
 *  a local clock that has run out stays on the last growing stage (`checking`). */
export function growthInfo(plot, now = Date.now()) {
  if (!plot?.crop) return null
  const stages = stagesFor(plot.crop)
  const last = stages.length - 1
  if (plot.state === 'ripe') return { stage: 'ripe', index: last, next: null, secondsToNext: 0, secondsToRipe: 0, progress: 1, checking: false, mature: false }
  const readyAt = plot.durian?.next_fruit_at || plot.ready_at
  const secondsToRipe = secondsLeft(readyAt, now)
  // A durian that has fruited before stays a grown tree between harvests.
  const mature = (plot.durian?.fruits_taken || 0) > 0
  const planted = ms(plot.planted_at), ready = ms(readyAt)
  const total = Number.isFinite(planted) && Number.isFinite(ready) ? ready - planted : 0
  const progress = mature ? 1 : total > 0 ? Math.min(1, Math.max(0, (Number(now) - planted) / total)) : secondsToRipe === 0 ? 1 : 0
  let index = 0
  for (let i = 1; i < last; i++) if (mature || progress >= stages[i].at) index = i
  const next = stages[index + 1]
  const secondsToNext = index + 1 === last || !(total > 0) ? secondsToRipe
    : Math.max(0, Math.ceil((planted + next.at * total - Number(now)) / 1000))
  return { stage: stages[index].key, index, next: next.key, secondsToNext, secondsToRipe, progress, checking: secondsToRipe === 0, mature }
}

/** The art stage CropArt should draw for a plot. */
export function artStage(plot, now = Date.now()) {
  if (!plot?.crop) return plot?.state === 'withered_cleared' ? 'withered' : 'seed'
  return growthInfo(plot, now).stage
}

// The first share of the growth time shows seeds in the soil, the same for every crop.
export const SOWN_SHARE = 0.1
/** The stage a plot of land draws: `artStage`, with the start of the sprout stage shown as `sown`. */
export function fieldStage(plot, now = Date.now()) {
  const stage = artStage(plot, now)
  return stage === 'sprout' && growthInfo(plot, now).progress < SOWN_SHARE ? 'sown' : stage
}

export const isWilting = (plot, now = Date.now()) => {
  const left = plot?.state === 'ripe' && plot.wither_at ? secondsLeft(plot.wither_at, now) : 0
  return left > 0 && left <= WILT_SECONDS
}

/** Detail lines for the hover bubble and the menu, as i18n keys + params so the
 *  two surfaces cannot drift apart. Times are seconds; the caller formats them.
 *  A visitor is told when protection ends or that they took their one, and never
 *  the yield, even if a payload carried it. */
export function plotDetails(plot, now = Date.now(), visitor = false) {
  const state = plotState(plot, now)
  if (!plot.crop) return [{ key: state === 'withered_cleared' ? 'farm.state.withered_cleared' : 'farm.detail.tapEmpty' }]
  if (state === 'checking') return [{ key: 'farm.menu.checking' }]
  if (state === 'ripe') {
    const guarded = visitor ? secondsLeft(plot.protected_until, now) : 0
    const lines = !visitor ? [{ key: 'farm.yield', params: { n: plot.yield_left } }]
      : plot.stolen_by_me ? [{ key: 'farm.taken' }] : guarded > 0 ? [{ key: 'farm.detail.protected', seconds: guarded }] : []
    const left = plot.wither_at ? secondsLeft(plot.wither_at, now) : 0
    if (left > 0) lines.push({ key: isWilting(plot, now) ? 'farm.detail.wilting' : 'farm.detail.witherIn', seconds: left })
    return lines
  }
  const info = growthInfo(plot, now)
  const lines = []
  if (info.next !== 'ripe') lines.push({ key: 'farm.detail.toNext', seconds: info.secondsToNext, stage: info.next })
  lines.push({ key: 'farm.detail.toRipe', seconds: info.secondsToRipe })
  return lines
}

/** What the plot menu offers, per plot state. Nothing here authorizes a write:
 *  the server checks every one of these again. */
export function menuModel({ plot, me, crops = [], now = Date.now(), busy = false }) {
  const state = plotState(plot, now)
  const empty = !plot.crop
  const off = reason => ({ disabled: true, reason })
  // Trees stand in their own pits beside the field: a pit offers only its trees, a field plot everything else.
  const pit = pitOf(plot, me)
  const trees = new Set((me.tree_pits || []).flatMap(p => p.crops))
  const fits = c => pit ? pit.crops.includes(c.slug) : !(c.tree || trees.has(c.slug))
  const soilPct = me.soils?.[plot.soil || 0]?.hours_pct ?? 100
  const seeds = empty ? crops.filter(c => c.seed != null && me.unlocked.includes(c.slug) && fits(c)).map(c => {
    const free = (me.free_seeds?.[c.slug] || 0) > 0 || c.seed === 0
    const price = free ? 0 : c.seed
    const seed = { slug: c.slug, price, free, hours: c.hours * soilPct / 100, disabled: false, reason: null }
    if (c.limit != null && c.planted_now >= c.limit) Object.assign(seed, off('limit'), { limit: c.limit })
    else if (me.coins < price) Object.assign(seed, off('coins'), { short: price - me.coins })
    if (busy) seed.disabled = true
    return seed
  }) : []
  // One soil level at a time, for the field only and once all of it is owned. The next crop gains, not this one.
  const next = !pit && me.soils?.[(plot.soil || 0) + 1]
  const missing = MAX_PLOTS - fieldPlots(me.plots).length
  const upgrade = next ? { level: (plot.soil || 0) + 1, price: next.price, bonus: next.bonus, faster: 100 - next.hours_pct,
    ...(missing > 0 ? { ...off('plots'), missing } : me.coins < next.price ? { ...off('coins'), short: next.price - me.coins } : { disabled: busy, reason: null }) } : null
  const growing = state === 'growing'
  const count = me.items?.fertilizer || 0
  const fertilizer = growing ? { count, ...(plot.fertilizer_used ? off('used') : count < 1 ? off('none') : { disabled: busy, reason: null }) } : null
  return {
    state, seeds, fertilizer, upgrade,
    shovel: growing ? { disabled: busy, reason: null } : off(state === 'ripe' ? 'ripe' : state === 'checking' ? 'checking' : 'empty'),
    hand: state === 'ripe' ? { disabled: busy, reason: null } : off(state === 'checking' ? 'checking' : empty ? 'empty' : 'growing'),
    close: { disabled: false },
  }
}

/** The crops of one or more log events, summed: [{ crop, n }]. */
const sumCrops = events => [...events.flatMap(e => e.crops || []).reduce((map, { crop, n }) => map.set(crop, (map.get(crop) || 0) + n), new Map())].map(([crop, n]) => ({ crop, n }))

/** What friends did while I was away, one sentence per kind; the log itself has a line per person and day.
 *  `listCrops` turns [{ crop, n }] into text. */
export function newsLines(events = [], t, listCrops) {
  return ['steal', 'help'].flatMap(kind => {
    const mine = events.filter(e => e.kind === kind)
    if (!mine.length) return []
    const people = new Set(mine.map(e => e.actor)).size
    const name = mine[0].actor_display?.trim() || t('common.member')
    const count = mine.reduce((sum, e) => sum + e.amount, 0)
    return [t(`farm.news.${kind}`, { who: people > 1 ? t('farm.news.many', { name, n: people }) : name, count, crops: listCrops(sumCrops(mine)) })]
  })
}

/** One plotDetails line as text; `t` is the i18n function. */
export const detailText = (line, t) => t(line.key, {
  ...line.params,
  ...(line.seconds != null ? { time: fmtCountdown(line.seconds) } : {}),
  ...(line.stage ? { stage: t(`farm.stage.${line.stage}`) } : {}),
})

/** "Plot 3 · Carrot · Growing" — the whole plot in one accessible name. */
/** A tree pit is a plot beside the field (`kind: 'tree'`); the rest is the field. */
export const isPit = plot => plot?.kind === 'tree'
export const fieldPlots = plots => (plots || []).filter(plot => !isPit(plot))
export const pitOf = (plot, me) => (isPit(plot) && (me?.tree_pits || []).find(p => p.slot === plot.slot)) || null
export const plotName = (plot, t) => isPit(plot) ? t('farm.pit.name') : t('farm.plot', { n: plot.slot + 1 })

export function plotLabel(plot, now, t) {
  const state = plotState(plot, now)
  const status = plot.crop && state === 'growing' ? t(`farm.stage.${growthInfo(plot, now).stage}`) : t(`farm.state.${state}`)
  return [plotName(plot, t), plot.soil > 0 && t(`farm.soil.${plot.soil}`), plot.crop && t(`farm.crop.${plot.crop}`), status].filter(Boolean).join(' · ')
}
