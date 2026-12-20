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
