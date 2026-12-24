import { plotState } from './farm.js'

/** Plots the server has called ripe. A countdown that ran out locally does not
 *  count: plotState answers `checking` for it. */
export const ripePlots = (plots = [], now = Date.now()) => plots.filter(plot => plotState(plot, now) === 'ripe')

/** One /harvest_all answer, grouped for a sentence: totals per crop in harvest
 *  order, and how many plots were left for each reason. */
export function harvestSummary({ harvested = [], skipped = [] } = {}) {
  const crops = new Map(), reasons = new Map()
  for (const { crop, gained } of harvested) crops.set(crop, (crops.get(crop) || 0) + gained)
  for (const { code } of skipped) reasons.set(code, (reasons.get(code) || 0) + 1)
  return {
    plots: harvested.length,
    crops: [...crops].map(([crop, n]) => ({ crop, n })),
    skipped: [...reasons].map(([code, count]) => ({ code, count })),
  }
}
