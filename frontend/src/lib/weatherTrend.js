import { temperature } from './weatherUnit.js'
export function trendInsight(points, unit) {
  function mean(days) {
    const values = days.map((p) => temperature(p, 'hi', unit)).filter(Number.isFinite)
    return values.reduce((a, b) => a + b, 0) / values.length
  }
  const diff =
    mean(points.filter((p) => p.is_forecast).slice(0, 7)) -
    mean(points.filter((p) => !p.is_forecast && !p.is_today).slice(-7))
  const delta = Math.round(Math.abs(diff)) || 0
  return { kind: !delta ? 'flat' : diff > 0 ? 'warmer' : 'colder', delta }
}
export function rangeOf(points, unit) {
  const values = points
    .flatMap((p) => ['hi', 'lo'].map((k) => temperature(p, k, unit)))
    .filter(Number.isFinite)
  return values.length
    ? { lo: Math.round(Math.min(...values)), hi: Math.round(Math.max(...values)) }
    : { lo: '—', hi: '—' }
}
