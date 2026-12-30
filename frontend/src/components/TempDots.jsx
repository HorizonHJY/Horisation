import React from 'react'

const ROWS = 7

/** The 30-day chart in miniature: one column a day, dots from its high to its
 *  low, today in red, the forecast paler. */
export default function TempDots({ points = [] }) {
  const days = points.filter((p) => p.hi_c != null && p.lo_c != null)
  if (!days.length) return null
  const max = Math.max(...days.map((p) => p.hi_c))
  const span = max - Math.min(...days.map((p) => p.lo_c)) || 1
  const row = (v) => Math.round(((max - v) / span) * (ROWS - 1))
  return (
    <span className="temp-dots" aria-hidden="true">
      {days.map((p) => (
        <span key={p.date} className={p.is_today ? 'is-today' : p.is_forecast ? 'is-forecast' : undefined}>
          {Array.from({ length: ROWS }, (_, r) => <i key={r} data-on={r >= row(p.hi_c) && r <= row(p.lo_c) ? r : undefined} />)}
        </span>
      ))}
    </span>
  )
}
