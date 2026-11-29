import React, { useMemo } from 'react'
import { DEFAULT_CATEGORY, categoryColor, payerColor } from '../lib/expenseCategories'

/* The split of a trip's spending, by category. A donut plus a legend:
   the shape answers "where did the money go" at a glance, the legend gives
   the exact number for anyone who wants it. */
export default function ExpensePie({ expenses = [], by = 'category', title }) {
  const { rows, total } = useMemo(() => {
    const sums = new Map()
    for (const e of expenses) {
      const key = by === 'paidBy'
        ? (e.paidBy || '未填')
        : (e.category || DEFAULT_CATEGORY)
      sums.set(key, (sums.get(key) || 0) + (parseFloat(e.amount) || 0))
    }
    const rows = [...sums.entries()]
      .map(([key, amount], i) => ({
        key, amount,
        color: by === 'paidBy' ? payerColor(i) : categoryColor(key),
      }))
      .filter(r => r.amount > 0)
      .sort((a, b) => b.amount - a.amount)
    return { rows, total: rows.reduce((s, r) => s + r.amount, 0) }
  }, [expenses, by])

  if (!total) return null

  const R = 52
  const C = 2 * Math.PI * R
  let offset = 0

  return (
    <div className="exp-pie">
      {title && <div className="exp-pie__title">{title}</div>}
      <div className="exp-pie__chart">
      <svg viewBox="0 0 132 132" role="img" aria-label={`${title || '支出分类'}，共 $${total.toFixed(2)}`}>
        <circle cx="66" cy="66" r={R} fill="none" stroke="#eef2f7" strokeWidth="20" />
        {rows.map(r => {
          const len = (r.amount / total) * C
          const seg = (
            <circle
              key={r.key}
              cx="66" cy="66" r={R} fill="none"
              stroke={r.color} strokeWidth="20"
              strokeDasharray={`${len} ${C - len}`}
              strokeDashoffset={-offset}
              transform="rotate(-90 66 66)"
            />
          )
          offset += len
          return seg
        })}
        <text x="66" y="62" textAnchor="middle" className="exp-pie__total">${total.toFixed(0)}</text>
        <text x="66" y="78" textAnchor="middle" className="exp-pie__label">总计</text>
      </svg>
      </div>
      <ul className="exp-pie__legend">
        {rows.map(r => (
          <li key={r.key}>
            <span className="exp-pie__dot" style={{ background: r.color }} />
            <span className="exp-pie__key">{r.key}</span>
            <span className="exp-pie__amt">${r.amount.toFixed(2)}</span>
            <span className="exp-pie__pct">{Math.round((r.amount / total) * 100)}%</span>
          </li>
        ))}
      </ul>
    </div>
  )
}
