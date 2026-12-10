import React, { useMemo } from 'react'
import { DEFAULT_CATEGORY, categoryColor, categoryLabelKey, payerColor } from '../lib/expenseCategories'
import { useI18n } from '../i18n'

/* The split of a trip's spending, by category. A donut plus a legend:
   the shape answers "where did the money go" at a glance, the legend gives
   the exact number for anyone who wants it. */
/* A payer with no name recorded; a code, not copy. */
const NO_PAYER = '\u0000no-payer'

export default function ExpensePie({ expenses = [], by = 'category', title }) {
  const { t, fmt } = useI18n()
  const { rows, total } = useMemo(() => {
    const sums = new Map()
    for (const e of expenses) {
      const key = by === 'paidBy'
        ? (e.paidBy || NO_PAYER)
        : (e.category || DEFAULT_CATEGORY)
      sums.set(key, (sums.get(key) || 0) + (parseFloat(e.amount) || 0))
    }
    const rows = [...sums.entries()]
      .map(([key, amount], i) => ({
        key, amount,
        // Categories are codes with a dictionary label; payers are real names.
        label: by === 'paidBy'
          ? (key === NO_PAYER ? t('bill.pie.unassigned') : key)
          : t(categoryLabelKey(key)),
        color: by === 'paidBy' ? payerColor(i) : categoryColor(key),
      }))
      .filter(r => r.amount > 0)
      .sort((a, b) => b.amount - a.amount)
    return { rows, total: rows.reduce((s, r) => s + r.amount, 0) }
  }, [expenses, by, t])

  if (!total) return null

  const R = 52
  const C = 2 * Math.PI * R
  let offset = 0

  return (
    <div className="exp-pie">
      {title && <div className="exp-pie__title">{title}</div>}
      <div className="exp-pie__chart">
      <svg viewBox="0 0 132 132" role="img"
        aria-label={t('bill.pie.alt', {
          title: title || t('bill.pie.fallbackTitle'),
          total: fmt.money(total),
        })}>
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
        <text x="66" y="78" textAnchor="middle" className="exp-pie__label">{t('bill.pie.total')}</text>
      </svg>
      </div>
      <ul className="exp-pie__legend">
        {rows.map(r => (
          <li key={r.key}>
            <span className="exp-pie__dot" style={{ background: r.color }} />
            <span className="exp-pie__key">{r.label}</span>
            <span className="exp-pie__amt">{fmt.money(r.amount)}</span>
            <span className="exp-pie__pct">{Math.round((r.amount / total) * 100)}%</span>
          </li>
        ))}
      </ul>
    </div>
  )
}
