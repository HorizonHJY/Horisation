/* One list of spending categories, shared by the expense form and the pie.
   The server keeps the same keys in bill_db.EXPENSE_CATEGORIES and falls back
   to 其他, so an old client can never invent a category. */

export const EXPENSE_CATEGORIES = [
  { key: '住宿', color: '#6366f1' },
  { key: '餐饮', color: '#f59e0b' },
  { key: '食材', color: '#10b981' },
  { key: '交通', color: '#3b82f6' },
  { key: '门票', color: '#8b5cf6' },
  { key: '娱乐', color: '#ec4899' },
  { key: '购物', color: '#14b8a6' },
  { key: '其他', color: '#94a3b8' },
]

export const DEFAULT_CATEGORY = '其他'

const BY_KEY = new Map(EXPENSE_CATEGORIES.map(c => [c.key, c]))

export function categoryColor(key) {
  return (BY_KEY.get(key) || BY_KEY.get(DEFAULT_CATEGORY)).color
}

/* Payer slices use their own palette: names are not categories, and a payer
   list is short, so a fixed order of distinct hues reads better than mixing
   the category colours into a second meaning. */
export const PAYER_COLORS = [
  '#6366f1', '#f59e0b', '#10b981', '#3b82f6', '#8b5cf6',
  '#ec4899', '#14b8a6', '#94a3b8',
]

export function payerColor(i) {
  return PAYER_COLORS[i % PAYER_COLORS.length]
}
