/* One list of spending categories, shared by the expense form and the pie.

   `key` is the wire value: the server keeps the same list in
   bill_db.EXPENSE_CATEGORIES and coerces anything unknown back to the default,
   so an old client can never invent a category. Those codes happen to be
   Chinese words, so they are written as \u escapes — they are protocol, not
   copy, and the escape keeps them out of the translation sweep. `labelKey` is
   the copy: resolve it with t() at render time, never show `key`. */

export const EXPENSE_CATEGORIES = [
  { key: '\u4f4f\u5bbf', labelKey: 'bill.category.lodging',   color: '#6366f1' },
  { key: '\u9910\u996e', labelKey: 'bill.category.dining',    color: '#f59e0b' },
  { key: '\u98df\u6750', labelKey: 'bill.category.groceries', color: '#10b981' },
  { key: '\u4ea4\u901a', labelKey: 'bill.category.transport', color: '#3b82f6' },
  { key: '\u95e8\u7968', labelKey: 'bill.category.tickets',   color: '#8b5cf6' },
  { key: '\u5a31\u4e50', labelKey: 'bill.category.fun',       color: '#ec4899' },
  { key: '\u8d2d\u7269', labelKey: 'bill.category.shopping',  color: '#14b8a6' },
  { key: '\u5176\u4ed6', labelKey: 'bill.category.other',     color: '#94a3b8' },
]

export const DEFAULT_CATEGORY = '\u5176\u4ed6'

const BY_KEY = new Map(EXPENSE_CATEGORIES.map(c => [c.key, c]))

const byKeyOrDefault = (key) => BY_KEY.get(key) || BY_KEY.get(DEFAULT_CATEGORY)

export function categoryColor(key) {
  return byKeyOrDefault(key).color
}

/** Dictionary key for a category's label; pass the result to t(). */
export function categoryLabelKey(key) {
  return byKeyOrDefault(key).labelKey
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
