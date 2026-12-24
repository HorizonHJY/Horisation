// Message Board layout, numbers only. The page measures its list and asks
// here how many columns fit and which card goes in which column.
//
// Two columns need room for two readable cards: below TWO_COLUMN_MIN the
// list stays one column (a narrow desktop window with the sidebar open). A
// phone is one column whichever way it is held: turned sideways it is wide
// enough for two, so it is recognised by its short side (PHONE_SHORT_SIDE). Cards are dealt left, right, left, right, so the newest
// two sit in the first row and a long thread never leaves a hole beside it:
// each column is its own stack.

export const TWO_COLUMN_MIN = 720
export const PHONE_SHORT_SIDE = 600
export const BOARD_PAGE_SIZE = 6

/** How many columns a list this wide gets. `shortSide` is the shorter edge
 *  of the window; leave it out and only the width decides. */
export function columnCount(width, shortSide) {
  if (Number(shortSide) > 0 && Number(shortSide) < PHONE_SHORT_SIDE) return 1
  return Number(width) >= TWO_COLUMN_MIN ? 2 : 1
}

/** Deal `items` into `count` columns in reading order. Always returns
 *  `count` arrays; with one column the list comes back whole. */
export function dealColumns(items, count) {
  const n = Math.max(1, Math.floor(count) || 1)
  const cols = Array.from({ length: n }, () => [])
  ;(items || []).forEach((item, i) => cols[i % n].push(item))
  return cols
}

/** Pages for `total` messages at the size the server reports; the built-in
 *  size covers a response that does not carry one. */
export function pageCount(total, perPage) {
  const size = Number(perPage) > 0 ? Number(perPage) : BOARD_PAGE_SIZE
  return Math.ceil((Number(total) || 0) / size)
}
