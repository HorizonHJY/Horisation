// Purchase numbers for the farm shop. Every purchase carries one, and the
// server never charges the same number twice (farm_db._purchase). A number is
// kept until the server says the purchase went through, so pressing Buy again
// after a lost answer repeats the same purchase instead of starting another.
// Kept in sessionStorage: it survives leaving the farm and reloading the page.
const KEY = 'farm.purchases.v1'
let memory = {}   // when storage is blocked
const keyOf = ({ item_type, crop = '', quantity = 1 }) => `${item_type}:${crop}:${quantity}`

function load() {
  try { return JSON.parse(sessionStorage.getItem(KEY)) || {} } catch { return memory }
}
function save(open) {
  memory = open
  try { sessionStorage.setItem(KEY, JSON.stringify(open)) } catch { /* memory only */ }
}

function newToken() {
  // crypto.randomUUID needs Safari 15.4; the site supports 14.
  const bytes = crypto.getRandomValues(new Uint8Array(16))
  return Array.from(bytes, b => b.toString(16).padStart(2, '0')).join('')
}

export function purchaseToken(item) {
  const open = load(), key = keyOf(item)
  if (!open[key]) save({ ...open, [key]: newToken() })
  return open[key] || memory[key]
}

// Only the number that was answered: a late answer must not drop a newer one.
export function purchaseDone(item, token) {
  const { [keyOf(item)]: current, ...rest } = load()
  if (current === token) save(rest)
}
