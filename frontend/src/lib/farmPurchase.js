// Purchase numbers for the farm shop. Every purchase carries one, and the
// server never charges the same number twice (farm_db._purchase). A number is
// kept until the server says the purchase went through, so pressing Buy again
// after a lost answer repeats the same purchase instead of starting another.
// Kept for the life of the tab, not of the page: leaving the farm and coming
// back while an answer is on its way must not lose it.
const open = new Map()
const keyOf = ({ item_type, crop = '', quantity = 1 }) => `${item_type}:${crop}:${quantity}`

function newToken() {
  // crypto.randomUUID needs Safari 15.4; the site supports 14.
  const bytes = crypto.getRandomValues(new Uint8Array(16))
  return Array.from(bytes, b => b.toString(16).padStart(2, '0')).join('')
}

export function purchaseToken(item) {
  const key = keyOf(item)
  if (!open.has(key)) open.set(key, newToken())
  return open.get(key)
}

export function purchaseDone(item) { open.delete(keyOf(item)) }
