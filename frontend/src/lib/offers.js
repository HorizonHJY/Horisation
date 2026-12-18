import { parseTs } from '../i18n/fmt.js'

export function offerBounds(price) {
  return { min: 0.01, max: Number(price) * 2, step: 0.01 }
}

/** Returns the server error code, or null. Keep the raw input until validated. */
export function validateOfferAmount(amount, price) {
  if (!['string', 'number'].includes(typeof amount) || String(amount).trim() === '') return 'OFFER_AMOUNT_INVALID'
  const value = Number(amount)
  if (!Number.isFinite(value) || value <= 0) return 'OFFER_AMOUNT_INVALID'
  if (Math.round(value * 100) / 100 !== value) return 'OFFER_AMOUNT_PRECISION'
  if (value === Number(price)) return 'OFFER_EQUALS_PRICE'
  if (value > offerBounds(price).max) return 'OFFER_TOO_HIGH'
  return null
}

/** Signed percentage: negative is below list; null means no usable price. */
export function offerDelta(amount, price) {
  const value = Number(amount)
  const list = Number(price)
  if (!Number.isFinite(value) || !Number.isFinite(list) || list <= 0) return null
  return Math.round((value - list) / list * 100)
}

export function isOfferExpired(offer, now = Date.now()) {
  return offer?.status === 'expired' || (offer?.status === 'pending' && parseTs(offer.expires_at).getTime() < Number(now))
}

export function groupOffers(rows, now = Date.now()) {
  const pending = []
  const history = []
  for (const row of rows || []) {
    if (row.status === 'pending' && !isOfferExpired(row, now)) pending.push(row)
    else history.push(row)
  }
  const newest = (a, b) => parseTs(b.created_at) - parseTs(a.created_at)
  return { pending: pending.sort(newest), history: history.sort(newest) }
}
