// Market enum codes. Display text lives in i18n/en.js + zh.js under
// `market.enum.<group>.<code>`; this file only knows the codes so the pages,
// the backend contract and the enum-completeness test share one source.
//
// Plain ES module (no React, no JSX) so `node --test` can import it.

export const ENUM_GROUPS = {
  category:        ['clothing', 'furniture', 'kitchen', 'electronics', 'beauty'],
  negotiable:      ['yes', 'no'],
  condition:       ['new', 'used_6m', 'used_1y', 'used_1y_plus'],
  delivery:        ['pickup', 'delivery'],
  status:          ['all', 'active', 'reserved', 'paused', 'sold'],
  meetupStatus:    ['pending', 'accepted', 'declined', 'cancelled', 'superseded'],
  wantedCondition: ['any', 'new', 'used'],
  railSlot:        ['hot', 'fresh', 'rotate'],
  reviewTag:       ['onTime', 'asDescribed', 'friendly', 'wellPacked'],
}

export const CONDITION_CODES        = ENUM_GROUPS.condition
export const DELIVERY_CODES         = ENUM_GROUPS.delivery
export const LISTING_STATUS_CODES   = ENUM_GROUPS.status
export const MEETUP_STATUS_CODES    = ENUM_GROUPS.meetupStatus
export const WANTED_CONDITION_CODES = ENUM_GROUPS.wantedCondition
export const RAIL_SLOT_CODES        = ENUM_GROUPS.railSlot
export const REVIEW_TAG_CODES       = ENUM_GROUPS.reviewTag

/** Offline fallback when /api/market/categories is unreachable. Labels come
 *  from `market.enum.category.<slug>`; see categoryName(). */
export const FALLBACK_CATEGORIES = [
  { slug: 'clothing',    icon: 'fa-tshirt',   fallback: true },
  { slug: 'furniture',   icon: 'fa-couch',    fallback: true },
  { slug: 'kitchen',     icon: 'fa-utensils', fallback: true },
  { slug: 'electronics', icon: 'fa-laptop',   fallback: true },
  { slug: 'beauty',      icon: 'fa-spa',      fallback: true },
]

/** Reviews written before tags were codes stored the Chinese text. The
 *  server maps them on read, but a cached response may still carry them. */
export const LEGACY_REVIEW_TAG_MAP = {
  '准时':     'onTime',
  '描述相符': 'asDescribed',
  '态度好':   'friendly',
  '包装仔细': 'wellPacked',
}

export const enumKey = (group, code) => `market.enum.${group}.${code}`

/** Translate an enum code; unknown codes render as themselves rather than a
 *  missing-key marker (the server may add a value before the client knows it). */
export function enumLabel(t, group, code) {
  const codes = ENUM_GROUPS[group]
  if (!codes || !codes.includes(code)) return code == null ? '' : String(code)
  return t(enumKey(group, code))
}

/** Review tags: code, or legacy Chinese value mapped to its code. */
export function reviewTagLabel(t, tag) {
  const code = LEGACY_REVIEW_TAG_MAP[tag] || tag
  return enumLabel(t, 'reviewTag', code)
}

/**
 * One language only for a category row. Server rows carry `label` (English)
 * and `label_zh`; the offline fallback carries just a slug and resolves via
 * the dictionary. Missing `label_zh` falls back to `label`, never to blank.
 */
export function categoryName(cat, lang, t) {
  if (!cat) return ''
  if (cat.fallback) return enumLabel(t, 'category', cat.slug)
  if (lang === 'zh') return cat.label_zh || cat.label || cat.slug || ''
  return cat.label || cat.slug || ''
}
