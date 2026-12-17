import { parseTs } from '../i18n/fmt.js'

// The two filter schemas the Market page family hands to FilterSheet, plus
// the Browse predicate. Pure (no React), so the tests can prove where each
// option sits: `new` is a condition, never a delivery option.
import {
  CONDITION_CODES, DELIVERY_CODES, WANTED_CONDITION_CODES, enumLabel, categoryName,
} from './marketEnums.js'

// Two independent delivery attributes, not three mutually-exclusive modes.
// `both` is derived from "pickup is true AND delivery is true", not stored
// as its own option. Shared with the listing card glyphs.
export const DELIVERY_ICON = { pickup: 'fa-walking', delivery: 'fa-truck' }

const CONDITION_ICON = {
  new: 'fa-certificate', used_6m: 'fa-clock', used_1y: 'fa-clock', used_1y_plus: 'fa-clock',
}

/** Market → Browse. Every section is a URL param, so a filtered page can
 *  be reloaded or shared. `cond` used to be the lone value `new`; the same
 *  param now takes a comma list, so old links keep working. */
export function marketBrowseSchema({ t, lang, categories }) {
  return [
    {
      key: 'category', param: 'cat', type: 'multi',
      title: t('market.browse.category'),
      options: categories.map(c => ({ value: c.slug, label: categoryName(c, lang, t), icon: c.icon || 'fa-tag' })),
    },
    {
      key: 'condition', param: 'cond', type: 'multi', tone: 'good',
      title: t('market.filters.condition'),
      options: CONDITION_CODES.map(code => ({ value: code, label: enumLabel(t, 'condition', code), icon: CONDITION_ICON[code] })),
    },
    {
      key: 'delivery', param: 'del', type: 'multi', tone: 'info',
      title: t('market.browse.delivery'),
      options: DELIVERY_CODES.map(code => ({ value: code, label: enumLabel(t, 'delivery', code), icon: DELIVERY_ICON[code] })),
    },
    {
      key: 'justListed', param: 'new', type: 'toggle',
      title: t('market.filters.quick'),
      options: [{ value: true, label: t('market.browse.justListed'), icon: 'fa-bolt', hint: t('market.filters.justListedHint') }],
    },
  ]
}

/** Market → Wanted → Browse. The server filters by one category; the
 *  condition is applied on the client, so both stay single-choice and
 *  live in component state (the Wanted panel has no URL of its own). */
export function wantedBrowseSchema({ t, lang, categories }) {
  return [
    {
      key: 'category', type: 'single', defaultValue: '',
      title: t('market.browse.category'),
      options: [
        { value: '', label: t('market.wanted.allCategories') },
        ...categories.map(c => ({ value: c.slug, label: categoryName(c, lang, t), icon: c.icon || 'fa-tag' })),
      ],
    },
    {
      key: 'condition', type: 'single', defaultValue: 'any', tone: 'good',
      title: t('market.wanted.condition'),
      options: WANTED_CONDITION_CODES.map(code => ({ value: code, label: enumLabel(t, 'wantedCondition', code) })),
    },
  ]
}

const WEEK_MS = 7 * 24 * 60 * 60 * 1000

/** "Just listed" cutoff: 7 days back from the single most recent listing in
 *  the set, not a fixed clock, so a quiet month still returns something. */
export function justListedCutoff(listings) {
  let newest = 0
  for (const l of listings) {
    const ts = l.created_at ? parseTs(l.created_at).getTime() : 0
    if (ts > newest) newest = ts
  }
  return newest ? newest - WEEK_MS : 0
}

/** Does one Browse listing pass the applied filters and search text? */
export function listingMatches(l, filters, { query = '', newCutoff = 0 } = {}) {
  const q = query.trim().toLowerCase()
  if (q && !(l.title || '').toLowerCase().includes(q) && !(l.description || '').toLowerCase().includes(q)) return false
  const cats = filters.category || []
  if (cats.length && !cats.includes(l.category)) return false
  const conds = filters.condition || []
  if (conds.length && !conds.includes(l.condition || 'new')) return false
  // Attribute match, not enum match: a pickup+delivery listing passes either
  // chip, and two chips mean "offers either", so OR holds.
  const dels = filters.delivery || []
  if (dels.length) {
    const pickupOn   = l.pickup_available   ?? ['pickup', 'both'].includes(l.delivery_type)
    const deliveryOn = l.delivery_available ?? ['delivery', 'both'].includes(l.delivery_type)
    if (!((dels.includes('pickup') && pickupOn) || (dels.includes('delivery') && deliveryOn))) return false
  }
  if (filters.justListed && !(l.created_at && parseTs(l.created_at).getTime() >= newCutoff)) return false
  return true
}

/** Does one Wanted post pass the Wanted filters? Category is already
 *  applied by the server; `any` means no condition filter. */
export function wantedMatches(w, filters) {
  if (filters.category && w.category !== filters.category) return false
  if (filters.condition && filters.condition !== 'any' && (w.condition || 'any') !== filters.condition) return false
  return true
}
