/**
 * Who may see a nav item, and what the phone's bottom bar shows.
 *
 * Pure: no React, no DOM. The sidebar and the bar both ask `navAllowed`, so
 * the two can never disagree about a role, a feature flag or a guest.
 */
import { NAV_SECTIONS, SETTINGS_ITEM } from '../nav.js'
import { canAccess } from '../features.js'

/** The sidebar's gate. A guest (no user) only sees items marked `guest`; a
 *  group shows while one of its pages does. */
export function navAllowed(item, user) {
  if (item.items) return item.items.some(i => navAllowed(i, user))
  if (!user && !item.guest) return false
  if (item.feature && !canAccess(user?.role, item.feature)) return false
  // roleOnly pins an item to one role: closed betas the backend gates the
  // same way (Pet while PET_CLOSED_BETA).
  if (item.roleOnly && user?.role !== item.roleOnly) return false
  return true
}

/** Is `pathname` this item's page or a page under it (/places/42)? */
export function isUnder(pathname, to) {
  return pathname === to || pathname.startsWith(to + '/')
}

/** Is `pathname` this entry's page, or a page of its group? */
export function holds(item, pathname) {
  return isUnder(pathname, item.to) || !!item.items?.some(i => isUnder(pathname, i.to))
}

/** The sections as tap targets: each with the entries the viewer may open,
 *  and the address of the first one. Empty sections are dropped. */
export function sectionsFor(user, sections = NAV_SECTIONS) {
  return sections.flatMap(s => {
    const items = s.items.filter(i => navAllowed(i, user))
    return items.length ? [{ ...s, items, to: items[0].to, label: s.title }] : []
  })
}

/** Is `pathname` one of the settings pages? The admin pages open from Settings. */
export const inSettings = (pathname) => isUnder(pathname, SETTINGS_ITEM.to) || isUnder(pathname, '/admin')

/**
 * The phone's bottom bar on `pathname` for `user`.
 *
 * `label`  the name under the logo: the section you are in; outside every
 *          section Settings or Home.
 * `items`  inside a section its entries (a Fun game lights its group);
 *          elsewhere the sections themselves, with `activeIndex` -1.
 * `menu`   what the logo raises: Home, the sections, and Settings for a
 *          member. `key` is the row you are in; null on a page that is
 *          none of them (someone's public profile).
 */
export function dockFor(pathname, user, sections = NAV_SECTIONS) {
  const menu = sectionsFor(user, sections)
  if (user) menu.push({ ...SETTINGS_ITEM, key: 'settings' })
  const [home, ...rest] = menu
  const here = rest.find(s => s.items?.some(i => holds(i, pathname)))
  if (here) {
    return { key: here.key, label: here.label, items: here.items, activeIndex: here.items.findIndex(i => holds(i, pathname)), menu }
  }
  const at = inSettings(pathname) && user ? menu.at(-1) : home
  const key = at !== home || isUnder(pathname, home.to) ? at.key : null
  return { key, label: at.label, items: rest.filter(s => s.items), activeIndex: -1, menu }
}

/** What waits on an entry or anywhere in it, from the red counts by path. */
export const countIn = (entry, counts) =>
  entry.items ? entry.items.reduce((n, i) => n + countIn(i, counts), 0) : counts[entry.to] || 0
