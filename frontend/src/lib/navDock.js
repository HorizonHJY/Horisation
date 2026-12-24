/**
 * Who may see a nav item, and what the phone's bottom switcher shows.
 *
 * Pure: no React, no DOM. The sidebar and the dock both ask `navAllowed`, so
 * the two can never disagree about a role, a feature flag or a guest.
 */
import { NAV_SECTIONS } from '../nav.js'
import { canAccess } from '../features.js'

export const DOCK_MAX = 3   // the bar never carries more than three pages
export const DOCK_MIN = 2   // one page is nothing to switch between

/** The sidebar's gate. A guest (no user) only sees items marked `guest`. */
export function navAllowed(item, user) {
  if (!user && !item.guest) return false
  if (item.feature && !canAccess(user?.role, item.feature)) return false
  // roleOnly pins an item to one role: closed betas the backend gates the
  // same way (Pet while PET_CLOSED_BETA, Farm while FARM_CLOSED_BETA).
  if (item.roleOnly && user?.role !== item.roleOnly) return false
  return true
}

/** Is `pathname` this item's page or a page under it (/places/42)? */
export function isUnder(pathname, to) {
  return pathname === to || pathname.startsWith(to + '/')
}

/** The section whose page `pathname` is, or null (Home, Profile, Admin…). */
export function sectionFor(pathname, sections = NAV_SECTIONS) {
  return sections.find(s => s.items.some(i => isUnder(pathname, i.to))) || null
}

/**
 * What the dock shows on `pathname` for `user`.
 *
 * null when the page belongs to no group, when the viewer may not open the
 * page itself, or when fewer than two of the group's dock pages are left
 * after the permission gate. `activeIndex` is -1 on a group page that is
 * not on the bar (FX, Places, Pet, Farm): the bar still shows, nothing is
 * highlighted.
 */
export function dockFor(pathname, user, sections = NAV_SECTIONS) {
  const section = sectionFor(pathname, sections)
  if (!section) return null
  const here = section.items.find(i => isUnder(pathname, i.to))
  if (!navAllowed(here, user)) return null
  const items = section.items
    .filter(i => i.dock && navAllowed(i, user))
    .slice(0, DOCK_MAX)
  if (items.length < DOCK_MIN) return null
  return {
    key: section.key,
    title: section.title,
    items,
    activeIndex: items.findIndex(i => isUnder(pathname, i.to)),
  }
}
