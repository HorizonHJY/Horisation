/**
 * Which of the two dock layouts to draw. Horizon is choosing between them;
 * once he has, delete the other one together with this file and
 * pages/dev/DockPreview.jsx.
 *
 *   ring  (A)  the current page is always in the middle, the rest loop round it
 *   row   (B)  fixed places; up to five fit, more than five scroll
 *
 * The switch works on the dev server only: `?dock=ring` / `?dock=row` on any
 * page, or the buttons on /dev/dock-preview. It is remembered in this browser.
 * A production build ignores it and always draws DOCK_DEFAULT, which is a
 * placeholder and not a decision.
 */
export const DOCK_LAYOUTS = ['ring', 'row']
export const DOCK_DEFAULT = 'row'
const KEY = 'archbay.dev.dock'

export function saveDockLayout(layout) {
  if (!import.meta.env?.DEV || !DOCK_LAYOUTS.includes(layout)) return
  try { localStorage.setItem(KEY, layout) } catch { /* private mode */ }
}

export function dockLayout() {
  if (!import.meta.env?.DEV || typeof window === 'undefined') return DOCK_DEFAULT
  const asked = new URLSearchParams(window.location.search).get('dock')
  if (DOCK_LAYOUTS.includes(asked)) { saveDockLayout(asked); return asked }
  try {
    const kept = localStorage.getItem(KEY)
    if (DOCK_LAYOUTS.includes(kept)) return kept
  } catch { /* private mode */ }
  return DOCK_DEFAULT
}
