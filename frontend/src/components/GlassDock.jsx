import React, { useEffect, useState } from 'react'
import { useLocation } from 'react-router-dom'
import DockRing from './DockRing'
import DockRow from './DockRow'
import { dockFor } from '../lib/navDock'
import { dockLayout } from '../lib/dockLayout'
import { ringSlots } from '../lib/dockRing'
import { useI18n } from '../i18n'
import './GlassDock.css'

/**
 * The phone's bottom switcher: a floating glass bar with every page of the
 * group you are in that you may open. Which pages, and whether there is a
 * bar at all, is decided by lib/navDock.js from the same map and the same
 * permission gate as the sidebar. Never rendered on a desktop width.
 *
 * Two layouts exist while Horizon chooses: DockRing (A) and DockRow (B), see
 * lib/dockLayout.js for the dev-only switch.
 *
 * It steps aside (slides away, leaves the tab order) while something else
 * owns the bottom of the screen: an open chat, a chat input on the page, the
 * Market batch bar, an on-screen keyboard.
 */

/* Things that own the bottom edge. The pages that render them are not
   touched: the dock looks for them instead. */
export const DOCK_OBSTACLES = [
  '.fr-page.is-chat',     // Friends: an open conversation is fixed to the screen
  '.gr-chat__input',      // Groups: the room's message input
  '.market-bulk-bar',     // Market > My Listings: batch actions, fixed bottom on a phone
  '.gk-room',             // Gomoku: the Confirm button is at the bottom of the board
  '.ct-stage.is-round',   // Cheese Thief: a timed round; a stray tap must not leave the table
].join(', ')

/* Fields that bring up a keyboard. Not <select> or the date / time inputs:
   they open a picker, and focus can stay on them after it closes. */
const NO_KEYBOARD = ['checkbox', 'radio', 'button', 'submit', 'reset', 'image', 'file', 'range', 'color', 'date', 'time', 'datetime-local', 'month', 'week']
const TYPING = `textarea, [contenteditable="true"], input${NO_KEYBOARD.map(t => `:not([type="${t}"])`).join('')}`
const KEYBOARD_MIN = 140   // px the visual viewport must lose before it counts as a keyboard

/** True while an obstacle is on the page, a text field has focus or the keyboard is up. */
function useDockObstructed(enabled, forced) {
  const [obstructed, setObstructed] = useState(false)
  useEffect(() => {
    if (!enabled) { setObstructed(false); return }
    let frame = 0
    const check = () => {
      frame = 0
      const vv = window.visualViewport
      // scale > 1 is a pinch zoom, which also shrinks the visual viewport
      const keyboard = !!vv && vv.scale <= 1.01 && window.innerHeight - vv.height > KEYBOARD_MIN
      const typing = !!document.activeElement?.matches?.(TYPING)
      setObstructed(keyboard || typing || !!document.querySelector(DOCK_OBSTACLES))
    }
    // Coalesced to one check per frame: a busy chat mutates the DOM a lot.
    const schedule = () => { if (!frame) frame = requestAnimationFrame(check) }
    const observer = new MutationObserver(schedule)
    observer.observe(document.body, { childList: true, subtree: true, attributes: true, attributeFilter: ['class'] })
    document.addEventListener('focusin', schedule)
    document.addEventListener('focusout', schedule)
    window.visualViewport?.addEventListener('resize', schedule)
    check()
    return () => {
      if (frame) cancelAnimationFrame(frame)
      observer.disconnect()
      document.removeEventListener('focusin', schedule)
      document.removeEventListener('focusout', schedule)
      window.visualViewport?.removeEventListener('resize', schedule)
    }
  }, [enabled])
  return obstructed || forced
}

/**
 * The bar itself, given its pages. Also used by the dev preview with made-up
 * pages. `onPick(index, event)` is told about a tap before the link opens.
 */
export function DockBar({ dock, layout, counts = {}, away = false, onPick }) {
  const { t } = useI18n()
  const { items, activeIndex } = dock
  const Layout = layout === 'ring' ? DockRing : DockRow
  const slots = layout === 'ring' ? ringSlots(items.length) : Math.min(items.length, 5)
  return (
    <nav
      className={`glass-dock${away ? ' is-away' : ''}`}
      aria-label={t('shell.dock', { group: t(dock.title) })}
      data-group={dock.key}
      data-layout={layout}
      style={{ '--dock-slots': slots }}
      {...(away ? { inert: '' } : {})}
    >
      <Layout key={dock.key} items={items} activeIndex={activeIndex} counts={counts} away={away} onPick={onPick} />
    </nav>
  )
}

/**
 * @param user        the signed-in user, or null for a guest
 * @param counts      { [path]: number } — red counts, same numbers as the sidebar
 * @param suppressed  no bar at all (desktop width): nothing is rendered
 * @param away        step aside for now (the phone drawer is open): the bar
 *                    stays mounted, so closing the drawer does not replay its
 *                    entrance or change the page's height
 * @param layout      'ring' or 'row'; tests pass it, the app asks dockLayout()
 */
export default function GlassDock({ user, counts = {}, suppressed = false, away = false, layout = dockLayout() }) {
  const { pathname } = useLocation()
  const dock = suppressed ? null : dockFor(pathname, user)
  const obstructed = useDockObstructed(!!dock, away)
  const shown = !!dock && !obstructed

  // Pages and toasts make room through two body classes (see GlassDock.css):
  // has-dock = this page has a bar, dock-up = the bar is on screen right now.
  const exists = !!dock
  useEffect(() => {
    document.body.classList.toggle('has-dock', exists)
    document.body.classList.toggle('dock-up', shown)
    return () => document.body.classList.remove('has-dock', 'dock-up')
  }, [exists, shown])

  if (!dock) return null
  return <DockBar dock={dock} layout={layout} counts={counts} away={obstructed} />
}
