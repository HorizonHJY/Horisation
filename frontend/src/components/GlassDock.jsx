import React, { useEffect, useState } from 'react'
import { NavLink, useLocation } from 'react-router-dom'
import { dockFor } from '../lib/navDock'
import { useI18n } from '../i18n'
import './GlassDock.css'

/**
 * The phone's bottom switcher: a floating glass bar with the (at most three)
 * main pages of the group you are in. Which pages, and whether there is a
 * bar at all, is decided by lib/navDock.js from the same map and the same
 * permission gate as the sidebar. Never rendered on a desktop width.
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

const fmtCount = (n) => (n > 99 ? '99+' : String(n))

/**
 * @param user        the signed-in user, or null for a guest
 * @param counts      { [path]: number } — red counts, same numbers as the sidebar
 * @param suppressed  no bar at all (desktop width): nothing is rendered
 * @param away        step aside for now (the phone drawer is open): the bar
 *                    stays mounted, so closing the drawer does not replay its
 *                    entrance or change the page's height
 */
export default function GlassDock({ user, counts = {}, suppressed = false, away = false }) {
  const { t } = useI18n()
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
  const { items, activeIndex } = dock

  return (
    <nav
      className={`glass-dock${obstructed ? ' is-away' : ''}`}
      aria-label={t('shell.dock', { group: t(dock.title) })}
      data-group={dock.key}
      style={{ '--dock-n': items.length, '--dock-i': Math.max(activeIndex, 0) }}
      {...(obstructed ? { inert: '' } : {})}
    >
      <span className={`glass-dock__thumb${activeIndex < 0 ? ' is-idle' : ''}`} aria-hidden="true" />
      {items.map(({ to, icon: Icon, label, dockLabel }, i) => {
        const count = counts[to] || 0
        return (
          <NavLink
            key={to}
            to={to}
            className={`glass-dock__item${i === activeIndex ? ' is-active' : ''}`}
            aria-current={i === activeIndex ? 'page' : undefined}
          >
            <span className="glass-dock__icon">
              <Icon size={20} strokeWidth={1.75} aria-hidden="true" />
              {count > 0 && <span className="glass-dock__count" aria-hidden="true">{fmtCount(count)}</span>}
            </span>
            <span className="glass-dock__label">{t(dockLabel || label)}</span>
            {count > 0 && <span className="visually-hidden">{t('shell.waiting', { count })}</span>}
          </NavLink>
        )
      })}
    </nav>
  )
}
