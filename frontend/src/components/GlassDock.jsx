import React, { useEffect, useRef, useState } from 'react'
import { useLocation } from 'react-router-dom'
import ArchMark from './ArchMark'
import DockItem from './DockItem'
import DockMenu from './DockMenu'
import HolidayDecor from '../holiday/HolidayDecor'
import PetCompanion from './PetCompanion'
import { countIn, dockFor } from '../lib/navDock'
import { useI18n } from '../i18n'
import './GlassDock.css'

/**
 * The phone's navigation: one floating glass bar on every page.
 *
 * Left, always: the logo, with the name of the section you are in under it.
 * A tap raises the menu (DockMenu): Home, the sections, Settings.
 * Right: inside a section its pages, the current one raised with its name;
 * elsewhere the sections, all named. What shows for whom is lib/navDock.js,
 * the same map and the same gate as the sidebar. Never on a desktop width.
 *
 * It steps aside (slides away, leaves the tab order) while something else
 * owns the bottom of the screen: an open chat, a chat input on the page, the
 * Market batch bar, an on-screen keyboard.
 */

/* Things that own the bottom edge. The pages that render them are not
   touched: the dock looks for them instead. */
export const DOCK_OBSTACLES = [
  '.fr-page.is-chat',     // Chats: an open conversation is fixed to the screen
  '.market-bulk-bar',     // Market > My Listings: batch actions, fixed bottom on a phone
  '.gk-room',             // Gomoku: the Confirm button is at the bottom of the board
  '.cp-play',             // Cats in Place: the board reaches the bottom of a phone
  '.ct-stage.is-round',   // Cheese Thief: a timed round; a stray tap must not leave the table
].join(', ')

/* Fields that bring up a keyboard. Not <select> or the date / time inputs:
   they open a picker, and focus can stay on them after it closes. */
const NO_KEYBOARD = ['checkbox', 'radio', 'button', 'submit', 'reset', 'image', 'file', 'range', 'color', 'date', 'time', 'datetime-local', 'month', 'week']
const TYPING = `textarea, [contenteditable="true"], input${NO_KEYBOARD.map(t => `:not([type="${t}"])`).join('')}`
const KEYBOARD_MIN = 140   // px the visual viewport must lose before it counts as a keyboard

/** True while an obstacle is on the page, a text field has focus or the keyboard is up. */
function useDockObstructed() {
  const [obstructed, setObstructed] = useState(false)
  useEffect(() => {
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
  }, [])
  return obstructed
}

/**
 * @param user    the signed-in user, or null for a guest
 * @param counts  { [path]: number }: red counts, same numbers as the sidebar
 */
export default function GlassDock({ user, counts = {} }) {
  const { t } = useI18n()
  const { pathname } = useLocation()
  const [open, setOpen] = useState(false)
  const dock = useRef(null)
  const logo = useRef(null)
  const away = useDockObstructed()
  const { key, label, items, activeIndex, menu } = dockFor(pathname, user)
  const sum = (list) => list.reduce((n, i) => n + countIn(i, counts), 0)
  const elsewhere = sum(menu) - sum(items)   // waits in a section this bar does not show

  // Pages and toasts make room through two body classes (see GlassDock.css):
  // has-dock = there is a bar, dock-up = it is on screen right now.
  useEffect(() => {
    document.body.classList.add('has-dock')
    document.body.classList.toggle('dock-up', !away)
    return () => document.body.classList.remove('has-dock', 'dock-up')
  }, [away])
  // The menu is out of reach once shut: focus inside it goes back to the logo.
  const close = () => {
    if (dock.current.querySelector('.dock-menu').contains(document.activeElement)) logo.current.focus({ preventScroll: true })
    setOpen(false)
  }
  useEffect(close, [pathname, away])

  return (
    <div
      ref={dock}
      className={`dock${open ? ' is-open' : ''}`}
      onKeyDown={e => { if (open && e.key === 'Escape') { setOpen(false); logo.current.focus() } }}
      onBlur={e => { if (e.relatedTarget && !e.currentTarget.contains(e.relatedTarget)) setOpen(false) }}
    >
      <div className="dock__veil" onClick={close} onTouchMove={close} />
      <div className={`glass-dock${away ? ' is-away' : ''}`} data-section={key} {...(away ? { inert: '' } : {})}>
        <button
          ref={logo}
          type="button"
          className="glass-dock__logo"
          onClick={() => (open ? close() : setOpen(true))}
          aria-expanded={open}
          aria-controls="dock-menu"
          aria-label={[t(label), t(open ? 'shell.closeMenu' : 'shell.openMenu'), elsewhere > 0 && t('shell.waiting', { count: elsewhere })].filter(Boolean).join(', ')}
        >
          <ArchMark small />
          {elsewhere > 0 && <i className="glass-dock__dot" />}
          <span key={label} className="glass-dock__where">{t(label)}</span>
        </button>
        <nav
          key={activeIndex < 0 ? 'sections' : key}
          className={`glass-dock__pages${activeIndex < 0 ? ' is-sections' : ''}`}
          aria-label={t('shell.dock', { group: t(label) })}
          style={{ '--dock-slots': items.length }}
          onClick={close}
        >
          {activeIndex >= 0 && (
            <span className="glass-dock__thumb" aria-hidden="true" style={{ transform: `translateX(${activeIndex * 100}%)` }} />
          )}
          {items.map((item, i) => <DockItem key={item.to} item={item} active={i === activeIndex} count={countIn(item, counts)} />)}
        </nav>
        <HolidayDecor slot="nav"><PetCompanion spot="nav" user={user} /></HolidayDecor>
      </div>
      <DockMenu rows={menu} current={key} counts={counts} open={open} onPick={close} />
    </div>
  )
}
