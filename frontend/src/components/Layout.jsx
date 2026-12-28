import React, { useCallback, useEffect, useState } from 'react'
import { Outlet, useLocation } from 'react-router-dom'
import Sidebar from './Sidebar'
import Topbar from './Topbar'
import AnnouncementBanner from './AnnouncementBanner'
import AnnouncementsProvider from './AnnouncementsProvider'
import PushPromptBanner from './PushPromptBanner'
import GlassDock from './GlassDock'
import { useAuth, useNotifications } from '../App'
import useDragScroll from '../hooks/useDragScroll'

/**
 * The shell.
 *
 * Desktop: the sidebar is docked and open. The button in its header closes
 * it, the one at the top-left of the page opens it again; closed, nothing of
 * it remains (no hover, no rail). `[` does the same from the keyboard. The
 * choice is remembered. Below 1024px (a tablet held upright) it starts closed.
 *
 * Phone: the hamburger and the slide-in drawer, plus the glass dock at the
 * bottom of a group's pages (GlassDock). The dock is not rendered on a
 * desktop width and steps out while the drawer is open.
 */

const DESKTOP = '(min-width: 768px)'
const NAV_KEY = 'archbay.nav'          // 'open' | 'closed'

function readOpen() {
  let saved = null
  try { saved = localStorage.getItem(NAV_KEY) } catch { /* private mode */ }
  return saved ? saved === 'open' : window.matchMedia('(min-width: 1024px)').matches
}

export default function Layout() {
  useDragScroll()
  const [mobileOpen, setMobileOpen] = useState(false)
  const [open, setOpen] = useState(readOpen)
  const [isDesktop, setIsDesktop] = useState(
    () => typeof window !== 'undefined' && window.matchMedia(DESKTOP).matches)
  const location = useLocation()
  const { user } = useAuth()
  // Same two counts the sidebar shows on Friends and Market.
  const { badgeTotal, marketNew } = useNotifications()

  useEffect(() => {
    const mq = window.matchMedia(DESKTOP)
    const apply = () => setIsDesktop(mq.matches)
    mq.addEventListener('change', apply)
    return () => mq.removeEventListener('change', apply)
  }, [])

  // Moving between pages closes the phone drawer. A docked desktop sidebar
  // stays: you opened it on purpose, and navigating is what it is for.
  useEffect(() => { setMobileOpen(false) }, [location.pathname])

  const toggle = useCallback(() => {
    if (!isDesktop) { setMobileOpen(o => !o); return }
    setOpen(o => {
      const next = !o
      try { localStorage.setItem(NAV_KEY, next ? 'open' : 'closed') } catch { /* private mode */ }
      return next
    })
  }, [isDesktop])

  useEffect(() => {
    if (!isDesktop) return
    const onKey = (e) => {
      if (e.target.closest?.('input, textarea, select, [contenteditable="true"]')) return
      if (e.key === '[' && !e.metaKey && !e.ctrlKey && !e.altKey) { e.preventDefault(); toggle() }
    }
    document.addEventListener('keydown', onKey)
    return () => document.removeEventListener('keydown', onKey)
  }, [isDesktop, toggle])

  const sidebarVisible = isDesktop ? open : mobileOpen

  return (
    <div className="shell" data-nav={open ? 'open' : 'closed'}>
      <Sidebar
        isOpen={mobileOpen}
        onClose={() => setMobileOpen(false)}
        docked={isDesktop && open}
        onCollapse={toggle}
        hidden={!sidebarVisible}
      />
      {mobileOpen && (
        <div className="sidebar-overlay" onClick={() => setMobileOpen(false)} />
      )}
      <Topbar onMenuClick={toggle} menuButtonVisible={!isDesktop || !open} />
      <div className="main-content">
        <AnnouncementsProvider>
          <div className="page-content">
            <AnnouncementBanner />
            <PushPromptBanner />
            <Outlet />
          </div>
        </AnnouncementsProvider>
      </div>
      <GlassDock
        user={user}
        counts={{ '/friends': badgeTotal, '/market': marketNew }}
        suppressed={isDesktop}
        away={mobileOpen}
      />
    </div>
  )
}
