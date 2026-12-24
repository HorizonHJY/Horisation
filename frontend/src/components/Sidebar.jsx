import React, { forwardRef, useEffect, useState } from 'react'
import { NavLink, useNavigate, useLocation } from 'react-router-dom'
import { ChevronDown } from 'lucide-react'
import { useAuth, useNotifications } from '../App'
import { canAccess } from '../features'
import { isNativeApp } from '../lib/platform'
import { NAV_SECTIONS, SETTINGS_ITEM } from '../nav'
import { readRecent, recordVisit, labelFor } from '../recent'
import { useI18n } from '../i18n'
import HolidayDecor from '../holiday/HolidayDecor'

export function ArchMark({ className, style }) {
  return (
    <svg viewBox="0 0 160 130" fill="none" xmlns="http://www.w3.org/2000/svg" className={className} style={style} aria-hidden="true">
      <path d="M14 118 C14 118 14 34 80 16 C146 34 146 118 146 118 L128 118 C128 118 128 50 80 34 C32 50 32 118 32 118 Z" fill="currentColor"/>
      <path d="M48 118 C48 92 112 92 112 118 Z" fill="currentColor"/>
      <ellipse cx="80" cy="120" rx="66" ry="6" fill="currentColor" opacity="0.15"/>
    </svg>
  )
}

/* Which sections the viewer has folded shut. Every section starts open; the
   set only ever holds keys the viewer collapsed, so a new section is open
   by default on every device. */
const COLLAPSED_KEY = 'archbay.nav.collapsed'

function readCollapsed() {
  try {
    const raw = localStorage.getItem(COLLAPSED_KEY)
    const list = raw ? JSON.parse(raw) : ['game', 'fun']
    return new Set(Array.isArray(list) ? list.filter(k => typeof k === 'string') : [])
  } catch {
    return new Set()
  }
}

function writeCollapsed(set) {
  try { localStorage.setItem(COLLAPSED_KEY, JSON.stringify([...set])) } catch { /* private mode */ }
}

/**
 * One titled group of links. The title is the toggle; the body folds with a
 * grid-row transition so no height has to be measured. Collapsed, the body
 * is inert so Tab skips links nobody can see, and the title carries a dot
 * for the current page and a count for anything waiting inside.
 */
function NavSection({ id, title, collapsed, onToggle, hasActive, count, children }) {
  const bodyId = `nav-section-${id}`
  return (
    <div className={`nav-section${collapsed ? ' is-collapsed' : ''}`}>
      <button
        type="button"
        className={`nav-title nav-title--toggle${collapsed && hasActive ? ' has-active' : ''}`}
        onClick={onToggle}
        aria-expanded={!collapsed}
        aria-controls={bodyId}
      >
        <span className="nav-title__text">{title}</span>
        {collapsed && count > 0 && (
          <span className="nav-title__count" aria-label={`${count} waiting`}>{count > 99 ? '99+' : count}</span>
        )}
        <ChevronDown size={14} strokeWidth={2} className="nav-title__chev" aria-hidden="true" />
      </button>
      <div
        id={bodyId}
        className="nav-section__body"
        {...(collapsed ? { inert: '' } : {})}
      >
        <div className="nav-section__inner">{children}</div>
      </div>
    </div>
  )
}

/**
 * The navigation panel. On a phone it is the slide-in drawer it always was.
 * On a desktop it is either docked (open) or gone (closed); the button in
 * its header closes it, the one in the topbar opens it. See Layout.
 */
const Sidebar = forwardRef(function Sidebar(
  { isOpen, onClose, docked, onCollapse, hidden },
  ref,
) {
  const { user, logout } = useAuth()
  const { t } = useI18n()
  // Messages you have not read plus people waiting on an answer from you.
  // `marketNew` is independent of that total: it only tints the Market item.
  const { badgeTotal, marketNew } = useNotifications()
  const navigate = useNavigate()
  const location = useLocation()

  const isAdmin   = !isNativeApp() && user?.role_info?.permissions?.includes('admin')
  const SettingsIcon = SETTINGS_ITEM.icon

  /* Recently visited — recorded on every route change, read on render. The
     event lets a mounted sidebar refresh when a poll-less navigation lands. */
  const [recent, setRecent] = useState(() => readRecent())
  useEffect(() => { recordVisit(location.pathname) }, [location.pathname])
  useEffect(() => {
    const sync = () => setRecent(readRecent())
    window.addEventListener('archbay:recent', sync)
    return () => window.removeEventListener('archbay:recent', sync)
  }, [])

  /* Each item is gated on its own flag. `canAccess` reads the same FEATURES
     map the routes do, so the sidebar and FeatureRoute cannot disagree. A
     guest (no user) only sees items the map marks `guest: true`. */
  const allowed = (item) => {
    if (!user && !item.guest) return false
    if (item.feature && !canAccess(user?.role, item.feature)) return false
    // roleOnly pins an item to one role — used for closed-beta features that
    // the backend has gated the same way (e.g. Pet while PET_CLOSED_BETA).
    if (item.roleOnly && user?.role !== item.roleOnly) return false
    return true
  }

  // A remembered path only shows if the *current* viewer may open it. The
  // recent list is nav-shaped, so reuse the same gate rather than trust it
  // (a guest who signs out must not keep a Memo shortcut).
  const navItemFor = (path) =>
    NAV_SECTIONS.flatMap(s => s.items).find(i => i.to === path)

  const sections = NAV_SECTIONS
    .filter(s => s.key !== 'main')
    .map(s => ({ ...s, items: s.items.filter(allowed) }))
    .filter(s => s.items.length > 0)

  /* Folded sections, by key. Any section can fold; the set is per browser. */
  const [collapsed, setCollapsed] = useState(() => readCollapsed())
  const toggleSection = (key) => setCollapsed(prev => {
    const next = new Set(prev)
    if (next.has(key)) next.delete(key); else next.add(key)
    writeCollapsed(next)
    return next
  })

  // Is the page we are on inside this list of paths? Used to mark a folded
  // section's title so the current page is never simply gone from the map.
  const containsActive = (paths) =>
    paths.some(p => location.pathname === p || location.pathname.startsWith(p + '/'))

  // The red counts that sit on Friends and Market; summed per section so a
  // folded Community still says something is waiting.
  const countFor = (to) => (to === '/friends' ? badgeTotal : to === '/market' ? marketNew : 0)
  const visibleRecent = recent.filter(p => { const it = navItemFor(p); return it && allowed(it) })
  const homeItem = NAV_SECTIONS.flatMap(s => s.items).find(i => i.to === '/home')
  const HomeIcon = homeItem?.icon
  // The page you are on is not a place you "recently visited": it already
  // sits highlighted in its own section, and showing it twice read as a
  // duplicate (Market appeared under Recent and under Community at once).
  // Dropping it here, not from storage, means it comes back the moment
  // you leave. Home is pinned above the list, so it is never a duplicate.
  const isCurrent = (p) => location.pathname === p || location.pathname.startsWith(p + '/')
  const recentItems = visibleRecent
    .filter(p => p !== '/home' && p !== '/profile' && !isCurrent(p))
    .slice(0, 3)
    .map(path => ({ path, label: labelFor(path), item: navItemFor(path) }))

  function handleLogout() {
    logout()
    navigate('/login')
    onClose?.()
  }

  return (
    <div
      ref={ref}
      className={`sidebar d-flex flex-column${isOpen ? ' sidebar-open' : ''}`}
      style={{ height: '100vh' }}
      aria-label={t('shell.navigation')}
      // Off-screen on a desktop, its links must not be in the tab order —
      // or Tab walks through a menu nobody can see. React 18 wants the
      // attribute as an empty string, not a boolean.
      {...(hidden ? { inert: '' } : {})}
    >
      <div className="logo">
        <ArchMark style={{ height: 40, width: 'auto' }} />
        <span className="brand-wordmark" style={{ fontSize: '1.25rem' }}>Arch Bay</span>
        {!docked && isOpen && (
          <button
            type="button"
            className="sidebar-collapse sidebar-close-mobile"
            onClick={onClose}
            aria-label={t('shell.closeMenu')}
          >
            <i className="fas fa-xmark" aria-hidden="true" />
          </button>
        )}
        {/* Desktop only: the way to close it lives on the thing being closed. */}
        {docked && (
          <button
            type="button"
            className="sidebar-collapse"
            onClick={onCollapse}
            aria-label={t('shell.closeMenu')}
            title={t('shell.closeShortcut')}
          >
            <i className="fas fa-angles-left" aria-hidden="true" />
          </button>
        )}
      </div>

      <div className="sidebar-nav">
        <NavSection
          id="recent"
          title={t('nav.recent')}
          collapsed={collapsed.has('recent')}
          onToggle={() => toggleSection('recent')}
          hasActive={containsActive(['/home', ...recentItems.map(r => r.path)])}
          count={0}
        >
          {homeItem && HomeIcon && (
            <NavLink
              to="/home"
              onClick={onClose}
              className={({ isActive }) => `nav-item${isActive ? ' active' : ''}`}
            >
              <HomeIcon size={16} strokeWidth={1.75} aria-hidden="true" />
              <span>{t('nav.home')}</span>
            </NavLink>
          )}
          {recentItems.map(({ path, label, item }) => {
            const Icon = item?.icon
            return (
              <NavLink
                key={path}
                to={path}
                onClick={onClose}
                className={({ isActive }) => `nav-item${isActive ? ' active' : ''}`}
              >
                {Icon
                  ? <Icon size={16} strokeWidth={1.75} aria-hidden="true" />
                  : <i className="fas fa-clock-rotate-left" aria-hidden="true" />}
                <span>{t(label)}</span>
              </NavLink>
            )
          })}
        </NavSection>

        {sections.map(({ key, title, items }) => (
          <NavSection
            key={key}
            id={key}
            title={t(title)}
            collapsed={collapsed.has(key)}
            onToggle={() => toggleSection(key)}
            hasActive={containsActive(items.map(i => i.to))}
            count={items.reduce((n, i) => n + countFor(i.to), 0)}
          >
            {items.map(({ to, icon: Icon, label }) => (
              <NavLink
                key={label}
                to={to}
                onClick={onClose}
                className={({ isActive }) => `nav-item${isActive ? ' active' : ''}`}
              >
                <Icon size={16} strokeWidth={1.75} aria-hidden="true" />
                <span>{t(label)}</span>
                {to === '/friends' && badgeTotal > 0 && (
                  <span className="badge bg-danger ms-auto" style={{ fontSize: '.65rem', minWidth: 18 }}>
                    {badgeTotal > 99 ? '99+' : badgeTotal}
                  </span>
                )}
                {to === '/market' && marketNew > 0 && (
                  <span className="badge bg-danger ms-auto" style={{ fontSize: '.65rem', minWidth: 18 }}>
                    {marketNew > 99 ? '99+' : marketNew}
                  </span>
                )}
              </NavLink>
            ))}
          </NavSection>
        ))}

        {isAdmin && (
          <NavSection
            id="admin"
            title={t('nav.admin')}
            collapsed={collapsed.has('admin')}
            onToggle={() => toggleSection('admin')}
            hasActive={containsActive(['/admin'])}
            count={0}
          >
            <NavLink to="/admin" end onClick={onClose} className={({ isActive }) => `nav-item${isActive ? ' active' : ''}`}>
              <i className="fas fa-users-cog" />
              <span>{t('nav.userManagement')}</span>
            </NavLink>
            <NavLink to="/admin/system" onClick={onClose} className={({ isActive }) => `nav-item${isActive ? ' active' : ''}`}>
              <i className="fas fa-cogs" />
              <span>{t('nav.system')}</span>
            </NavLink>
          </NavSection>
        )}

      </div>

      {/* Footer: pinned under the scrollable map. Settings sits here rather
          than in a section so it never scrolls out of reach. */}
      <div className="nav-section sidebar-footer">
        {user ? (
          <>
            <NavLink
              to={SETTINGS_ITEM.to}
              onClick={onClose}
              className={({ isActive }) => `nav-item${isActive ? ' active' : ''}`}
            >
              <SettingsIcon size={16} strokeWidth={1.75} aria-hidden="true" />
              <span>{t(SETTINGS_ITEM.label)}</span>
            </NavLink>
            <button className="nav-item w-100 border-0 bg-transparent text-start" onClick={handleLogout}>
              <i className="fas fa-sign-out-alt" />
              <span>{t('shell.logout')}</span>
            </button>
          </>
        ) : (
          <>
            <NavLink
              to="/login"
              onClick={onClose}
              className={({ isActive }) => `nav-item${isActive ? ' active' : ''}`}
            >
              <i className="fas fa-sign-in-alt" />
              <span>{t('auth.signIn')}</span>
            </NavLink>
            <NavLink
              to="/register"
              onClick={onClose}
              className={({ isActive }) => `nav-item${isActive ? ' active' : ''}`}
            >
              <i className="fas fa-user-plus" />
              <span>{t('auth.register')}</span>
            </NavLink>
          </>
        )}
      </div>
      <HolidayDecor slot="sidebar" />
    </div>
  )
})

export default Sidebar
