import React, { useState } from 'react'
import { Link, NavLink, useLocation } from 'react-router-dom'
import { ChevronDown } from 'lucide-react'
import { useAuth, useNotifications } from '../App'
import ArchMark from './ArchMark'
import { holds, inSettings, sectionsFor } from '../lib/navDock'
import { SETTINGS_ITEM } from '../nav'
import { useI18n } from '../i18n'
import HolidayDecor from '../holiday/HolidayDecor'
import PetCompanion from './PetCompanion'

/* Which sections the viewer has folded shut, per browser. Only folded keys
   are kept, so every section starts open. */
const FOLDED_KEY = 'archbay.nav.folded'

function readFolded() {
  try {
    const list = JSON.parse(localStorage.getItem(FOLDED_KEY))
    return new Set(Array.isArray(list) ? list : [])
  } catch { return new Set() }
}

function NavRow({ item, current, count = 0 }) {
  const { t } = useI18n()
  const { to, icon: Icon, label } = item
  return (
    <Link to={to} className={`nav-item${current ? ' active' : ''}`} aria-current={current ? 'page' : undefined}>
      <Icon size={16} strokeWidth={1.75} aria-hidden="true" />
      <span>{t(label)}</span>
      {count > 0 && (
        <span className="badge bg-danger ms-auto" style={{ fontSize: '.65rem', minWidth: 18 }}>
          {count > 99 ? '99+' : count}
        </span>
      )}
    </Link>
  )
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
 * The desktop's navigation panel; a phone has the bar at the bottom instead
 * (GlassDock). Either docked (open) or gone (closed): the button in its
 * header closes it, the one in the topbar opens it. See Layout.
 */
export default function Sidebar({ open, onCollapse }) {
  const { user } = useAuth()
  const { t } = useI18n()
  // Messages you have not read plus people waiting on an answer from you.
  // `marketNew` is independent of that total: it only tints the Market item.
  const { badgeTotal, marketNew } = useNotifications()
  const { pathname } = useLocation()

  /* Each item is gated on its own flag by `navAllowed` (lib/navDock.js),
     the one gate the phone's bottom bar uses too. It reads the same
     FEATURES map the routes do, so the sidebar and FeatureRoute cannot
     disagree. A guest (no user) only sees items marked `guest: true`. */
  const [home, ...sections] = sectionsFor(user)

  const [folded, setFolded] = useState(readFolded)
  const toggleSection = (key) => {
    const next = new Set(folded)
    if (!next.delete(key)) next.add(key)
    setFolded(next)
    try { localStorage.setItem(FOLDED_KEY, JSON.stringify([...next])) } catch { /* private mode */ }
  }

  // The red counts that sit on Friends and Market; summed per section so a
  // folded one still says something is waiting.
  const countFor = (to) => (to === '/friends' ? badgeTotal : to === '/market' ? marketNew : 0)
  const row = (item) => (
    <NavRow key={item.to} item={item} current={holds(item, pathname)} count={countFor(item.to)} />
  )

  return (
    <div
      className="sidebar d-flex flex-column"
      style={{ height: '100vh' }}
      aria-label={t('shell.navigation')}
      // Off-screen, its links must not be in the tab order, or Tab walks
      // through a menu nobody can see. React 18 wants the attribute as an
      // empty string, not a boolean.
      {...(open ? {} : { inert: '' })}
    >
      <div className="logo">
        <Link to="/home" className="logo__home" aria-label={`Arch Bay, ${t('nav.home')}`}>
          <ArchMark style={{ height: 40, width: 'auto' }} />
          <span className="brand-wordmark" style={{ fontSize: '1.25rem' }}>Arch Bay</span>
        </Link>
        {/* The way to close it lives on the thing being closed. */}
        <button
          type="button"
          className="sidebar-collapse"
          onClick={onCollapse}
          aria-label={t('shell.closeMenu')}
          title={t('shell.closeShortcut')}
        >
          <i className="fas fa-angles-left" aria-hidden="true" />
        </button>
      </div>

      <div className="sidebar-nav">
        <div className="nav-section">{home.items.map(row)}</div>
        {sections.map(({ key, label, items }) => (
          <NavSection
            key={key}
            id={key}
            title={t(label)}
            collapsed={folded.has(key)}
            onToggle={() => toggleSection(key)}
            hasActive={items.some(i => holds(i, pathname))}
            count={items.reduce((n, i) => n + countFor(i.to), 0)}
          >
            {items.map(row)}
          </NavSection>
        ))}
      </div>

      <HolidayDecor slot="nav"><PetCompanion spot="nav" user={user} /></HolidayDecor>

      {/* Footer: pinned under the scrollable map, so Settings never scrolls
          out of reach. The admin pages open from Settings, so it is lit there too. */}
      <div className="nav-section sidebar-footer">
        {user ? (
          <NavRow item={SETTINGS_ITEM} current={inSettings(pathname)} />
        ) : (
          <>
            <NavLink
              to="/login"
              className={({ isActive }) => `nav-item${isActive ? ' active' : ''}`}
            >
              <i className="fas fa-sign-in-alt" />
              <span>{t('auth.signIn')}</span>
            </NavLink>
            <NavLink
              to="/register"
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
}
