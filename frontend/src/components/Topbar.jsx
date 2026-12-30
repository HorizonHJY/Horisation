import React from 'react'
import { Link, useNavigate } from 'react-router-dom'
import { useAuth, useTheme, useFeature } from '../App'
import { useI18n, LangSwitch } from '../i18n'
import { SETTINGS_ITEM } from '../nav'
import HolidayDecor from '../holiday/HolidayDecor'
import PetCompanion from './PetCompanion'

/**
 * On a phone the bar starts with the site's name (the menu is the bar at the
 * bottom, GlassDock). On a desktop it starts with the button that opens the
 * sidebar, and with nothing while the sidebar is open.
 */
export default function Topbar({ onPhone = false, onMenuClick }) {
  const { user } = useAuth()
  const { isDark, toggleTheme } = useTheme()
  const canToggleTheme = useFeature('darkMode')
  const { t } = useI18n()
  const navigate = useNavigate()

  return (
    <div className="topbar">
      {onPhone ? (
        <Link to="/home" className={`brand-wordmark topbar-name${user ? '' : ' is-guest'}`} aria-label={`Arch Bay, ${t('nav.home')}`}>Arch Bay</Link>
      ) : onMenuClick && (
        <button
          className="hamburger-btn"
          onClick={onMenuClick}
          aria-label={t('shell.openMenu')}
          title={t('shell.menuShortcut')}
        >
          <i className="fas fa-bars" aria-hidden="true" />
        </button>
      )}
      {/* The holiday's decoration, or on an ordinary day the member's cat. Either fills
          the free space between what is on the left and the controls, and stays inside it. */}
      <HolidayDecor slot="topbar"><PetCompanion spot="topbar" user={user} /></HolidayDecor>
      <span className="me-auto" />
      {!user && (
        <div className="d-flex align-items-center gap-1">
          <LangSwitch />
          <button
            className="btn btn-link btn-sm"
            style={{ padding: '.25rem .5rem', textDecoration: 'none' }}
            onClick={() => navigate('/login')}
          >
            {t('auth.signIn')}
          </button>
          <button
            className="btn btn-primary btn-sm"
            style={{ padding: '.25rem .75rem' }}
            onClick={() => navigate('/register')}
          >
            {t('auth.register')}
          </button>
        </div>
      )}
      {user && (
        <div className="d-flex align-items-center gap-2">
          <LangSwitch />
          {canToggleTheme && (
            <div className="toggle-container me-3" style={{ fontSize: '13px' }}>
              <input
                type="checkbox"
                className="toggle-input"
                checked={isDark}
                onChange={toggleTheme}
                aria-label={t('shell.darkMode')}
              />
              <div className="toggle-handle-wrapper">
                <div className="toggle-handle">
                  <div className="toggle-handle-knob" />
                  <div className="toggle-handle-bar-wrapper">
                    <div className="toggle-handle-bar" />
                  </div>
                </div>
              </div>
              <div className="toggle-base">
                <div className="toggle-base-inside" />
              </div>
            </div>
          )}
          {/* One way in: the settings page holds the rest (public profile, log out). */}
          <Link
            to={SETTINGS_ITEM.to}
            className="topbar-user"
            aria-label={`${user.display_name} · ${t(SETTINGS_ITEM.label)}`}
            title={t(SETTINGS_ITEM.label)}
          >
            <span className="user-name">{user.display_name}</span>
            {user.avatar_url ? (
              <img
                src={user.avatar_url}
                alt=""
                className="user-avatar"
                width="32" height="32"
                style={{ objectFit: 'cover' }}
              />
            ) : (
              <span className="user-avatar">
                {user.display_name?.[0]?.toUpperCase()}
              </span>
            )}
          </Link>
        </div>
      )}
    </div>
  )
}
