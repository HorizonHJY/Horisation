import React from 'react'
import { Link, useNavigate } from 'react-router-dom'
import { useAuth } from '../App'
import { useI18n, LangSwitch } from '../i18n'
import { SETTINGS_ITEM } from '../nav'
import HolidayDecor from '../holiday/HolidayDecor'
import AvatarMenu from './AvatarMenu'
import BackButton from './BackButton'
import ThemeSwitch from './ThemeSwitch'

/**
 * On a phone the bar holds as little as it can, so a holiday's drawing has the
 * width: a back arrow on a page under another one, and the avatar, whose menu
 * has Settings, language and the light / dark lever. On a desktop it starts
 * with the button that opens the sidebar (nothing while the sidebar is open)
 * and keeps those controls in the bar.
 */
export default function Topbar({ onPhone = false, onMenuClick }) {
  const { user } = useAuth()
  const { t } = useI18n()
  const navigate = useNavigate()

  const badge = user && (
    <>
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
    </>
  )

  return (
    <div className="topbar">
      {onPhone ? <BackButton /> : onMenuClick && (
        <button
          className="hamburger-btn"
          onClick={onMenuClick}
          aria-label={t('shell.openMenu')}
          title={t('shell.menuShortcut')}
        >
          <i className="fas fa-bars" aria-hidden="true" />
        </button>
      )}
      {/* Nothing on an ordinary day. On a holiday it fills the free space
          between what is on the left and the controls, and stays inside it. */}
      <HolidayDecor slot="topbar" />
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
      {user && onPhone && <AvatarMenu name={user.display_name}>{badge}</AvatarMenu>}
      {user && !onPhone && (
        <div className="d-flex align-items-center gap-2">
          <LangSwitch />
          <ThemeSwitch className="me-3" />
          {/* One way in: the settings page holds the rest (public profile, log out). */}
          <Link
            to={SETTINGS_ITEM.to}
            className="topbar-user"
            aria-label={`${user.display_name} · ${t(SETTINGS_ITEM.label)}`}
            title={t(SETTINGS_ITEM.label)}
          >
            {badge}
          </Link>
        </div>
      )}
    </div>
  )
}
