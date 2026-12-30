import React from 'react'
import { Link, useNavigate } from 'react-router-dom'
import { useAuth } from '../App'
import { useI18n, LangSwitch } from '../i18n'
import { SETTINGS_ITEM } from '../nav'
import HolidayDecor from '../holiday/HolidayDecor'
import PetCompanion from './PetCompanion'
import BackButton from './BackButton'

/**
 * The bar holds as little as it can, so a holiday's drawing has the width: on
 * the left the back arrow (phone, on a page under another one) or the button
 * that opens the sidebar (desktop, while it is closed); on the right the
 * avatar. Language and appearance are in Settings → System; a guest, who has no
 * settings page, gets the language here.
 */
export default function Topbar({ onPhone = false, onMenuClick }) {
  const { user } = useAuth()
  const { t } = useI18n()
  const navigate = useNavigate()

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
      {/* One way in: the settings page holds the rest (public profile, log out). */}
      {user && (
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
      )}
    </div>
  )
}
