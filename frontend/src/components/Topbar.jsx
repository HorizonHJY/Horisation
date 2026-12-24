import React from 'react'
import { useNavigate } from 'react-router-dom'
import { useAuth, useTheme, useFeature } from '../App'
import { api } from '../api'
import { useI18n, LangSwitch } from '../i18n'
import HolidayDecor from '../holiday/HolidayDecor'

export default function Topbar({ onMenuClick, menuButtonVisible = true }) {
  const { user, logout } = useAuth()
  const { isDark, toggleTheme } = useTheme()
  const canToggleTheme = useFeature('darkMode')
  const { t } = useI18n()
  const navigate = useNavigate()

  const handleLogout = async () => {
    await api.post('/api/auth/logout')
    logout()
    navigate('/login')
  }

  return (
    <div className="topbar">
      {/* One control on both form factors: opens the drawer on a phone,
          docks the sidebar on a desktop. Absent while the desktop sidebar is
          open — the close button is in the sidebar's own header then. */}
      {menuButtonVisible && (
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
          between the menu button and the controls, and stays inside it. */}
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
          <div className="dropdown">
            <div
              className="d-flex align-items-center gap-2"
              data-bs-toggle="dropdown"
              style={{ cursor: 'pointer' }}
            >
              <span className="user-name">{user.display_name}</span>
              {user.avatar_url ? (
                <img
                  src={user.avatar_url}
                  alt={user.display_name}
                  className="user-avatar"
                  width="32" height="32"
                  style={{ objectFit: 'cover' }}
                />
              ) : (
                <div className="user-avatar">
                  {user.display_name?.[0]?.toUpperCase()}
                </div>
              )}
            </div>
            <ul className="dropdown-menu dropdown-menu-end">
              <li>
                <button className="dropdown-item" onClick={() => navigate('/profile')}>
                  <i className="fas fa-user me-2" />{t('shell.profile')}
                </button>
              </li>
              {user.username && (
                <li>
                  <button className="dropdown-item" onClick={() => navigate(`/u/${user.username}`)}>
                    <i className="fas fa-id-card me-2" />{t('shell.publicProfile')}
                  </button>
                </li>
              )}
              <li><hr className="dropdown-divider" /></li>
              <li>
                <button className="dropdown-item text-danger" onClick={handleLogout}>
                  <i className="fas fa-sign-out-alt me-2" />{t('shell.logout')}
                </button>
              </li>
            </ul>
          </div>
        </div>
      )}
    </div>
  )
}
