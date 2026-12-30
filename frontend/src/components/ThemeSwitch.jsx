import React from 'react'
import { useTheme, useFeature } from '../App'
import { useI18n } from '../i18n'

/** The light / dark lever: in the top bar on a desktop, in the avatar menu on
 *  a phone. Nothing for an account without the feature. */
export default function ThemeSwitch({ className = '' }) {
  const { isDark, toggleTheme } = useTheme()
  const { t } = useI18n()
  if (!useFeature('darkMode')) return null
  return (
    <div className={`toggle-container ${className}`} style={{ fontSize: '13px' }}>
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
  )
}
