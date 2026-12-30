import React, { useEffect, useRef, useState } from 'react'
import { Link } from 'react-router-dom'
import { Languages, MoonStar } from 'lucide-react'
import { useFeature } from '../App'
import { useI18n, LANG_NAMES } from '../i18n'
import { SETTINGS_ITEM } from '../nav'
import ThemeSwitch from './ThemeSwitch'

/**
 * The phone's avatar (`children`) and what it opens: Settings, language and
 * the light / dark lever, so the top bar itself stays free for the holiday
 * drawings. A tap outside, Esc or Settings closes it; the two switches leave
 * it open, so the change is seen.
 */
export default function AvatarMenu({ name, children }) {
  const { t, lang, setLang } = useI18n()
  const canToggleTheme = useFeature('darkMode')
  const [open, setOpen] = useState(false)
  const button = useRef(null)
  const close = () => setOpen(false)

  useEffect(() => {
    if (!open) return undefined
    const onKey = (e) => { if (e.key === 'Escape') { close(); button.current?.focus() } }
    document.addEventListener('keydown', onKey)
    return () => document.removeEventListener('keydown', onKey)
  }, [open])

  return (
    <div className="avatar-menu">
      <button ref={button} type="button" className="topbar-user" onClick={() => setOpen(o => !o)}
        aria-expanded={open} aria-label={`${name} · ${t('shell.accountMenu')}`}>
        {children}
      </button>
      {open && (
        <>
          <div className="avatar-menu__away" onClick={close} aria-hidden="true" />
          <div className="avatar-menu__panel">
            <Link to={SETTINGS_ITEM.to} className="avatar-menu__row" onClick={close}>
              <SETTINGS_ITEM.icon size={20} strokeWidth={1.75} aria-hidden="true" />
              <span>{t(SETTINGS_ITEM.label)}</span>
            </Link>
            <div className="avatar-menu__row">
              <Languages size={20} strokeWidth={1.75} aria-hidden="true" />
              <span>{t('shell.language')}</span>
              <div className="lang-toggle" data-lang={lang} role="group" aria-label={t('shell.switchLanguage')}>
                <span className="lang-toggle__thumb" aria-hidden="true" />
                {LANG_NAMES.map(([code, label]) => (
                  <button key={code} type="button" className={lang === code ? 'is-on' : ''}
                    aria-pressed={lang === code} onClick={() => setLang(code)}>{label}</button>
                ))}
              </div>
            </div>
            {canToggleTheme && (
              <div className="avatar-menu__row avatar-menu__row--lever">
                <MoonStar size={20} strokeWidth={1.75} aria-hidden="true" />
                <span>{t('shell.darkTheme')}</span>
                <ThemeSwitch />
              </div>
            )}
          </div>
        </>
      )}
    </div>
  )
}
