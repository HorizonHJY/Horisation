import React, { createContext, useCallback, useContext, useEffect, useMemo, useRef, useState } from 'react'
import { translate, pick, errText } from './dict.js'
import { makeFmt } from './fmt.js'
import { getLang, setLangExternal, setDocLang, notifyLang } from './store.js'
import { api } from '../api.js'

const LangCtx = createContext(null)

export function LangProvider({ user, updateUser, children }) {
  // Language switching is open to everyone, guests included.
  const canSwitch = true
  const [lang, setLangState] = useState(() => canSwitch ? getLang() : 'en')

  // Track previous username to detect login/logout transitions.
  const prevUser = useRef(null)
  useEffect(() => {
    const prev = prevUser.current
    prevUser.current = user?.username ?? null

    if (!user) {
      // Logged out: reset to localStorage value (or 'en').
      setLangState(canSwitch ? getLang() : 'en')
      return
    }
    if (!canSwitch) { setLangState('en'); return }

    const serverLang = user.lang
    if (serverLang === 'en' || serverLang === 'zh') {
      // Server has a value — it wins.
      if (serverLang !== lang || prev !== user.username) {
        setLangState(serverLang)
        setLangExternal(serverLang)
      }
    } else if (prev !== user.username) {
      // First login with no server preference: upload local value.
      const local = getLang()
      api.patch('/api/auth/me/settings', { lang: local }).catch(() => {})
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [user?.username, user?.lang, canSwitch])

  // Keep document attributes in sync; only persist to storage when the user
  // can switch (non-switchable sessions must not overwrite another user's pref).
  useEffect(() => {
    if (canSwitch) {
      setLangExternal(lang)
    } else {
      setDocLang(lang)
    }
  }, [lang, canSwitch])

  const setLang = (newLang) => {
    if (!canSwitch || (newLang !== 'en' && newLang !== 'zh')) return
    setLangState(newLang)
    setLangExternal(newLang)
    notifyLang(newLang)
    if (user) {
      api.patch('/api/auth/me/settings', { lang: newLang })
        .then(d => {
          if (d?.ok && updateUser) updateUser(prev => ({ ...prev, lang: newLang }))
        })
        .catch(() => {})
    }
  }

  // Stable per language so pages can list `t` in hook deps without
  // re-running on every render.
  const t = useCallback((key, vars) => translate(lang, key, vars), [lang])
  const fmt = useMemo(() => makeFmt(lang), [lang])

  return (
    <LangCtx.Provider value={{ lang, setLang, t, fmt, canSwitch }}>
      {children}
    </LangCtx.Provider>
  )
}

export function useI18n() {
  const ctx = useContext(LangCtx)
  if (!ctx) throw new Error('useI18n must be used inside LangProvider')
  return ctx
}

/** Alias kept for internal use. */
export const useLang = useI18n

/** Re-exported so pages import one module for `t`, `fmt` and `pick`. */
export { pick, errText }

/**
 * Set document.title from a dict key.
 * Call at the top of a page component: usePageTitle('nav.market')
 * `text` wins over the key: the name of the thing the page shows, once loaded.
 * Leaving the page puts the plain name back, for pages that set no title.
 */
export function usePageTitle(titleKey, text) {
  const { t } = useI18n()
  useEffect(() => {
    const page = text || (titleKey ? t(titleKey) : null)
    document.title = page ? `${page} — Arch Bay` : 'Arch Bay'
    return () => { document.title = 'Arch Bay' }
  })
}

/**
 * Globe icon dropdown — rendered only when canSwitch is true.
 * Menu items are always in their own language (CN/EN), never translated.
 */
export function LangSwitch({ className = '' }) {
  const { t, lang, setLang, canSwitch } = useI18n()
  const [open, setOpen] = useState(false)

  if (!canSwitch) return null

  const choose = (l) => { setLang(l); setOpen(false) }

  return (
    <div className={`dropdown d-inline-block${className ? ' ' + className : ''}`}>
      <button
        type="button"
        className="btn btn-link btn-sm lang-switch-btn"
        onClick={() => setOpen(o => !o)}
        aria-haspopup="menu"
        aria-expanded={open}
        aria-label={t('shell.switchLanguage')}
        title={t('shell.switchLanguage')}
        style={{ padding: '.25rem .5rem', color: 'inherit', textDecoration: 'none', lineHeight: 1 }}
      >
        <i className="fas fa-globe" style={{ fontSize: '1rem' }} aria-hidden="true" />
        <span style={{ fontSize: '.74rem', marginLeft: '.3rem' }} aria-hidden="true">
          {lang === 'zh' ? '中文' : 'EN'}
        </span>
      </button>
      {open && (
        <>
          <div
            style={{ position: 'fixed', inset: 0, zIndex: 999 }}
            onClick={() => setOpen(false)}
            aria-hidden="true"
          />
          <ul
            className="dropdown-menu dropdown-menu-end show"
            role="menu"
            style={{ zIndex: 1000, minWidth: '8rem' }}
          >
            <li>
              <button
                type="button"
                role="menuitemradio"
                className={`dropdown-item${lang === 'zh' ? ' active' : ''}`}
                onClick={() => choose('zh')}
                aria-checked={lang === 'zh'}
              >
                {lang === 'zh' && <i className="fas fa-check me-2" aria-hidden="true" />}中文
              </button>
            </li>
            <li>
              <button
                type="button"
                role="menuitemradio"
                className={`dropdown-item${lang === 'en' ? ' active' : ''}`}
                onClick={() => choose('en')}
                aria-checked={lang === 'en'}
              >
                {lang === 'en' && <i className="fas fa-check me-2" aria-hidden="true" />}English
              </button>
            </li>
          </ul>
        </>
      )}
    </div>
  )
}
