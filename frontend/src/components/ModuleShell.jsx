import React, { useState, useEffect, useRef, useCallback } from 'react'
import { useI18n } from '../i18n'

/* ModuleShell — the pieces every tabbed module page (Market, Tasks) used to
   carry as private copies: the toast hook and its alert, the radio-pill tab
   bar, and the search box. Markup and class names are the ones index.css
   already styles (`.radio-inputs`, `.search`, `.app-toast`); nothing here
   adds a style. Every label is passed in already translated, so this file
   never reaches into a page's dictionary namespace. */

// ── Toast ─────────────────────────────────────────────────────────────────────
/** [toast, show]. `show(msg, type)` replaces any toast still on screen and
 *  restarts the clock, so a second message never inherits the first one's
 *  expiry; the pending timer is dropped on unmount. */
export function useToast(duration = 4000) {
  const [toast, setToast] = useState(null)
  const timer = useRef(null)

  const show = useCallback((msg, type = 'success') => {
    if (timer.current) clearTimeout(timer.current)
    setToast({ msg, type })
    timer.current = setTimeout(() => setToast(null), duration)
  }, [duration])

  useEffect(() => () => { if (timer.current) clearTimeout(timer.current) }, [])
  return [toast, show]
}

/* `inline` parks the toast in the page flow (Market puts it right under the
   tab bar) instead of fixed over the avatar and menu in the top-right. */
export function Toast({ toast, inline = false, assertive = false }) {
  if (!toast) return null
  return (
    <div className={`alert alert-${toast.type} app-toast${inline ? ' app-toast--inline' : ''}`} role={assertive ? 'alert' : 'status'} aria-live={assertive ? 'assertive' : 'polite'}>
      {toast.msg}
    </div>
  )
}

// ── Tab bar ───────────────────────────────────────────────────────────────────
/** The radio-pill switcher. `tabs` is [{ key, label, badge? }]; a numeric
 *  `badge` renders as the red count pill after the label. `scroll` lets the
 *  row pan on a phone instead of wrapping (Market's five tabs). */
export function TabBar({ name, tabs, value, onChange, scroll = false, className = 'mb-4' }) {
  const { fmt } = useI18n()
  return (
    <div className={`radio-inputs${scroll ? ' radio-inputs--scroll' : ''} ${className}`.trim()}>
      {tabs.map(tab => (
        <label className="radio" key={tab.key}>
          <input
            type="radio"
            name={name}
            checked={value === tab.key}
            onChange={() => onChange(tab.key)}
          />
          <span className="name">
            {tab.label}
            {tab.badge ? <span className="badge rounded-pill ms-1" style={{ background: '#c0392b', color: '#fff', fontSize: '.7rem', verticalAlign: 'middle' }}>{fmt.number(tab.badge)}</span> : null}
          </span>
        </label>
      ))}
    </div>
  )
}

// ── Search box ────────────────────────────────────────────────────────────────
/** One text field with a decorative magnifier and a clear button that only
 *  shows while there is text. `label` names the field for screen readers;
 *  `clearLabel` is the clear button's accessible name. */
export function SearchBox({ id, value, onChange, placeholder, label, clearLabel, className = '' }) {
  return (
    <div className={`search ${className}`.trim()}>
      <label className="visually-hidden" htmlFor={id}>{label}</label>
      <input
        id={id}
        className="search__input"
        type="search"
        placeholder={placeholder}
        value={value}
        onChange={e => onChange(e.target.value)}
      />
      <span className="search__button" aria-hidden="true">
        <i className="fas fa-search" aria-hidden="true" />
      </span>
      {value && (
        <button className="search__clear" type="button" onClick={() => onChange('')} aria-label={clearLabel}>
          <i className="fas fa-times" aria-hidden="true" />
        </button>
      )}
    </div>
  )
}

// ── Shell ─────────────────────────────────────────────────────────────────────
/** Tab bar, then the toast, then whatever the page renders for the current
 *  tab. The toast sits between the two so an inline toast lands under the
 *  tabs, where the eye already is; a fixed toast does not care about order. */
export default function ModuleShell({
  tabs, tabName, tab, onTab, scrollTabs = false, tabsClassName,
  toast = null, inlineToast = false, assertiveToast = false,
  children,
}) {
  return (
    <>
      <TabBar name={tabName} tabs={tabs} value={tab} onChange={onTab} scroll={scrollTabs} className={tabsClassName} />
      <Toast toast={toast} inline={inlineToast} assertive={assertiveToast} />
      {children}
    </>
  )
}
