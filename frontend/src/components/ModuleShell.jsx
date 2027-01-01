import React, { useState, useEffect, useRef, useCallback } from 'react'
import { NavLink } from 'react-router-dom'
import { useI18n } from '../i18n'

/* ModuleShell — the pieces pages share instead of keeping private copies: the
   toast, the section switch (TabBar), the search box (SearchBox), the date
   order button (SortToggle) and the filter pills (Chips). Their look lives in
   index.css (`.radio-inputs`, `.search`, `.sort-toggle`, `.cat-chips`), so one
   change there reaches every page. Labels are passed in already translated. */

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

export function Toast({ toast, assertive = false }) {
  if (!toast) return null
  return (
    <div className={`alert alert-${toast.type} app-toast`} role={assertive ? 'alert' : 'status'} aria-live={assertive ? 'assertive' : 'polite'}>
      {toast.msg}
    </div>
  )
}

// ── Tab bar ───────────────────────────────────────────────────────────────────
/** The one section switch of the site. `tabs` is [{ key, label, icon?, badge?,
 *  to?, end?, onClick? }]: `icon` is a Font Awesome name, a numeric `badge` is the red
 *  count after the label, and tabs with a `to` are links to other pages (`end`
 *  and `onClick` are for those). */
export function TabBar({ name, tabs, value, onChange, label, disabled, className = 'mb-4' }) {
  const { fmt } = useI18n()
  const inner = tab => (
    <span className="name">
      {tab.icon && <i className={`fas ${tab.icon}`} aria-hidden="true" />}
      {tab.label}
      {tab.badge > 0 && <span className="radio-inputs__badge">{tab.badge > 99 ? '99+' : fmt.number(tab.badge)}</span>}
    </span>
  )
  if (tabs[0].to) return (
    <nav className={`radio-inputs ${className}`} aria-label={label}>
      {tabs.map(tab => <NavLink className="radio" key={tab.key} to={tab.to} end={tab.end} onClick={tab.onClick}>{inner(tab)}</NavLink>)}
    </nav>
  )
  const pick = (e, key) => {
    onChange(key)
    e.currentTarget.parentElement.scrollIntoView({ block: 'nearest', inline: 'nearest' })
  }
  return (
    <div className={`radio-inputs ${className}`} role="radiogroup" aria-label={label}>
      {tabs.map(tab => (
        <label className="radio" key={tab.key} data-tab={tab.key}>
          <input type="radio" name={name} checked={value === tab.key} disabled={disabled} onChange={e => pick(e, tab.key)} />
          {inner(tab)}
        </label>
      ))}
    </div>
  )
}

// ── Search box ────────────────────────────────────────────────────────────────
/** The one search box of the site. The placeholder is also its accessible
 *  name; the clear button only shows while there is text. */
export function SearchBox({ id, value, onChange, placeholder, className = '' }) {
  const { t } = useI18n()
  const clear = e => { onChange(''); e.currentTarget.previousElementSibling.focus() }
  return (
    <div className={`search ${className}`}>
      <i className="fas fa-search" aria-hidden="true" />
      <input id={id} type="search" placeholder={placeholder} aria-label={placeholder}
             value={value} onChange={e => onChange(e.target.value)} />
      {value && (
        <button type="button" onClick={clear} aria-label={t('common.clearSearch')}>
          <i className="fas fa-times" aria-hidden="true" />
        </button>
      )}
    </div>
  )
}

// ── Date order ────────────────────────────────────────────────────────────────
/** Newest / oldest first in one button: it names the order in force, the arrow
 *  shows its direction, and a tap reverses it. `value` is 'newest' | 'oldest'. */
export function SortToggle({ value, onChange }) {
  const { t } = useI18n()
  const oldest = value === 'oldest'
  const order = t(oldest ? 'common.sortOldest' : 'common.sortNewest')
  return (
    <button type="button" className="sort-toggle" onClick={() => onChange(oldest ? 'newest' : 'oldest')}
            title={t('common.sortLabel')} aria-label={t('common.sortToggle', { order })}>
      <i className={`fas ${oldest ? 'fa-arrow-up-short-wide' : 'fa-arrow-down-wide-short'}`} aria-hidden="true" />
      {order}
    </button>
  )
}

// ── Filter chips ──────────────────────────────────────────────────────────────
/** One row of pick-one filter pills. `options` is [{ key, label, icon?, badge? }]. */
export function Chips({ label, options, value, onChange, className = '' }) {
  return (
    <div className={`cat-chips ${className}`} role="group" aria-label={label}>
      {options.map(o => (
        <button key={o.key} type="button" className={`cat-chip${value === o.key ? ' is-on' : ''}`}
                aria-pressed={value === o.key} onClick={() => onChange(o.key)}>
          {o.icon && <i className={`fas ${o.icon}`} aria-hidden="true" />}{o.label}
          {o.badge > 0 && <span className="radio-inputs__badge">{o.badge}</span>}
        </button>
      ))}
    </div>
  )
}

// ── Shell ─────────────────────────────────────────────────────────────────────
/** Tab bar, then the toast, then whatever the page renders for the current
 *  tab. The toast sits between the two so an inline toast lands under the
 *  tabs, where the eye already is; a fixed toast does not care about order. */
export default function ModuleShell({
  tabs, tabName, label, tab, onTab,
  toast = null, assertiveToast = false,
  children,
}) {
  return (
    <>
      <TabBar name={tabName} label={label} tabs={tabs} value={tab} onChange={onTab} />
      <Toast toast={toast} assertive={assertiveToast} />
      {children}
    </>
  )
}
