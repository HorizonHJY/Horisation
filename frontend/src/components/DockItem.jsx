import React from 'react'
import { Link } from 'react-router-dom'
import { useI18n } from '../i18n'

export const fmtCount = (n) => (n > 99 ? '99+' : String(n))

/**
 * One place on the dock. Inside a section only the current one shows its
 * name; the others are an icon whose name is read out (`aria-label`).
 */
export default function DockItem({ item, active, count = 0 }) {
  const { t } = useI18n()
  const { to, icon: Icon, label, dockLabel } = item
  const name = count > 0 ? `${t(label)}, ${t('shell.waiting', { count })}` : t(label)
  return (
    <Link
      to={to}
      draggable={false}
      className={`glass-dock__item${active ? ' is-active' : ''}`}
      aria-label={name}
      aria-current={active ? 'page' : undefined}
    >
      <span className="glass-dock__icon">
        <Icon size={20} strokeWidth={1.75} aria-hidden="true" />
        {count > 0 && <span className="glass-dock__count" aria-hidden="true">{fmtCount(count)}</span>}
      </span>
      <span className="glass-dock__label" aria-hidden="true">{t(dockLabel || label)}</span>
    </Link>
  )
}
