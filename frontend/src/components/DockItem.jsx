import React from 'react'
import { Link } from 'react-router-dom'
import { useI18n } from '../i18n'

const fmtCount = (n) => (n > 99 ? '99+' : String(n))

/**
 * One page on the dock. Only the current one shows its name; the others are
 * an icon whose name is read out (`aria-label`, the full menu name).
 *
 * `twin`: the second picture of a page that is on both sides of the ring. It
 * can be tapped but is not announced and not in the tab order.
 */
const DockItem = React.forwardRef(function DockItem({ item, active, count = 0, twin = false, className = '', ...rest }, ref) {
  const { t } = useI18n()
  const { to, icon: Icon, label, dockLabel } = item
  const name = count > 0 ? `${t(label)}, ${t('shell.waiting', { count })}` : t(label)
  return (
    <Link
      ref={ref}
      to={to}
      draggable={false}
      className={`glass-dock__item${active ? ' is-active' : ''}${twin ? ' is-twin' : ''}${className}`}
      aria-label={twin ? undefined : name}
      aria-current={active && !twin ? 'page' : undefined}
      // keep focus out of an aria-hidden node; the tap still works
      {...(twin ? { 'aria-hidden': 'true', tabIndex: -1, onMouseDown: (e) => e.preventDefault() } : {})}
      {...rest}
    >
      <span className="glass-dock__icon">
        <Icon size={20} strokeWidth={1.75} aria-hidden="true" />
        {count > 0 && <span className="glass-dock__count" aria-hidden="true">{fmtCount(count)}</span>}
      </span>
      <span className="glass-dock__label" aria-hidden="true">{t(dockLabel || label)}</span>
    </Link>
  )
})

export default DockItem
