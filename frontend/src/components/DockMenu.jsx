import React, { useEffect, useRef } from 'react'
import { Link } from 'react-router-dom'
import { fmtCount } from './DockItem'
import { countIn } from '../lib/navDock'
import { useI18n } from '../i18n'

/**
 * What the logo on the phone's bar raises: Home, the sections, Settings.
 * A section opens on its first page. Stays mounted so it can animate; shut,
 * it is inert.
 */
export default function DockMenu({ rows, current, counts, open, onPick }) {
  const { t } = useI18n()
  const list = useRef(null)
  useEffect(() => {
    if (open) (list.current.querySelector('[aria-current]') || list.current.querySelector('a')).focus({ preventScroll: true })
  }, [open])

  return (
    <nav id="dock-menu" ref={list} className="dock-menu" aria-label={t('shell.navigation')} {...(open ? {} : { inert: '' })}>
      <div className="dock-menu__list">
        {rows.map((row, i) => {
          const { key, to, icon: Icon, label } = row
          const count = countIn(row, counts)
          return (
            <Link
              key={key}
              to={to}
              onClick={onPick}
              draggable={false}
              className={`dock-menu__row${key === 'settings' ? ' is-apart' : ''}`}
              style={{ '--i': rows.length - 1 - i }}
              aria-current={key === current ? 'true' : undefined}
            >
              <Icon size={20} strokeWidth={1.75} aria-hidden="true" />
              <span>{t(label)}</span>
              {count > 0 && <b className="dock-menu__count" aria-label={t('shell.waiting', { count })}>{fmtCount(count)}</b>}
            </Link>
          )
        })}
      </div>
    </nav>
  )
}
