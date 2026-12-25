import React from 'react'
import { NavLink } from 'react-router-dom'
import { useAuth } from '../App'
import { useI18n } from '../i18n'

/* The two halves of Travel: my own trips, and the guides people published. */
export default function TravelTabs() {
  const { t } = useI18n()
  const { user } = useAuth()
  const cls = ({ isActive }) => `tp-switch__btn${isActive ? ' is-on' : ''}`
  return (
    <nav className="tp-switch tg-tabs" aria-label={t('nav.travel')}>
      <NavLink to={user ? '/travel' : '/login?next=%2Ftravel'} end className={cls}>
        <i className="fas fa-route" aria-hidden="true" />{t('travel.myPlans')}
      </NavLink>
      <NavLink to="/travel/guides" className={cls}>
        <i className="fas fa-globe" aria-hidden="true" />{t('travel.guides.tab')}
      </NavLink>
    </nav>
  )
}
