import React from 'react'
import { Link } from 'react-router-dom'
import { ChevronRight } from 'lucide-react'
import { useAuth } from '../App'
import PageShell from '../components/PageShell'
import { useI18n } from '../i18n'
import { navAllowed } from '../lib/navDock'
import { NAV_ITEMS, pageIcon } from '../nav'
import './FunGroup.css'

/** /fun/tests, /fun/games, /fun/party: one group of the map (nav.js) as
 *  picture cards. A page added to the group shows up here by itself. */
export default function FunGroup({ group: key }) {
  const { user } = useAuth()
  const { t } = useI18n()
  const group = NAV_ITEMS.find(i => i.key === key)
  return (
    <PageShell title={t(group.label)} icon={pageIcon(group.to)}>
      <div className="fun-cards">
        {group.items.filter(i => navAllowed(i, user)).map(({ to, icon: Icon, label, card }) => (
          <Link key={to} to={to} className="fun-card">
            <img src={`/fun/${card}.webp?v=2`} width="960" height="576" alt="" />
            <span className="fun-card__text">
              <span className="fun-card__name">
                <Icon size={20} strokeWidth={1.75} aria-hidden="true" />
                <span>{t(label)}</span>
                <ChevronRight size={16} strokeWidth={2} aria-hidden="true" />
              </span>
              <span className="fun-card__line">{t(`nav.card.${card}`)}</span>
            </span>
          </Link>
        ))}
      </div>
    </PageShell>
  )
}
