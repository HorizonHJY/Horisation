import React from 'react'
import { Link } from 'react-router-dom'
import { useAuth } from '../App'
import { useI18n } from '../i18n'
import WeatherCard from '../components/WeatherCard'
import AnnouncementsCard from '../components/AnnouncementsCard'
import DailyCard from '../components/DailyCard'
import PollCard from '../components/PollCard'
import MarketRail from '../components/MarketRail'

// The three open destinations. They used to be feature cards with icons and
// an italic one-line pitch each, which pushed the shelf photos off the first
// screen for no information gain — a visitor who reads "Market" does not need
// "Browse second-hand listings" to know where the link goes. Plain links keep
// them reachable in one row above the shelf.
const QUICK_LINKS = [
  { to: '/market',   key: 'home.links.market'       },
  { to: '/feedback', key: 'home.links.messageBoard' },
  { to: '/tarot',    key: 'home.links.tarot'        },
]

// The flower canvas belongs to the sign-in screens. Home is a working
// dashboard and reads better without a decorative layer behind it, so the
// relative/z-index wrappers that existed only to stack content above that
// canvas are gone too — nothing here needs a stacking context any more.
export default function Home() {
  const { user } = useAuth()
  const { t } = useI18n()

  // One DOM order at every width: greeting line, shortcut links, the shelf
  // photos, then the member cards. The links live here rather than inside
  // MarketRail because the rail returns null when it has nothing to show and
  // the shortcuts must survive that.
  return (
    <div className="home-stack">
      <WeatherCard name={user?.display_name || t('home.friend')} />

      <nav className="home-links" aria-label={t('home.links.aria')}>
        {QUICK_LINKS.map(({ to, key }, i) => (
          <React.Fragment key={to}>
            {i > 0 && <span className="home-links__dot" aria-hidden="true">·</span>}
            <Link to={to}>{t(key)}</Link>
          </React.Fragment>
        ))}
      </nav>

      <MarketRail />

      <AnnouncementsCard />

      {user && <DailyCard />}

      {user && <PollCard />}
    </div>
  )
}
