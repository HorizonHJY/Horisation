import React, { useEffect, useState } from 'react'
import { Link } from 'react-router-dom'
import { useAuth } from '../App'
import { useI18n } from '../i18n'
import { greetingKey, chicagoHour } from '../lib/greeting'
import WeatherCard from '../components/WeatherCard'
import AnnouncementsCard from '../components/AnnouncementsCard'
import { useAnnouncements } from '../components/AnnouncementsProvider'
import DailyCard from '../components/DailyCard'
import PollCard from '../components/PollCard'
import MarketRail from '../components/MarketRail'

// The flower canvas belongs to the sign-in screens. Home is a working
// dashboard and reads better without a decorative layer behind it, so the
// relative/z-index wrappers that existed only to stack content above that
// canvas are gone too — nothing here needs a stacking context any more.
export default function Home() {
  const { user } = useAuth()
  const { t } = useI18n()
  // Announcements, poll and shelf have no height until they answer, so what is
  // under the weather shows once all have, or after 2 s if one is slow.
  const { ready } = useAnnouncements()
  const [waiting, setWaiting] = useState(user ? 2 : 1)
  const onReady = () => setWaiting(n => n - 1)
  useEffect(() => { const id = setTimeout(() => setWaiting(-1), 2000); return () => clearTimeout(id) }, [])
  const settled = waiting < 0 || (ready && waiting === 0)

  // Guests see the open pages — Memo is members-only, so it leaves the row;
  // Tarot takes its slot. Every card on the home page should lead somewhere
  // the visitor can actually open.
  const descSuffix = user ? 'descMember' : 'descGuest'
  const FEATURES = [
    { icon: 'fa-store',    color: '#27ae60', title: t('home.features.market.title'),       desc: t(`home.features.market.${descSuffix}`),       to: '/market'   },
    { icon: 'fa-comments', color: '#d97706', title: t('home.features.messageBoard.title'), desc: t(`home.features.messageBoard.${descSuffix}`), to: '/feedback' },
    { icon: 'fa-moon',     color: '#8b5fbf', title: t('home.features.tarot.title'),        desc: t(`home.features.tarot.${descSuffix}`),        to: '/tarot'    },
  ]

  // One DOM order at every width: greeting + weather, announcements and poll,
  // the shelf, today's tarot card, then quick access. The weather card keeps
  // the first screen; the shelf stays high, but the daily tarot card sits
  // directly above quick access instead of being buried below it. No `order`
  // reshuffle is needed on a phone. MarketRail keeps its own loading/empty
  // handling and renders nothing when the shelf is empty.
  return (
    <div className={`home-stack${settled ? '' : ' home-stack--waiting'}`}>
      <div className="home-weather">
        <h1 className="hero-title home-greeting">{t(greetingKey(chicagoHour()), { name: user?.display_name || t('home.friend') })}</h1>
        <WeatherCard />
      </div>

      <AnnouncementsCard />
      {user && <PollCard onReady={onReady} />}

      <MarketRail onReady={onReady} />

      {user && <DailyCard />}

      <div className="home-quick">
      <h5 style={{
        fontFamily: "'Playfair Display', serif",
        fontWeight: 700,
        fontSize: '1.3rem',
        letterSpacing: '-0.01em',
        color: 'var(--text-primary)',
        marginBottom: 16,
      }}>
        {t('home.quickAccess.title')}
      </h5>

      <div className="row g-3">
        {FEATURES.map(({ icon, color, title, desc, to }) => (
          <div key={to} className="col-12 col-sm-6 col-lg-4">
            <Link
              to={to}
              className="card card-hover h-100 text-decoration-none"
              style={{ cursor: 'pointer', background: 'var(--bg-surface)' }}
            >
              <div className="card-body p-4">
                <div className="d-flex align-items-center gap-3 mb-2">
                  <div
                    className="rounded-circle d-flex align-items-center justify-content-center"
                    style={{ width: 42, height: 42, background: color + '1a', flexShrink: 0 }}
                  >
                    <i className={`fas ${icon}`} style={{ color }} />
                  </div>
                  <div style={{
                    fontFamily: "'Playfair Display', serif",
                    fontWeight: 700,
                    fontSize: '1.1rem',
                    letterSpacing: '-0.01em',
                    color: 'var(--text-primary)',
                  }}>
                    {title}
                  </div>
                </div>
                <p className="text-muted mb-0" style={{ fontSize: '.88rem', lineHeight: 1.55 }}>
                  {desc}
                </p>
              </div>
            </Link>
          </div>
        ))}
      </div>
      </div>
    </div>
  )
}
