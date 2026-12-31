import React, { useEffect, useState } from 'react'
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
  // Today's card is not waited for.
  const { ready } = useAnnouncements()
  const [waiting, setWaiting] = useState(user ? 2 : 1)
  const onReady = () => setWaiting(n => n - 1)
  useEffect(() => { const id = setTimeout(() => setWaiting(-1), 2000); return () => clearTimeout(id) }, [])
  const settled = waiting < 0 || (ready && waiting === 0)

  // One DOM order at every width: greeting + weather, today's tarot card,
  // announcements and poll, the shelf. MarketRail keeps its own loading/empty
  // handling and renders nothing when the shelf is empty.
  return (
    <div className={`home-stack${settled ? '' : ' home-stack--waiting'}`}>
      <div className="home-weather">
        <h1 className="hero-title home-greeting">{t(greetingKey(chicagoHour()), { name: user?.display_name || t('home.friend') })}</h1>
        <WeatherCard />
      </div>

      {user && <DailyCard />}
      <AnnouncementsCard />
      {user && <PollCard onReady={onReady} />}

      <MarketRail onReady={onReady} />
    </div>
  )
}
