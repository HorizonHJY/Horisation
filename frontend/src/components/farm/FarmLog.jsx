import React from 'react'
import { Sprout, Store } from 'lucide-react'
import CropArt from './CropArt'
import { cropList } from './HarvestAll'
import { useI18n } from '../../i18n'
import { parseTs } from '../../i18n/fmt'

// The server sends one event per person, day and kind, with the day's totals.
export default function FarmLog({ log, now }) {
  const { t, fmt } = useI18n()
  const events = log.events || []
  const text = ({ kind, day, amount, crops, actor_display }) => kind === 'market_click' ? t('farm.logMarket') : t(`farm.log.${kind}`, {
    who: actor_display?.trim() || t('common.member'), count: amount, crops: cropList(crops, t),
    day: day === log.today ? t('farm.log.today') : t('farm.log.on', { date: fmt.monthDay(day) }),
  })
  return <section><h2>{t('farm.tabs.log')}</h2>{!events.length && <p className="farm-empty">{t('farm.emptyLog')}</p>}
    <ul className="farm-log" role="list">{events.map(event => <li className="farm-row farm-activity-card" key={event.id}>
      {event.crops.length ? <CropArt crop={event.crops[0].crop} size={84} /> : event.kind === 'help' ? <Sprout size={40} aria-hidden="true" /> : <Store size={40} aria-hidden="true" />}
      <div className="farm-row-copy"><p>{text(event)}</p>
        <time dateTime={event.created_at}>{fmt.relative((parseTs(event.created_at)?.getTime() || now) - now)}</time></div>
    </li>)}</ul>
  </section>
}
