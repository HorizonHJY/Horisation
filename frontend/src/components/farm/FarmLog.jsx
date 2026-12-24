import React from 'react'
import { Store } from 'lucide-react'
import CropArt from './CropArt'
import { useI18n } from '../../i18n'
import { parseTs } from '../../i18n/fmt'
import { MAX_PLOTS } from '../../lib/farm'
export default function FarmLog({ events, now }) {
  const { t, fmt } = useI18n()
  return <section><h2>{t('farm.tabs.log')}</h2>{!events.length && <p className="farm-empty">{t('farm.emptyLog')}</p>}
    <ul className="farm-log" role="list">{events.map(event => <li className="farm-row farm-activity-card" key={event.id}>
      {event.crop ? <CropArt crop={event.crop} size={84} /> : <Store size={40} aria-hidden="true" />}
      <div className="farm-row-copy"><p>{event.kind === 'market_click' ? t('farm.logMarket') : t(event.slot >= MAX_PLOTS ? 'farm.pit.logSteal' : 'farm.logSteal', { name: event.actor_display?.trim() || t('common.member'), n: event.amount, crop: t(`farm.crop.${event.crop}`), slot: event.slot + 1 })}</p>
        <time dateTime={event.created_at}>{fmt.relative((parseTs(event.created_at)?.getTime() || now) - now)}</time></div>
    </li>)}</ul>
  </section>
}
