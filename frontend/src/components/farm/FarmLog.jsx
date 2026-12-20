import React from 'react'
import { useI18n } from '../../i18n'
import { parseTs } from '../../i18n/fmt'
export default function FarmLog({ events, now }) {
  const { t, fmt } = useI18n()
  return <section><h2>{t('farm.tabs.log')}</h2>{!events.length && <p className="farm-empty">{t('farm.emptyLog')}</p>}
    <ul className="farm-log" role="list">{events.map(event => <li className="farm-row" key={event.id}>
      <div className="farm-row-copy"><p>{event.kind === 'market_click' ? t('farm.logMarket') : t('farm.logSteal', { name: event.actor_display?.trim() || t('common.member'), n: event.amount, crop: t(`farm.crop.${event.crop}`), slot: event.slot + 1 })}</p>
        <time dateTime={event.created_at}>{fmt.relative((parseTs(event.created_at)?.getTime() || now) - now)}</time></div>
    </li>)}</ul>
  </section>
}
