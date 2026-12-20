import React from 'react'
import { useI18n } from '../../i18n'
import PlotGrid from './PlotGrid'
export default function FriendFarm({ farm, me, busy, now, onBack, onSteal, effect }) {
  const { t } = useI18n()
  return <section><button className="farm-back" disabled={busy} onClick={onBack}>{t('farm.backFriends')}</button>
    <h2>{t('farm.friendTitle', { name: farm.owner.display_name?.trim() || t('common.member') })}</h2>
    <p>{t('farm.stealsToday', { n: farm.steals_today, cap: farm.steal_cap })}</p>
    <PlotGrid visitorOwner={farm.owner.username} effect={effect} plots={farm.plots} visitor me={{ ...me, steals_today: farm.steals_today, steal_cap: farm.steal_cap }} busy={busy} now={now} onSteal={onSteal} />
  </section>
}
