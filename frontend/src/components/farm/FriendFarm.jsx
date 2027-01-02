import React, { useEffect, useState } from 'react'
import { useI18n } from '../../i18n'
import { canSteal, fieldPlots, MAX_PLOTS } from '../../lib/farm'
import { usePageBack } from '../BackButton'
import { stealBlock } from './HarvestAll'
import PlotGrid from './PlotGrid'

/* What a friend's farm has in place of your own, in the same scene: who it belongs
   to, and land where a tap only tells. Two buttons under it steal and help as far as
   the server allows, and nothing on the land says what can be taken. */

/** Is there anything to take here, and if not, why; and is there a plot to help. */
export function visitState(farm, me) {
  const thief = { ...me, steals_today: farm.steals_today, steal_cap: farm.steal_cap }
  const ready = farm.plots.some(plot => canSteal(plot, thief))
  return { ready, block: stealBlock(thief, ready), helpable: farm.plots.some(plot => plot.helpable) }
}

/** `farm` is null while it loads; `name` is my remark for the friend, if I wrote one. */
export function FriendHead({ farm, name, block, onHome }) {
  const { t } = useI18n()
  usePageBack(onHome, 'farm.tabs.my')
  return <div className="farm-visit-head" aria-live="polite">{farm && <>
    <h2>{t('farm.friendTitle', { name: name || farm.owner.display_name?.trim() || t('common.member') })}</h2>
    <p id="farm-steal-note" className="farm-hint">{t('farm.stealsToday', { n: farm.steals_today, cap: farm.steal_cap })}{block && ` · ${t(`errors.${block}`, { cap: farm.steal_cap })}`}</p>
  </>}</div>
}

export function FriendPlots({ farm, pits, now, busy, effect }) {
  const [peek, setPeek] = useState(null)
  // An opened bubble closes on a tap anywhere else, or on Escape.
  useEffect(() => {
    if (peek == null) return
    const away = event => { if (!event.target.closest?.('.farm-land .farm-plot-tap')) setPeek(null) }
    const escape = event => { if (event.key === 'Escape') setPeek(null) }
    document.addEventListener('pointerdown', away)
    document.addEventListener('keydown', escape)
    return () => { document.removeEventListener('pointerdown', away); document.removeEventListener('keydown', escape) }
  }, [peek])
  // The pits stand in the same two places on every farm; which are open comes from the friend's plots.
  return <PlotGrid visitor plots={farm.plots} now={now} busy={busy} effect={effect} pits={pits} locked={Math.max(0, MAX_PLOTS - fieldPlots(farm.plots).length)}
    peekSlot={peek} onOpen={slot => setPeek(prev => prev === slot ? null : slot)} />
}
