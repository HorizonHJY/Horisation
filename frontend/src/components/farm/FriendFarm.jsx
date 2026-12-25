import React, { useEffect, useState } from 'react'
import { ArrowLeft } from 'lucide-react'
import { useI18n } from '../../i18n'
import { canSteal, fieldPlots, MAX_PLOTS } from '../../lib/farm'
import FarmScene from './FarmScene'
import { StealAll, stealBlock } from './HarvestAll'
import PlotGrid from './PlotGrid'

// A friend's farm: the same scene, land and bar as your own, with one button that
// steals everything the server allows. Nothing on the land says what can be taken.
export default function FriendFarm({ farm, me, busy, now, result, onBack, onStealAll, onSell }) {
  const { t } = useI18n()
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
  const thief = { ...me, steals_today: farm.steals_today, steal_cap: farm.steal_cap }
  const ready = farm.plots.some(plot => canSteal(plot, thief)), block = stealBlock(thief, ready)
  // The pits stand in the same two places on every farm; which are open comes from the friend's plots.
  const pits = me.tree_pits || []
  return <section>
    <div className="farm-visit-head">
      <button type="button" disabled={busy} onClick={onBack}><ArrowLeft size={18} aria-hidden="true" />{t('farm.backFriends')}</button>
      <div>
        <h2>{t('farm.friendTitle', { name: farm.owner.display_name?.trim() || t('common.member') })}</h2>
        <p id="farm-steal-note" className="farm-hint">{t('farm.stealsToday', { n: farm.steals_today, cap: farm.steal_cap })}{block && ` · ${t(`errors.${block}`, { cap: farm.steal_cap })}`}</p>
      </div>
    </div>
    <FarmScene now={now} orchard={pits.length > 0}>
      <PlotGrid visitor plots={farm.plots} now={now} busy={busy} pits={pits} locked={Math.max(0, MAX_PLOTS - fieldPlots(farm.plots).length)}
        peekSlot={peek} onOpen={slot => setPeek(prev => prev === slot ? null : slot)} />
    </FarmScene>
    <div className="farm-bar farm-bar--visit">
      <StealAll ready={ready} block={block} cap={farm.steal_cap} note="farm-steal-note" busy={busy} result={result} onSteal={onStealAll} onSell={onSell} />
    </div>
  </section>
}
