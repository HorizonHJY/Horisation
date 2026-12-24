import React, { useId } from 'react'
import { useI18n } from '../../i18n'
import { artStage, canSteal, fmtDuration, growthInfo, isWilting, plotState, secondsLeft } from '../../lib/farm'
import CropArt from './CropArt'
import FarmEffects from './FarmEffects'

// A friend's plot: labelled, and one tap steals. The owner's own land is LandPlot.
export default function PlotCard({ plot, me, now, busy, onSteal, effect, visitorOwner }) {
  const { t, fmt } = useI18n()
  const detailsId = useId()
  const state = plotState(plot, now)
  const empty = !plot.crop
  const protectedNow = plot.state === 'ripe' && secondsLeft(plot.protected_until, now) > 0
  const ready = plot.durian?.next_fruit_at || plot.ready_at
  const slot = t('farm.plot', { n: plot.slot + 1 })
  const disabled = busy || !canSteal(plot, me)
  const plotEffect = effect?.slot === plot.slot && effect.visitor && effect.owner === visitorOwner ? effect : null
  return <article className={`farm-plot${plot.state === 'ripe' ? ' farm-plot--glow' : ''}`} data-slot={plot.slot}>
    <button className="farm-plot-tap" disabled={disabled} onClick={() => { if (!disabled) onSteal(plot.slot) }} aria-label={`${t('farm.steal')} · ${slot}`} aria-describedby={`${detailsId}-name ${detailsId}-state`}>
      <span className="farm-plot-number">{slot}</span>
      <CropArt crop={plot.crop} stage={artStage(plot, now)} size={150} wilt={isWilting(plot, now)} mature={growthInfo(plot, now)?.mature} />
      <span className="farm-plot-name" id={`${detailsId}-name`}>{empty ? t('farm.emptyPlot') : t(`farm.crop.${plot.crop}`)}</span>
      <span className="farm-plot-status" id={`${detailsId}-state`}><span className="farm-badge">{t(`farm.state.${state}`)}</span>
        {!empty && <>
          {plot.state === 'growing' && <span className="farm-countdown">{fmtDuration(secondsLeft(ready, now))}</span>}
          {plot.durian && <small>{t('farm.durianCycle', { n: plot.durian.fruits_taken + 1 })}</small>}
          {protectedNow && <small className="farm-protection">{t('farm.protectedUntil', { time: fmt.time(plot.protected_until) })}</small>}
          <small>{plot.stolen_by_me ? t('farm.taken') : plot.stealable ? t('farm.stealable') : !protectedNow && plot.state === 'ripe' ? t('farm.ownerProtected') : ''}</small>
        </>}
      </span>
      <span className="farm-plot-action">{t('farm.steal')}</span>
    </button>
    <FarmEffects effect={plotEffect} plot />
  </article>
}
