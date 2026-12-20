import React, { useId, useState } from 'react'
import { useI18n } from '../../i18n'
import { canSteal, fmtDuration, plotState, secondsLeft } from '../../lib/farm'
import CropArt from './CropArt'
import FarmEffects from './FarmEffects'

export default function PlotCard({ plot, visitor, me, now, busy, onPlant, onHarvest, onSteal, onFertilize, effect, highlightSlot, visitorOwner }) {
  const { t, fmt } = useI18n()
  const [expanded, setExpanded] = useState(false)
  const detailsId = useId()
  const state = plotState(plot, now)
  const empty = !plot.crop
  const growing = !visitor && !empty && plot.state === 'growing'
  const protectedNow = plot.state === 'ripe' && secondsLeft(plot.protected_until, now) > 0
  const ready = plot.durian?.next_fruit_at || plot.ready_at
  const stage = state === 'withered_cleared' ? 'withered' : empty ? 'seed' : state === 'ripe' ? 'ripe' : secondsLeft(ready, now) > secondsLeft(ready, Date.parse(plot.planted_at)) * .7 ? 'sprout' : 'growing'
  const slot = t('farm.plot', { n: plot.slot + 1 })
  const action = visitor ? 'steal' : empty ? 'plant' : plot.state === 'ripe' ? 'harvest' : 'inspect'
  const disabled = busy || (visitor ? !canSteal(plot, me) : state === 'checking')
  const tap = () => {
    if (disabled) return
    if (visitor) onSteal(plot.slot)
    else if (empty) onPlant(plot.slot)
    else if (plot.state === 'ripe') onHarvest(plot.slot)
    else setExpanded(value => !value)
  }
  const plotEffect = effect?.slot === plot.slot && !!effect.visitor === !!visitor && (!visitor || effect.owner === visitorOwner) ? effect : null
  return <article className={`farm-plot${plot.state === 'ripe' ? ' farm-plot--glow' : ''}${highlightSlot === plot.slot ? ' farm-tutorial-target' : ''}`} data-slot={plot.slot}>
    <button className="farm-plot-tap" disabled={disabled} onClick={tap} aria-label={`${t(`farm.${action}`)} · ${slot}`} aria-describedby={`${detailsId}-name ${detailsId}-state`} aria-expanded={growing ? expanded : undefined} aria-controls={growing ? detailsId : undefined}>
      <span className="farm-plot-number">{slot}</span>
      <CropArt crop={plot.crop} stage={stage} size={150} />
      <span className="farm-plot-name" id={`${detailsId}-name`}>{empty ? t('farm.emptyPlot') : t(`farm.crop.${plot.crop}`)}</span>
      <span className="farm-plot-status" id={`${detailsId}-state`}><span className="farm-badge">{t(`farm.state.${state}`)}</span>
      {!empty && <>
        {plot.state === 'growing' && <span className="farm-countdown">{fmtDuration(secondsLeft(ready, now))}</span>}
        {!visitor && plot.state === 'ripe' && <span>{t('farm.yield', { n: plot.yield_left })}</span>}
        {!visitor && plot.state === 'ripe' && plot.wither_at && <small>{t('farm.wither', { time: fmtDuration(secondsLeft(plot.wither_at, now)) })}</small>}
        {plot.durian && <small>{t('farm.durianCycle', { n: plot.durian.fruits_taken + 1 })}</small>}
        {protectedNow && <small className="farm-protection">{t('farm.protectedUntil', { time: fmt.time(plot.protected_until) })}</small>}
      </>}
      {visitor && !empty && <small>{plot.stolen_by_me ? t('farm.taken') : plot.stealable ? t('farm.stealable') : !protectedNow && plot.state === 'ripe' ? t('farm.ownerProtected') : ''}</small>}
      </span>
      <span className="farm-plot-action">{t(`farm.${action}`)}</span>
    </button>
    {growing && expanded && <div className="farm-plot-details" id={detailsId}>
      <p className="farm-countdown">{fmtDuration(secondsLeft(ready, now))}</p>
      <button disabled={busy || state === 'checking' || !!plot.fertilizer_used || !me.items?.fertilizer} onClick={() => onFertilize(plot.slot)} aria-label={`${t('farm.fertilize')} · ${slot}`}>{t('farm.fertilize')}</button>
    </div>}
    <FarmEffects effect={plotEffect} plot />
  </article>
}
