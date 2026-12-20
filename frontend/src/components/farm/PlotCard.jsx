import React from 'react'
import { useI18n } from '../../i18n'
import { canSteal, fmtDuration, plotState, secondsLeft } from '../../lib/farm'
import CropArt from './CropArt'

export default function PlotCard({ plot, visitor, me, now, busy, onPlant, onHarvest, onSteal, onFertilize }) {
  const { t, fmt } = useI18n()
  const state = plotState(plot, now)
  const empty = !plot.crop
  const protectedNow = plot.state === 'ripe' && secondsLeft(plot.protected_until, now) > 0
  const ready = plot.durian?.next_fruit_at || plot.ready_at
  const stage = state === 'withered_cleared' ? 'withered' : empty ? 'seed' : state === 'ripe' ? 'ripe' : state === 'withered_cleared' ? 'withered' : secondsLeft(ready, now) > secondsLeft(ready, Date.parse(plot.planted_at)) * .7 ? 'sprout' : 'growing'
  const slot = t('farm.plot', { n: plot.slot + 1 })
  return <article className={`farm-plot${plot.crop === 'durian' && plot.state === 'ripe' ? ' farm-plot--glow' : ''}`} data-slot={plot.slot}>
    <span className="farm-plot-number">{slot}</span>
    <CropArt crop={plot.crop} stage={stage} />
    <h3>{empty ? t('farm.emptyPlot') : t(`farm.crop.${plot.crop}`)}</h3>
    <span className="farm-badge">{t(`farm.state.${state}`)}</span>
    {!empty && <>
      {plot.state === 'growing' && <span className="farm-countdown">{fmtDuration(secondsLeft(ready, now))}</span>}
      {!visitor && plot.state === 'ripe' && <span>{t('farm.yield', { n: plot.yield_left })}</span>}
      {!visitor && plot.state === 'ripe' && plot.wither_at && <small>{t('farm.wither', { time: fmtDuration(secondsLeft(plot.wither_at, now)) })}</small>}
      {plot.durian && <small>{t('farm.durianCycle', { n: plot.durian.fruits_taken + 1 })}</small>}
      {protectedNow && <small className="farm-protection">{t('farm.protectedUntil', { time: fmt.time(plot.protected_until) })}</small>}
    </>}
    {visitor ? !empty && <>
      <small>{plot.stolen_by_me ? t('farm.taken') : plot.stealable ? t('farm.stealable') : !protectedNow && plot.state === 'ripe' ? t('farm.ownerProtected') : ''}</small>
      <button disabled={busy || !canSteal(plot, me)} onClick={() => onSteal(plot.slot)} aria-label={`${t('farm.steal')} · ${slot}`}>{t('farm.steal')}</button>
    </> : empty ? <button disabled={busy} onClick={() => onPlant(plot.slot)} aria-label={`${t('farm.plant')} · ${slot}`}>{t('farm.plant')}</button> : plot.state === 'ripe' ? <button disabled={busy} onClick={() => onHarvest(plot.slot)} aria-label={`${t('farm.harvest')} · ${slot}`}>{t('farm.harvest')}</button> : <button disabled={busy || state === 'checking' || !!plot.fertilizer_used || !me.items?.fertilizer} onClick={() => onFertilize(plot.slot)} aria-label={`${t('farm.fertilize')} · ${slot}`}>{t('farm.fertilize')}</button>}
  </article>
}
