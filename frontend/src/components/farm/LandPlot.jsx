import React, { useEffect, useId, useRef, useState } from 'react'
import { Loader2, Lock } from 'lucide-react'
import { useI18n } from '../../i18n'
import { artStage, detailText, growthInfo, isWilting, plotDetails, plotLabel, plotState } from '../../lib/farm'
import CropArt from './CropArt'
import FarmEffects from './FarmEffects'

// One bed of the field. Beds fill their cell edge to edge, so neighbours join
// into one tilled field. Art colours live with the art (as in CropArt).
function Soil({ waste = false }) {
  const [edge, top, furrow, rim] = waste ? ['#5d8a48', '#86b862', '#74a653', '#a3cf80'] : ['#553a24', '#8b6240', '#6f4d2e', '#ab835b']
  return <svg className="farm-soil" viewBox="0 0 120 120" preserveAspectRatio="none" aria-hidden="true" focusable="false">
    <rect width="120" height="120" fill={edge} /><rect x="1.5" y="1.5" width="117" height="110" rx="5" fill={top} />
    {waste
      ? <g fill={furrow}><ellipse cx="30" cy="34" rx="16" ry="6" /><ellipse cx="86" cy="58" rx="19" ry="7" /><ellipse cx="42" cy="84" rx="15" ry="5" /></g>
      : <g fill="none" strokeLinecap="round">{[20, 42, 64, 86, 104].map(y => <React.Fragment key={y}><path d={`M7 ${y} Q33 ${y - 5} 60 ${y} T113 ${y}`} stroke={furrow} strokeWidth="3.2" /><path d={`M9 ${y - 3.4} Q33 ${y - 8.4} 60 ${y - 3.4} T111 ${y - 3.4}`} stroke={rim} strokeWidth="1.3" opacity=".75" /></React.Fragment>)}</g>}
  </svg>
}

// The owner's plot: soil and a crop, no visible text. Details live in the hover
// bubble (desktop) and in the plot menu (touch); the accessible name carries them.
export default function LandPlot({ plot, now, busy, pending, active, highlight, effect, bubble, onOpen }) {
  const { t } = useI18n()
  const tipId = useId()
  const state = plotState(plot, now)
  const info = growthInfo(plot, now)
  const stage = artStage(plot, now)
  const index = info?.index ?? -1
  const seen = useRef({ seq: plot.crop_seq, crop: plot.crop, index })
  const [grew, setGrew] = useState(false)
  // Only a stage really crossed while this page is open plays the growth pop.
  useEffect(() => {
    const prev = seen.current
    if (plot.crop && prev.crop === plot.crop && prev.seq === plot.crop_seq && prev.index >= 0 && index > prev.index) setGrew(true)
    seen.current = { seq: plot.crop_seq, crop: plot.crop, index }
  }, [plot.crop, plot.crop_seq, index])
  useEffect(() => {
    if (!grew) return
    const timer = setTimeout(() => setGrew(false), 700)
    return () => clearTimeout(timer)
  }, [grew])
  const plotEffect = effect?.slot === plot.slot && !effect.visitor ? effect : null
  const classes = ['farm-plot', 'farm-land', highlight && 'farm-tutorial-target', active && 'farm-land--active', grew && 'farm-land--grew',
    pending && 'farm-land--pending', plotEffect && `farm-land--fx-${plotEffect.action}`].filter(Boolean).join(' ')
  return <article className={classes} data-slot={plot.slot} data-state={state} data-stage={stage} style={{ '--farm-i': plot.slot }}>
    <button type="button" className="farm-plot-tap" aria-label={plotLabel(plot, now, t)} aria-describedby={tipId} aria-haspopup="dialog" aria-expanded={active}
      aria-disabled={busy || undefined} aria-busy={pending || undefined} onClick={() => { if (!busy) onOpen(plot.slot) }}>
      <Soil />
      <CropArt crop={plot.crop} stage={stage} ground={false} size={120} wilt={isWilting(plot, now)} mature={info?.mature} />
      {grew && <span className="farm-sparks" aria-hidden="true">{[0, 1, 2, 3, 4].map(n => <i key={n} style={{ '--n': n }} />)}</span>}
      {pending && <span className="farm-pending" aria-hidden="true"><Loader2 size={26} /></span>}
    </button>
    <div className="farm-plot-tip" role="tooltip" id={tipId}>
      {plot.crop && <strong>{t(`farm.crop.${plot.crop}`)} · {t(state === 'growing' ? `farm.stage.${info.stage}` : `farm.state.${state}`)}</strong>}
      {plotDetails(plot, now).map(line => <span key={line.key}>{detailText(line, t)}</span>)}
    </div>
    {bubble && <div className="farm-bubble" role="status">{bubble}</div>}
    <FarmEffects effect={plotEffect} plot />
  </article>
}

// Ground that has not been bought yet: weeds, and a tap leads to the shop.
export function WastePlot({ slot, busy, onOpen }) {
  const { t } = useI18n()
  return <article className="farm-plot farm-land farm-land--locked" data-locked-slot={slot}>
    <button type="button" className="farm-plot-tap" aria-label={t('farm.locked.label', { n: slot + 1 })} aria-disabled={busy || undefined} onClick={() => { if (!busy) onOpen(slot) }}>
      <Soil waste />
      <svg className="farm-crop farm-weeds" viewBox="0 0 120 120" width="120" height="120" aria-hidden="true" focusable="false" stroke="#4f7a3f">
        {[[30, 96, 1], [52, 102, .8], [74, 94, 1.1], [92, 100, .85], [44, 88, .7], [64, 84, .75]].map(([x, y, k]) => <g key={x} transform={`translate(${x} ${y}) scale(${k})`} fill="none" strokeWidth="3" strokeLinecap="round">
          <path d="M0 0 Q-6 -10 -11 -14" /><path d="M0 0 L0 -18" /><path d="M0 0 Q6 -10 11 -13" /></g>)}
        <ellipse cx="84" cy="88" rx="8" ry="5" fill="#a3a295" stroke="none" />
      </svg>
      <span className="farm-lock" aria-hidden="true"><Lock size={16} /></span>
    </button>
  </article>
}
