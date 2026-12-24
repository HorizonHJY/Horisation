import React, { useEffect, useId, useRef, useState } from 'react'
import { Loader2 } from 'lucide-react'
import { useI18n } from '../../i18n'
import { artStage, detailText, growthInfo, isWilting, plotDetails, plotLabel, plotState } from '../../lib/farm'
import CropArt from './CropArt'
import FarmEffects from './FarmEffects'

// One tile of the field, seen from above and a little in front: a top face
// (0-80) and the front face of the block (80-94). Tiles touch, and the row in
// front covers the front face of the row behind, so the plots read as one
// raised field. Art colours live with the art (as in CropArt).
const RIDGES = [13, 30, 47, 64]
const CLODS = [[18, 22, 2.2], [97, 39, 1.8], [36, 56, 2], [82, 72, 2.4], [58, 21, 1.6], [104, 60, 1.7], [12, 70, 1.9]]
function Soil({ waste = false, planted = false }) {
  if (waste) return <svg className="farm-soil" viewBox="0 0 120 94" preserveAspectRatio="none" aria-hidden="true" focusable="false">
    <rect y="78" width="120" height="16" fill="#6b4a2d" /><path d="M0 88 H120" stroke="#553a24" strokeWidth="4" />
    <rect width="120" height="80" fill="#7fb35a" /><rect width="120" height="3" fill="#9ccb72" />
    <g fill="#6fa44e"><ellipse cx="26" cy="20" rx="17" ry="6" /><ellipse cx="88" cy="34" rx="20" ry="7" /><ellipse cx="44" cy="60" rx="16" ry="5" /><ellipse cx="100" cy="66" rx="12" ry="4" /></g>
    <g fill="#fff6d0">{[[18, 44], [70, 16], [96, 52], [58, 70]].map(([x, y]) => <circle key={x} cx={x} cy={y} r="1.7" />)}</g>
    <path d="M0 78 q5 7 10 0 t10 0 t10 0 t10 0 t10 0 t10 0 t10 0 t10 0 t10 0 t10 0 t10 0 t10 0 V74 H0Z" fill="#5f9648" />
  </svg>
  return <svg className="farm-soil" viewBox="0 0 120 94" preserveAspectRatio="none" aria-hidden="true" focusable="false">
    <rect y="78" width="120" height="16" fill="#4a3220" /><path d="M0 87 H120" stroke="#3b2717" strokeWidth="5" />
    <g fill="#7b6a58"><ellipse cx="22" cy="86" rx="4" ry="2" /><ellipse cx="74" cy="89" rx="5" ry="2" /><ellipse cx="103" cy="84" rx="3" ry="1.6" /></g>
    <rect width="120" height="80" fill="#8a5f3c" />
    {RIDGES.map(y => <React.Fragment key={y}>
      <path d={`M0 ${y + 6} Q30 ${y + 3} 60 ${y + 6} T120 ${y + 6} V${y + 12} Q90 ${y + 15} 60 ${y + 12} T0 ${y + 12}Z`} fill="#6a4629" />
      <path d={`M0 ${y} Q30 ${y - 3} 60 ${y} T120 ${y} V${y + 6} Q90 ${y + 9} 60 ${y + 6} T0 ${y + 6}Z`} fill="#a67a50" />
      <path d={`M0 ${y} Q30 ${y - 3} 60 ${y} T120 ${y}`} fill="none" stroke="#c39a6c" strokeWidth="1.2" />
    </React.Fragment>)}
    <g fill="#5d3d24">{CLODS.map(([x, y, r]) => <ellipse key={x} cx={x} cy={y} rx={r} ry={r * .6} />)}</g>
    <path d="M.5 0 V80 M119.5 0 V80" stroke="#5d3d24" strokeWidth="1" opacity=".55" /><path d="M0 .6 H120" stroke="#c9a273" strokeWidth="1.2" opacity=".7" /><path d="M0 79.3 H120" stroke="#3b2717" strokeWidth="1.4" />
    {planted && <><ellipse cx="60" cy="58" rx="24" ry="7" fill="#2c1c10" opacity=".3" /><ellipse cx="60" cy="56" rx="15" ry="4.5" fill="#6a4629" /></>}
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
      <Soil planted={!!plot.crop} />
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
        <ellipse cx="88" cy="97" rx="8" ry="5" fill="#a3a295" stroke="none" />
        {/* A wooden sign with a padlock: this ground is for sale. */}
        <g stroke="none"><rect x="57" y="62" width="6" height="40" rx="1.5" fill="#7b5a38" /><rect x="34" y="36" width="52" height="30" rx="4" fill="#93693d" /><rect x="36" y="37" width="48" height="26" rx="3" fill="#d2a66f" />
          <path d="M53 49 v-3 a7 7 0 0 1 14 0 v3" fill="none" stroke="#5a4026" strokeWidth="3" /><rect x="50" y="48" width="20" height="13" rx="2.5" fill="#5a4026" /><circle cx="60" cy="54" r="2" fill="#f3d79b" /></g>
      </svg>
    </button>
  </article>
}
