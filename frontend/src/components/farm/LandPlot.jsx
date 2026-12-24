import React, { useEffect, useId, useRef, useState } from 'react'
import { Loader2 } from 'lucide-react'
import { useI18n } from '../../i18n'
import { artStage, detailText, growthInfo, isWilting, plotDetails, plotLabel, plotState } from '../../lib/farm'
import CropArt from './CropArt'
import FarmEffects from './FarmEffects'

// One tile of the field in an isometric view: a diamond top (0-60) and the two
// side faces of the block (to 76). Neighbours cover each other's side faces,
// so the plots read as one raised field. Art colours live with the art.
const TOP = 'M60 0 L120 30 L60 60 L0 30Z'
const FURROWS = [.2, .4, .6, .8].map(t => { const x = 60 * t, y = 30 + 30 * t; return [x + 9, y - 4.5, x + 51, y - 25.5] })
const CLODS = [[30, 27, 2.4], [52, 13, 1.8], [74, 44, 2.2], [93, 31, 2], [44, 41, 1.7], [66, 24, 1.5], [83, 20, 1.6], [58, 50, 1.9]]
function Soil({ waste = false, planted = false }) {
  const c = waste ? { left: '#7a5533', right: '#5e3f25', top: '#86bb62', rim: '#a9d684' } : { left: '#6e4a2c', right: '#523520', top: '#8d5f3b', rim: '#b98a5e' }
  return <svg className="farm-soil" viewBox="0 0 120 76" preserveAspectRatio="none" aria-hidden="true" focusable="false">
    <path d="M0 30 L60 60 V76 L0 46Z" fill={c.left} /><path d="M120 30 L60 60 V76 L120 46Z" fill={c.right} />
    <path d="M0 38 L60 68 L120 38" fill="none" stroke="#000" strokeWidth="1.2" opacity=".16" />
    <path d={TOP} fill={c.top} />
    {waste ? <>
      <path d="M0 30 L60 60 L120 30 V35 L60 65 L0 35Z" fill="#5f9648" />
      <g fill="#74a955"><ellipse cx="42" cy="26" rx="15" ry="5" /><ellipse cx="80" cy="36" rx="17" ry="5.5" /><ellipse cx="62" cy="14" rx="10" ry="3.4" /></g>
      <g fill="#fff3c4">{[[30, 33], [70, 20], [92, 30], [56, 46]].map(([x, y]) => <circle key={x} cx={x} cy={y} r="1.6" />)}</g>
    </> : <>
      {/* Soft tilled rows running into the distance, each a trough, a mound and crumbs of light. */}
      <g fill="none" strokeLinecap="round">
        {FURROWS.map(([x1, y1, x2, y2]) => <React.Fragment key={x1}>
          <path d={`M${x1} ${y1 + 2.2} L${x2} ${y2 + 2.2}`} stroke="#603f25" strokeWidth="6.5" />
          <path d={`M${x1} ${y1} L${x2} ${y2}`} stroke="#a57650" strokeWidth="4.6" />
          <path d={`M${x1 + 2} ${y1 - 2} L${x2 - 2} ${y2 - 1}`} stroke="#c69a6c" strokeWidth="1.5" strokeDasharray="3.5 6" />
        </React.Fragment>)}
      </g>
      <g fill="#5a3a22">{CLODS.map(([x, y, r]) => <ellipse key={x} cx={x} cy={y} rx={r} ry={r * .6} />)}</g>
      <g fill="#c69a6c">{CLODS.map(([x, y, r]) => <ellipse key={x} cx={x - .6} cy={y - .7} rx={r * .45} ry={r * .25} />)}</g>
      <path d="M0 30 L60 60 L120 30" fill="none" stroke="#3f2917" strokeWidth="1.3" opacity=".7" />
    </>}
    <path d="M0 30 L60 0 L120 30" fill="none" stroke={c.rim} strokeWidth="1.3" opacity=".8" />
    {planted && <><ellipse cx="64" cy="37.5" rx="22" ry="7" fill="#2c1c10" opacity=".28" /><ellipse cx="60" cy="35" rx="16" ry="5.5" fill="#7a5131" /></>}
    <path className="farm-soil-ring" d="M60 2.5 L115 30 L60 57.5 L5 30Z" fill="none" strokeWidth="3.5" strokeLinejoin="round" />
  </svg>
}
// Soil pushed up in front of the stem, so a crop grows out of the ground instead of resting on it.
const Lip = () => <svg className="farm-lip" viewBox="0 0 120 76" preserveAspectRatio="none" aria-hidden="true" focusable="false">
  <path d="M43 35 Q60 47 77 35 Q60 39.5 43 35Z" fill="#9c6f47" /><path d="M47 38.5 Q60 44 73 38.5" fill="none" stroke="#c69a6c" strokeWidth="1.1" strokeLinecap="round" opacity=".8" />
</svg>
const STAR = 'M0 -7 Q1.2 -1.2 7 0 Q1.2 1.2 0 7 Q-1.2 1.2 -7 0 Q-1.2 -1.2 0 -7Z'
const Glints = () => <svg className="farm-glints" viewBox="0 0 120 120" aria-hidden="true" focusable="false">
  {[[28, 44, 1], [93, 30, .8], [88, 72, .6]].map(([x, y, k], n) => <g key={x} transform={`translate(${x} ${y}) scale(${k})`}><path d={STAR} fill="#fff6c9" stroke="#f0b93a" strokeWidth="1" style={{ '--n': n }} /></g>)}
</svg>

// The owner's plot: soil and a crop, no visible text. Details live in the hover
// bubble (desktop) and in the plot menu (touch); the accessible name carries them.
export default function LandPlot({ plot, now, busy, pending, active, highlight, effect, bubble, onOpen, pos }) {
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
    pending && 'farm-land--pending', bubble && 'farm-land--says', plotEffect && `farm-land--fx-${plotEffect.action}`].filter(Boolean).join(' ')
  return <article className={classes} data-slot={plot.slot} data-state={state} data-stage={stage} style={{ '--farm-i': plot.slot, ...pos }}>
    <button type="button" className="farm-plot-tap" aria-label={plotLabel(plot, now, t)} aria-describedby={tipId} aria-haspopup="dialog" aria-expanded={active}
      aria-disabled={busy || undefined} aria-busy={pending || undefined} onClick={() => { if (!busy) onOpen(plot.slot) }}>
      <span className="farm-hit" />
      <Soil planted={!!plot.crop} />
      <CropArt crop={plot.crop} stage={stage} ground={false} size={120} wilt={isWilting(plot, now)} mature={info?.mature} />
      {plot.crop && <Lip />}
      {state === 'ripe' && <Glints />}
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
export function WastePlot({ slot, busy, onOpen, pos }) {
  const { t } = useI18n()
  return <article className="farm-plot farm-land farm-land--locked" data-locked-slot={slot} style={pos}>
    <button type="button" className="farm-plot-tap" aria-label={t('farm.locked.label', { n: slot + 1 })} aria-disabled={busy || undefined} onClick={() => { if (!busy) onOpen(slot) }}>
      <span className="farm-hit" />
      <Soil waste />
      <svg className="farm-crop farm-weeds" viewBox="0 0 120 120" width="120" height="120" aria-hidden="true" focusable="false" stroke="#4f7a3f">
        {[[30, 100, .8], [84, 104, .7], [74, 92, .8], [96, 98, .7], [44, 90, .6]].map(([x, y, k]) => <g key={x} transform={`translate(${x} ${y}) scale(${k})`} fill="none" strokeWidth="3" strokeLinecap="round">
          <path d="M0 0 Q-6 -10 -11 -14" /><path d="M0 0 L0 -18" /><path d="M0 0 Q6 -10 11 -13" /></g>)}
        <ellipse cx="40" cy="108" rx="7" ry="4" fill="#a3a295" stroke="none" />
        {/* A wooden sign with a padlock: this ground is for sale. */}
        <g stroke="none" transform="translate(60 100) scale(.7) translate(-60 -100)"><rect x="57" y="62" width="6" height="40" rx="1.5" fill="#7b5a38" /><rect x="34" y="36" width="52" height="30" rx="4" fill="#93693d" /><rect x="36" y="37" width="48" height="26" rx="3" fill="#d2a66f" />
          <path d="M53 49 v-3 a7 7 0 0 1 14 0 v3" fill="none" stroke="#5a4026" strokeWidth="3" /><rect x="50" y="48" width="20" height="13" rx="2.5" fill="#5a4026" /><circle cx="60" cy="54" r="2" fill="#f3d79b" /></g>
      </svg>
    </button>
  </article>
}
