import React, { memo, useEffect, useId, useMemo, useRef, useState } from 'react'
import { Loader2 } from 'lucide-react'
import { useI18n } from '../../i18n'
import { detailText, fieldStage, growthInfo, isWilting, plotDetails, plotLabel, plotState } from '../../lib/farm'
import { cropField } from '../../lib/cropField'
import { art } from '../../lib/farmArt'
import { useHold } from '../../lib/useHold'
import FieldCrop from './FieldCrop'
import PlotRing from './PlotRing'
import TreeArt, { TreeGround } from './TreeArt'
import FarmEffects from './FarmEffects'

// One tile of the field in an isometric view: a diamond top and the two side faces
// of the block under it. Neighbours cover each other's side faces, so the plots read
// as one raised field. Light comes from the upper left, as in FarmScene. Owned land
// is a picture per soil level (lib/farmArt); wild land is still drawn here.
const HOLES = cropField(null, 'sprout').map(plant => [plant.x * 1.2, plant.y * .6])
// Shadows lie on the ground, thrown to the right like every shadow in the scene: a soft one from the plant, a tight dark one where it meets the soil.
// Just sown: three seeds in a hollow wherever a seedling will come up.
const Soil = memo(function Soil({ level, plants, sown }) {
  return <>
    <img className="farm-soil" src={art(`soil-${level}`)} alt="" decoding="sync" draggable={false} />
    <svg className="farm-shade" viewBox="0 0 120 60" preserveAspectRatio="none" aria-hidden="true" focusable="false" fill="#1d120a">
      {plants.map(({ n, x, y, k }) => { const cx = x * 1.2, cy = y * .6, r = k * 24
        return <g key={n}><ellipse cx={cx + r * .5} cy={cy + r * .08} rx={r} ry={r * .3} opacity=".22" /><ellipse cx={cx + r * .12} cy={cy + .3} rx={r * .46} ry={r * .17} opacity=".36" /></g> })}
      {sown && <g className="farm-seeds">{HOLES.map(([x, y]) => <g key={`${x} ${y}`} transform={`translate(${x} ${y}) scale(1.35)`}><ellipse rx="6.4" ry="2.9" opacity=".3" /><ellipse cy=".2" rx="4.6" ry="1.9" opacity=".5" />
        {[[-2.1, .1, -18], [.5, -.6, 24], [2.2, .7, -8]].map(([cx, cy, a]) => <g key={cx} transform={`translate(${cx} ${cy}) rotate(${a})`}><ellipse rx="1.35" ry=".85" fill="#c08a45" /><ellipse cx="-.3" cy="-.25" rx=".7" ry=".3" fill="#efcf94" /></g>)}</g>)}</g>}
    </svg>
  </>
})
const BLADE = 'M0 0 q-2 -3 -4 -4 M0 0 v-5.5 M0 0 q2 -3 4 -3.5'
const EDGE = [[5, 49.5], [15, 54.5], [27, 60.5], [38, 66], [50, 72], [62, 76], [73, 70.5], [84, 65], [96, 59], [107, 53.5], [116, 49]]
const WildSoil = () => <svg className="farm-soil" viewBox="0 0 120 76" preserveAspectRatio="none" aria-hidden="true" focusable="false">
  <path d="M0 44 L60 75 L120 44 L127 49 L66 82 L-1 49Z" fill="#17300f" opacity=".3" />
  <path d="M0 30 L60 60 V76 L0 46Z" fill="#8a6340" /><path d="M120 30 L60 60 V76 L120 46Z" fill="#5f4229" />
  <path d="M0 40 L60 70 L120 40 V46 L60 76 L0 46Z" fill="#4b3320" opacity=".55" />
  <g fill="#b7a489"><ellipse cx="14" cy="43" rx="2.6" ry="1.5" transform="rotate(26 14 43)" /><ellipse cx="37" cy="58.5" rx="3" ry="1.7" transform="rotate(26 37 58.5)" /><ellipse cx="50" cy="60" rx="1.8" ry="1" /></g><g fill="#80705c"><ellipse cx="78" cy="59" rx="2.8" ry="1.6" transform="rotate(-26 78 59)" /><ellipse cx="103" cy="43" rx="2.2" ry="1.3" transform="rotate(-26 103 43)" /></g>
  <g transform="matrix(.6 -.3 .6 .3 0 30)">
    <rect width="100" height="100" fill="#8cc268" />
    <g fill="#a5d580" opacity=".75"><ellipse cx="22" cy="24" rx="19" ry="12" /><ellipse cx="70" cy="16" rx="15" ry="8" /><ellipse cx="56" cy="60" rx="17" ry="11" /></g><g fill="#6ea653" opacity=".8"><ellipse cx="82" cy="42" rx="14" ry="10" /><ellipse cx="26" cy="78" rx="18" ry="10" /><ellipse cx="80" cy="84" rx="14" ry="8" /></g>
  </g>
  <path d="M0 30 L60 60 L120 30 V34 l-6 5 -4 -1 -7 6 -5 -1 -7 5 -4 -1 -7 6 -6 0 -7 5 -7 6 -6 -6 -7 -2 -6 -6 -7 -1 -6 -6 -7 -1 -7 -5 -4 1 -6 -6 -4 1 L0 34Z" fill="#6a9f50" /><path d="M0 30 L60 60 L60 65 l-6 -5 -7 -2 -6 -6 -7 -1 -6 -6 -7 -1 -7 -5 -4 1 -6 -6 -4 1Z" fill="#7db45f" />
  <g>{[[30, 31], [68, 13], [92, 31], [50, 45]].map(([x, y]) => <g key={x}><ellipse cx={x} cy={y} rx="2.6" ry="1.9" fill="#fffaf0" /><circle cx={x} cy={y} r=".9" fill="#f2b632" /></g>)}</g>
  <path d="M0 30 L60 60 L120 30" fill="none" stroke="#5d8f48" strokeWidth="1.4" opacity=".75" /><path d="M0 30 L60 0 L120 30" fill="none" stroke="#c4e59c" strokeWidth="1.3" opacity=".7" />
  <g fill="none" stroke="#5b9c48" strokeWidth="1.5" strokeLinecap="round">{EDGE.map(([x, y], n) => <path key={x} transform={`translate(${x} ${y}) scale(${n % 3 === 1 ? 1.25 : .9})`} d={BLADE} />)}</g>
</svg>
const STAR = 'M0 -7 Q1.2 -1.2 7 0 Q1.2 1.2 0 7 Q-1.2 1.2 -7 0 Q-1.2 -1.2 0 -7Z'
const Glints = () => <svg className="farm-glints" viewBox="0 0 120 120" aria-hidden="true" focusable="false">
  {[[28, 44, .9], [93, 32, .7]].map(([x, y, k], n) => <g key={x} transform={`translate(${x} ${y}) scale(${k})`}><path d={STAR} fill="#fff6c9" stroke="#f0b93a" strokeWidth="1" style={{ '--n': n }} /></g>)}
</svg>

// A plot: soil and a crop, no visible text. Details live in the hover bubble
// (desktop) and in the plot menu (touch); the accessible name carries them. On a
// friend's farm there is no menu: a tap opens that same bubble (`peek`).
// Where a pit's bubble opens: pits stand at the field's upper corner, left on a phone and right on a desktop.
const PIT_POS = { '--f3': .1, '--f4': .9 }
const pitClass = pit => pit == null ? null : `farm-land--pit farm-land--pit${pit}`

export default function LandPlot({ plot, now, busy, visitor, peek, pending, active, highlight, effect, onOpen, onPlantAll, pos, pit }) {
  const { t } = useI18n()
  const tipId = useId()
  const state = plotState(plot, now)
  const info = growthInfo(plot, now)
  const stage = fieldStage(plot, now)
  const level = plot.soil || 0
  // Steps a crop goes through on the plot: seeds, then each growth stage.
  const index = !plot.crop ? -1 : stage === 'sown' ? 0 : (info?.index ?? 0) + 1
  const plants = useMemo(() => cropField(plot.crop, stage), [plot.crop, stage])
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
  // A long press on empty field sows all of it.
  const press = useHold(() => { if (!busy) onOpen(plot.slot) }, busy || plot.crop || pit != null ? null : onPlantAll)
  const plotEffect = effect && (effect.slot === plot.slot || effect.slots?.includes(plot.slot)) ? effect : null
  if (pit != null) pos = PIT_POS
  const classes = ['farm-plot', 'farm-land', pitClass(pit), highlight && 'farm-tutorial-target', active && 'farm-land--active', peek && 'farm-land--peek', grew && 'farm-land--grew',
    pending && 'farm-land--pending', plotEffect && `farm-land--fx-${plotEffect.action}`].filter(Boolean).join(' ')
  return <article className={classes} data-slot={plot.slot} data-state={state} data-stage={stage} data-soil={pit == null ? level : undefined} style={{ '--farm-i': plot.slot, ...pos }}>
    <button type="button" className="farm-plot-tap" aria-label={plotLabel(plot, now, t)} aria-describedby={tipId} aria-haspopup={visitor ? undefined : 'dialog'} aria-expanded={visitor ? peek : active}
      aria-disabled={busy || undefined} aria-busy={pending || undefined} {...press}>
      <span className="farm-hit" />
      {pit != null ? <>
        {/* A tree stands on the lawn: no soil tile, and its crown can be tapped as well as its foot. */}
        {plot.crop && (stage === 'growing' || stage === 'ripe') && <span className={`farm-hit farm-hit--tree${stage === 'ripe' || info?.mature ? '' : ' farm-hit--young'}`} />}
        <TreeGround empty={!plot.crop} shade={!plot.crop ? 0 : stage === 'ripe' || info?.mature ? 1 : stage === 'growing' ? .7 : stage === 'sprout' ? .34 : .2} />
        {plot.crop && <TreeArt crop={plot.crop} stage={stage} mature={info?.mature} wilt={isWilting(plot, now)} />}
      </> : <>
        <Soil level={level} plants={plants} sown={stage === 'sown'} />
        <FieldCrop crop={plot.crop} stage={stage} plants={plants} wilt={isWilting(plot, now)} mature={info?.mature} />
        {state === 'ripe' && <Glints />}
      </>}
      <PlotRing />
      {grew && <span className="farm-sparks" aria-hidden="true">{[0, 1, 2, 3, 4].map(n => <i key={n} style={{ '--n': n }} />)}</span>}
      {pending && <span className="farm-pending" aria-hidden="true"><Loader2 size={26} /></span>}
    </button>
    <div className="farm-plot-tip" role="tooltip" id={tipId}>
      {plot.crop && <strong>{t(`farm.crop.${plot.crop}`)} · {t(state === 'growing' ? `farm.stage.${info.stage}` : `farm.state.${state}`)}</strong>}
      {plotDetails(plot, now, visitor).map(line => <span key={line.key}>{detailText(line, t)}</span>)}
      {level > 0 && <span>{t(`farm.soil.${level}`)}</span>}
    </div>
    <FarmEffects effect={plotEffect} plot />
  </article>
}

// Land that is not open yet. Its owner can press it; for a visitor it is a picture.
function ClosedLand({ className, label, busy, onPress, children, ...rest }) {
  return <article className={`farm-plot farm-land farm-land--locked${className ? ` ${className}` : ''}`} {...rest}>
    {onPress ? <button type="button" className="farm-plot-tap" aria-label={label} aria-disabled={busy || undefined} onClick={() => { if (!busy) onPress() }}>
      <span className="farm-hit" />{children}<PlotRing />
    </button> : <div className="farm-plot-tap" role="img" aria-label={label}>{children}</div>}
  </article>
}

// A tree's place the owner's level has not opened yet: a bed in the lawn with the level on its sign.
export function LockedPit({ pit, info, busy, onOpen }) {
  const { t } = useI18n()
  return <ClosedLand className={pitClass(pit)} data-locked-pit={info.slot} style={PIT_POS} label={t('farm.pit.locked', { level: info.level })} busy={busy} onPress={onOpen && (() => onOpen(info))}>
    <TreeGround level={info.level} />
  </ClosedLand>
}

// Ground that has not been bought yet: weeds, and a tap leads to the shop.
export function WastePlot({ slot, busy, onOpen, pos }) {
  const { t } = useI18n()
  return <ClosedLand data-locked-slot={slot} style={pos} label={t(onOpen ? 'farm.locked.label' : 'farm.locked.visitor', { n: slot + 1 })} busy={busy} onPress={onOpen && (() => onOpen(slot))}>
    <WildSoil />
    <svg className="farm-weeds" viewBox="0 0 120 120" width="120" height="120" aria-hidden="true" focusable="false" stroke="#4f7a3f">
      {[[30, 100, .8], [84, 104, .7], [74, 92, .8], [96, 98, .7], [44, 90, .6]].map(([x, y, k]) => <g key={x} transform={`translate(${x} ${y}) scale(${k})`} fill="none" strokeWidth="3" strokeLinecap="round">
        <path d="M0 0 Q-6 -10 -11 -14" /><path d="M0 0 L0 -18" /><path d="M0 0 Q6 -10 11 -13" /></g>)}
      <ellipse cx="40" cy="108" rx="7" ry="4" fill="#a3a295" stroke="none" />
      {/* A wooden sign with a padlock: this ground is for sale. */}
      <g stroke="none" transform="translate(60 100) scale(.7) translate(-60 -100)"><rect x="57" y="62" width="6" height="40" rx="1.5" fill="#7b5a38" /><rect x="34" y="36" width="52" height="30" rx="4" fill="#93693d" /><rect x="36" y="37" width="48" height="26" rx="3" fill="#d2a66f" />
        <path d="M53 49 v-3 a7 7 0 0 1 14 0 v3" fill="none" stroke="#5a4026" strokeWidth="3" /><rect x="50" y="48" width="20" height="13" rx="2.5" fill="#5a4026" /><circle cx="60" cy="54" r="2" fill="#f3d79b" /></g>
    </svg>
  </ClosedLand>
}
