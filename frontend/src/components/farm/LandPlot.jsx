import React, { memo, useEffect, useId, useMemo, useRef, useState } from 'react'
import { Loader2 } from 'lucide-react'
import { useI18n } from '../../i18n'
import { detailText, fieldStage, growthInfo, isWilting, plotDetails, plotLabel, plotState } from '../../lib/farm'
import { cropField } from '../../lib/cropField'
import { art } from '../../lib/farmArt'
import { useHold } from '../../lib/useHold'
import FieldCrop, { Tree } from './FieldCrop'
import PlotRing from './PlotRing'
import FarmEffects from './FarmEffects'

// One tile of the field in an isometric view: a diamond top and the two side faces
// of the block under it. Neighbours cover each other's side faces, so the plots read
// as one raised field. Light comes from the upper left, as in FarmScene.
const Picture = ({ className, name }) => <img className={className} src={art(name)} alt="" decoding="sync" draggable={false} />
// Shadows lie on the ground, thrown to the right like every shadow in the scene.
const Shade = ({ children }) => <svg className="farm-shade" viewBox="0 0 120 60" preserveAspectRatio="none" aria-hidden="true" focusable="false" fill="#1d120a">{children}</svg>
// A plant throws a soft shadow, and a tight dark one where it meets the soil.
const Soil = memo(function Soil({ level, plants, sown }) {
  return <>
    <Picture className="farm-soil" name={`soil-${level}`} />
    {sown && <Picture className="farm-soil farm-seeds" name="sown" />}
    <Shade>{plants.map(({ n, x, y, k }) => { const cx = x * 1.2, cy = y * .6, r = k * 24
      return <g key={n}><ellipse cx={cx + r * .5} cy={cy + r * .08} rx={r} ry={r * .3} opacity=".22" /><ellipse cx={cx + r * .12} cy={cy + .3} rx={r * .46} ry={r * .17} opacity=".36" /></g> })}</Shade>
  </>
})
// The earth a fruit tree stands in, with the tree's shadow (`shade`: 0 to 1, by the size of its crown).
const Pit = memo(({ planted = false, shade = 0 }) => <>
  <Picture className="farm-soil farm-pit" name={planted ? 'pit-planted' : 'pit-empty'} />
  {planted && <Shade><ellipse cx={60 + 11 * shade} cy="31.6" rx={40 * shade} ry={10 * shade} opacity=".3" /></Shade>}
</>)
// A wooden sign with a padlock. A pit's has room beside it for the level that opens it.
const Sign = ({ name, level }) => <svg className="farm-sign" viewBox="0 0 240 182" aria-hidden="true" focusable="false">
  <image href={art(name)} width="240" height="182" />
  {level && <text x="160" y="92" textAnchor="middle" fontSize="76" fontWeight="800" fill="#4a2c12">{level}</text>}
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
        <Pit planted={!!plot.crop} shade={stage === 'ripe' || info?.mature ? 1 : stage === 'growing' ? .7 : stage === 'sprout' ? .34 : .2} />
        {plot.crop && <Tree crop={plot.crop} stage={stage} mature={info?.mature} wilt={isWilting(plot, now)} />}
      </> : <>
        <Soil level={level} plants={plants} sown={stage === 'sown'} />
        <FieldCrop crop={plot.crop} stage={stage} plants={plants} wilt={isWilting(plot, now)} mature={info?.mature} />
      </>}
      {state === 'ripe' && <Glints />}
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
    <Sign name="pit-sign" level={info.level} /><Pit />
  </ClosedLand>
}

// Ground that has not been bought yet: grass and a sign, and a tap leads to the shop.
export function WastePlot({ slot, busy, onOpen, pos }) {
  const { t } = useI18n()
  return <ClosedLand data-locked-slot={slot} style={pos} label={t(onOpen ? 'farm.locked.label' : 'farm.locked.visitor', { n: slot + 1 })} busy={busy} onPress={onOpen && (() => onOpen(slot))}>
    <Picture className="farm-soil" name="land-wild" /><Sign name="land-wild-sign" />
  </ClosedLand>
}
