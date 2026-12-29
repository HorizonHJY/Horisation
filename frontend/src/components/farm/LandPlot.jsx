import React, { memo, useEffect, useId, useMemo, useRef, useState } from 'react'
import { Loader2 } from 'lucide-react'
import { useI18n } from '../../i18n'
import { detailText, fieldStage, growthInfo, isWilting, plotDetails, plotLabel, plotState } from '../../lib/farm'
import { cropField } from '../../lib/cropField'
import FieldCrop from './FieldCrop'
import PlotRing from './PlotRing'
import TreeArt, { TreeGround } from './TreeArt'
import FarmEffects from './FarmEffects'

// One tile of the field in an isometric view: a diamond top (0-60) and the two
// side faces of the block (to 76). Neighbours cover each other's side faces,
// so the plots read as one raised field. Light comes from the upper left, as in
// FarmScene. The top is drawn as a flat 100x100 square and laid down by one
// matrix, so furrows run on from tile to tile. Art colours live with the art.
const LAY = 'matrix(.6 -.3 .6 .3 0 30)'
const wave = (y, a = 1.5) => `M0 ${y} Q12.5 ${y - a} 25 ${y} T50 ${y} T75 ${y} T100 ${y}`
const band = (y1, y2, a = 1.5) => `${wave(y1, a)} L100 ${y2} Q87.5 ${y2 + a} 75 ${y2} T50 ${y2} T25 ${y2} T0 ${y2}Z`
const ROWS = [0, 1, 2, 3, 4].map(i => i * 20 + 3)
const CLODS = [[12, 21, 2.2], [37, 41, 2.6], [71, 20, 2], [88, 61, 2.4], [24, 62, 1.8], [58, 81, 2.3], [81, 40, 1.7], [46, 61, 1.6], [9, 81, 2]]
const CRUMBS = [[18, 7], [52, 5], [83, 8], [30, 28], [66, 26], [92, 29], [10, 47], [44, 45], [78, 48], [22, 67], [60, 68], [90, 66], [14, 87], [38, 86], [72, 88]]
const BLADE = 'M0 0 q-2 -3 -4 -4 M0 0 v-5.5 M0 0 q2 -3 4 -3.5'
const EDGE = [[5, 49.5], [15, 54.5], [27, 60.5], [38, 66], [50, 72], [62, 76], [73, 70.5], [84, 65], [96, 59], [107, 53.5], [116, 49]]
// A plant's foot on the soil drawing (120 wide, the diamond 60 high): cropField gives percent of the tile's box.
const foot = plant => [plant.x * 1.2, plant.y * .6, 60 * plant.k]
// Just sown: a few seeds pressed into a patch of darker, turned soil in the middle of the plot.
const SEEDS = [[42, 44, 20], [55, 40, -30], [50, 53, 65], [62, 51, 10], [46, 60, -50], [58, 62, 35]]
const NONE = []
// Better soil is the same drawing in a deeper brown: every earth colour times the level's red, green and blue share.
const EARTH = { left: '#7d5636', right: '#553822', low: '#3d2816', top: '#b58a5d', rim: '#d3a878', seam: '#3f2917', bed: '#4a2f1b', dip: '#87593a', ridge: '#a5744c', crest: '#c1905f', light: '#dcb27f',
  clod: '#4d311c', clodTop: '#a97c55', crumb: '#e3bd8e', crumbLow: '#6f472b', hill: '#b5855a', hillLow: '#6b4529', patch: '#7a5233' }
const DEPTH = [[1, 1, 1], [.92, .69, .59], [.64, .53, .48], [.37, .27, .22]]
const deepen = (hex, depth) => `#${depth.map((k, i) => Math.round(parseInt(hex.slice(1 + i * 2, 3 + i * 2), 16) * k).toString(16).padStart(2, '0')).join('')}`
const SOILS = DEPTH.map(depth => Object.fromEntries(Object.entries(EARTH).map(([part, hex]) => [part, deepen(hex, depth)])))
const Soil = memo(function Soil({ waste = false, level = 0, plants = NONE, sown = false }) {
  const c = waste ? { left: '#8a6340', right: '#5f4229', low: '#4b3320', top: '#8cc268', rim: '#c4e59c', seam: '#5d8f48' } : SOILS[level] || SOILS.at(-1)
  return <svg className="farm-soil" viewBox="0 0 120 76" preserveAspectRatio="none" aria-hidden="true" focusable="false">
    <path d="M0 44 L60 75 L120 44 L127 49 L66 82 L-1 49Z" fill="#17300f" opacity=".3" />
    <path d="M0 30 L60 60 V76 L0 46Z" fill={c.left} /><path d="M120 30 L60 60 V76 L120 46Z" fill={c.right} />
    <path d="M0 40 L60 70 L120 40 V46 L60 76 L0 46Z" fill={c.low} opacity=".55" />
    <g fill="#b7a489"><ellipse cx="14" cy="43" rx="2.6" ry="1.5" transform="rotate(26 14 43)" /><ellipse cx="37" cy="58.5" rx="3" ry="1.7" transform="rotate(26 37 58.5)" /><ellipse cx="50" cy="60" rx="1.8" ry="1" /></g><g fill="#80705c"><ellipse cx="78" cy="59" rx="2.8" ry="1.6" transform="rotate(-26 78 59)" /><ellipse cx="103" cy="43" rx="2.2" ry="1.3" transform="rotate(-26 103 43)" /></g>
    <g transform={LAY}>
      <rect width="100" height="100" fill={c.top} />
      {waste ? <>
        <g fill="#a5d580" opacity=".75"><ellipse cx="22" cy="24" rx="19" ry="12" /><ellipse cx="70" cy="16" rx="15" ry="8" /><ellipse cx="56" cy="60" rx="17" ry="11" /></g><g fill="#6ea653" opacity=".8"><ellipse cx="82" cy="42" rx="14" ry="10" /><ellipse cx="26" cy="78" rx="18" ry="10" /><ellipse cx="80" cy="84" rx="14" ry="8" /></g>
      </> : <g transform="translate(4 4) scale(.92)"><rect x="-1.5" y="-1.5" width="103" height="103" rx="5" fill={c.bed} />{ROWS.map(y => <React.Fragment key={y}>
        <path d={band(y, y + 14)} fill={c.dip} /><path d={band(y, y + 10)} fill={c.ridge} /><path d={band(y, y + 4.5)} fill={c.crest} /><path d={wave(y + .6)} fill="none" stroke={c.light} strokeWidth="1.3" opacity=".85" />
      </React.Fragment>)}</g>}
      {!waste && <><g fill={c.clod}>{CLODS.map(([x, y, r]) => <ellipse key={x} cx={x + .8} cy={y + .8} rx={r * 1.15} ry={r * 1.1} />)}</g><g fill={c.clodTop}>{CLODS.map(([x, y, r]) => <circle key={x} cx={x} cy={y} r={r * .8} />)}</g>
        <g fill={c.crumb} opacity=".8">{CRUMBS.map(([x, y]) => <circle key={x} cx={x} cy={y} r=".9" />)}</g><g fill={c.crumbLow} opacity=".7">{CRUMBS.map(([x, y]) => <circle key={x} cx={(x + 9) % 98 + 1} cy={y + 4} r="1.1" />)}</g></>}
    </g>
    {sown && <g transform={LAY}><g className="farm-seeds"><ellipse cx="52" cy="51" rx="22" ry="18" fill={c.seam} opacity=".3" /><ellipse cx="51" cy="50" rx="18" ry="14" fill={c.patch} opacity=".6" />
      {SEEDS.map(([x, y, a]) => <g key={x} transform={`rotate(${a} ${x} ${y})`}><ellipse cx={x + 1} cy={y + 1.2} rx="4.4" ry="2.9" fill="#24160b" opacity=".5" /><ellipse cx={x} cy={y} rx="4.2" ry="2.7" fill="#40240f" /><ellipse cx={x - 1} cy={y - .8} rx="2" ry=".9" fill="#a8733f" /></g>)}</g></g>}
    {waste && <><path d="M0 30 L60 60 L120 30 V34 l-6 5 -4 -1 -7 6 -5 -1 -7 5 -4 -1 -7 6 -6 0 -7 5 -7 6 -6 -6 -7 -2 -6 -6 -7 -1 -6 -6 -7 -1 -7 -5 -4 1 -6 -6 -4 1 L0 34Z" fill="#6a9f50" /><path d="M0 30 L60 60 L60 65 l-6 -5 -7 -2 -6 -6 -7 -1 -6 -6 -7 -1 -7 -5 -4 1 -6 -6 -4 1Z" fill="#7db45f" />
      <g>{[[30, 31], [68, 13], [92, 31], [50, 45]].map(([x, y]) => <g key={x}><ellipse cx={x} cy={y} rx="2.6" ry="1.9" fill="#fffaf0" /><circle cx={x} cy={y} r=".9" fill="#f2b632" /></g>)}</g></>}
    <path d="M0 30 L60 60 L120 30" fill="none" stroke={c.seam} strokeWidth="1.4" opacity=".75" /><path d="M0 30 L60 0 L120 30" fill="none" stroke={c.rim} strokeWidth="1.3" opacity=".7" />
    {!waste && <path d="M1 31.6 L60 61.2" fill="none" stroke={c.rim} strokeWidth="1" opacity=".55" />}
    {/* Shadows lie on the ground, thrown to the right like every shadow in the scene: a soft one from the plant, a tight dark one where it meets the soil. A trellis shades its own ridge. */}
    {plants.map(plant => { const [x, y, w] = foot(plant), r = w * plant.shade; return plant.along
      ? <g key={plant.n} transform={LAY}><path d={`M${(plant.u - plant.k * 53).toFixed(1)} ${plant.v + 4.5} H${(plant.u + plant.k * 53 + 4).toFixed(1)}`} stroke="#24160b" strokeWidth="6.5" strokeLinecap="round" opacity=".24" /></g>
      : <g key={plant.n} fill="#24160b"><ellipse cx={x + r * .5} cy={y + r * .08} rx={r} ry={r * .3} opacity={plant.tree ? .3 : .2} /><ellipse cx={x + r * .12} cy={y + .3} rx={r * .46} ry={r * .17} opacity=".34" /></g> })}
    <g className="farm-soil-grass" fill="none" strokeWidth="1.5" strokeLinecap="round">{EDGE.map(([x, y], n) => <path key={x} transform={`translate(${x} ${y}) scale(${n % 3 === 1 ? 1.25 : .9})`} d={BLADE} />)}</g>
  </svg>
})
// Soil pushed up where each stem goes in, drawn over the plant's foot in the ridge's own colours, so the plant comes out of the furrow instead of standing on it. A tree shows the start of two roots.
const Hills = memo(function Hills({ plants, level }) {
  const c = SOILS[level] || SOILS.at(-1)
  return <svg className="farm-lip" viewBox="0 0 120 76" preserveAspectRatio="none" aria-hidden="true" focusable="false">
    {plants.filter(plant => plant.hill > 0).map(plant => { const [x, y, k] = foot(plant), w = k * plant.hill; return <g key={plant.n}>
      {plant.tree && <g fill="none" strokeWidth={w * .34} strokeLinecap="round"><path d={`M${x - w * .3} ${y - .6} Q${x - w * .9} ${y + .2} ${x - w * 1.35} ${y + w * .3}`} stroke="#8a6642" /><path d={`M${x + w * .3} ${y - .6} Q${x + w * .9} ${y + .4} ${x + w * 1.3} ${y + w * .34}`} stroke="#5f4229" /></g>}
      <path d={`M${x - w} ${y - .2} Q${x} ${y + w * .95} ${x + w} ${y - .2} Q${x} ${y - w * .2} ${x - w} ${y - .2}Z`} fill={c.dip} />
      <path d={`M${x - w * .92} ${y - .1} Q${x - w * .1} ${y + w * .62} ${x + w * .7} ${y} Q${x} ${y - w * .2} ${x - w * .92} ${y - .1}Z`} fill={c.hill} />
      <path d={`M${x - w * .8} ${y + .1} Q${x - w * .4} ${y + w * .3} ${x - w * .05} ${y + w * .32}`} fill="none" stroke={c.light} strokeWidth={Math.min(.9, w * .2)} strokeLinecap="round" />
      <circle cx={x + w * 1.15} cy={y + w * .25} r={w * .16} fill={c.hillLow} /></g> })}
  </svg>
})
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

export default function LandPlot({ plot, now, busy, visitor, peek, pending, active, highlight, effect, bubble, onOpen, pos, pit }) {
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
  const plotEffect = effect?.slot === plot.slot ? effect : null
  if (pit != null) pos = PIT_POS
  const classes = ['farm-plot', 'farm-land', pitClass(pit), highlight && 'farm-tutorial-target', active && 'farm-land--active', peek && 'farm-land--peek', grew && 'farm-land--grew',
    pending && 'farm-land--pending', plotEffect && `farm-land--fx-${plotEffect.action}`].filter(Boolean).join(' ')
  return <article className={classes} data-slot={plot.slot} data-state={state} data-stage={stage} data-soil={pit == null ? level : undefined} style={{ '--farm-i': plot.slot, ...pos }}>
    <button type="button" className="farm-plot-tap" aria-label={plotLabel(plot, now, t)} aria-describedby={tipId} aria-haspopup={visitor ? undefined : 'dialog'} aria-expanded={visitor ? peek : active}
      aria-disabled={busy || undefined} aria-busy={pending || undefined} onClick={() => { if (!busy) onOpen(plot.slot) }}>
      <span className="farm-hit" />
      {pit != null ? <>
        {/* A tree stands on the lawn: no soil tile, and its crown can be tapped as well as its foot. */}
        {plot.crop && (stage === 'growing' || stage === 'ripe') && <span className={`farm-hit farm-hit--tree${stage === 'ripe' || info?.mature ? '' : ' farm-hit--young'}`} />}
        <TreeGround empty={!plot.crop} shade={!plot.crop ? 0 : stage === 'ripe' || info?.mature ? 1 : stage === 'growing' ? .7 : stage === 'sprout' ? .34 : .2} />
        {plot.crop && <TreeArt crop={plot.crop} stage={stage} mature={info?.mature} wilt={isWilting(plot, now)} />}
      </> : <>
        <Soil level={level} plants={plants} sown={stage === 'sown'} />
        <FieldCrop crop={plot.crop} stage={stage} plants={plants} wilt={isWilting(plot, now)} mature={info?.mature} />
        {plants.length > 0 && <Hills plants={plants} level={level} />}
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
    {bubble && <div className="farm-bubble" role="status">{bubble}</div>}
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
    <Soil waste />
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
