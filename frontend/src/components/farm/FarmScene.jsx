import React from 'react'
import { useI18n } from '../../i18n'
import { chicagoSkyPhase } from '../../lib/farm'

// Art colours live with the art, as in CropArt. One palette per sky phase; the
// dark theme dims the whole backdrop in CSS instead of carrying a second set.
export const SCENE_PALETTES = {
  day: { skyTop: '#8ecbee', skyLow: '#e3f4f6', orb: '#ffd257', glow: '#fff3b8', cloud: '#ffffff', far: '#b4dcae', mid: '#8cc67d', near: '#74b562', tree: '#4f9a55', treeShade: '#3c7f47', trunk: '#7a5636',
    barn: '#c8523f', barnShade: '#a23f31', roof: '#6f3a2c', trim: '#f6ead3', window: '#5a3327', wood: '#c39a66', woodShade: '#93693d', ground: '#93c56c', groundLow: '#7fb55c', tuft: '#5f9f4b' },
  dusk: { skyTop: '#5a5b9e', skyLow: '#f7b680', orb: '#ff9a55', glow: '#ffcf9c', cloud: '#f9c7ae', far: '#9486ad', mid: '#77906f', near: '#628759', tree: '#47705a', treeShade: '#365847', trunk: '#5e4532',
    barn: '#a8463c', barnShade: '#853530', roof: '#55303a', trim: '#f0d9bf', window: '#ffd27a', wood: '#a98458', woodShade: '#7b5a38', ground: '#86a862', groundLow: '#709652', tuft: '#557f45' },
  night: { skyTop: '#121a38', skyLow: '#32426f', orb: '#f3f1da', glow: '#9fb0d8', cloud: '#40507f', far: '#2b3c5d', mid: '#294a4b', near: '#27503f', tree: '#1e3b3a', treeShade: '#162c2e', trunk: '#3a3030',
    barn: '#5b3238', barnShade: '#45262d', roof: '#33202b', trim: '#8f8a86', window: '#ffd97a', wood: '#6d5d4a', woodShade: '#4c4033', ground: '#3d6a4b', groundLow: '#30573f', tuft: '#2a4a38' },
}

const STARS = [[90, 30, 1.6], [180, 62, 1.1], [260, 24, 1.3], [345, 78, 1], [430, 40, 1.5], [520, 18, 1.1], [610, 66, 1.3], [700, 30, 1], [985, 26, 1.4], [1060, 70, 1.1], [1130, 38, 1.5], [905, 84, 1]]
const TREES = [[150, 138, 1.1], [205, 146, .8], [395, 132, .9], [735, 136, 1.15], [790, 144, .8], [1010, 134, 1], [1075, 142, .75]]
const PINES = [[310, 140, 1], [660, 142, .85], [930, 139, .95]]
const TUFTS = [70, 190, 300, 455, 560, 690, 840, 955, 1090, 1165]

function Backdrop({ phase }) {
  const c = SCENE_PALETTES[phase]
  const id = `farm-sky-${phase}`
  return <svg className="farm-backdrop" viewBox="0 0 1200 200" preserveAspectRatio="xMidYMax slice" focusable="false">
    <defs><linearGradient id={id} x1="0" y1="0" x2="0" y2="1"><stop offset="0" stopColor={c.skyTop} /><stop offset="1" stopColor={c.skyLow} /></linearGradient></defs>
    <rect width="1200" height="200" fill={`url(#${id})`} />
    {phase === 'night' && <g className="farm-stars" fill="#ffffff">{STARS.map(([x, y, r], n) => <circle key={x} cx={x} cy={y} r={r} style={{ '--n': n }} />)}</g>}
    {phase === 'night'
      ? <g className="farm-orb"><circle cx="820" cy="52" r="40" fill={c.glow} opacity=".16" /><circle cx="820" cy="52" r="22" fill={c.orb} /><circle cx="830" cy="45" r="19" fill={c.skyTop} /></g>
      : <g className="farm-orb" transform={phase === 'dusk' ? 'translate(0 62)' : undefined}><circle cx="820" cy="52" r="46" fill={c.glow} opacity=".45" /><circle cx="820" cy="52" r="34" fill={c.glow} opacity=".6" /><circle cx="820" cy="52" r="24" fill={c.orb} /></g>}
    <g className="farm-clouds" fill={c.cloud} opacity={phase === 'night' ? .5 : .92}>
      <g className="farm-cloud" style={{ '--n': 0 }}><ellipse cx="330" cy="56" rx="42" ry="13" /><ellipse cx="312" cy="48" rx="22" ry="14" /><ellipse cx="344" cy="44" rx="26" ry="17" /></g>
      <g className="farm-cloud" style={{ '--n': 1 }}><ellipse cx="610" cy="34" rx="34" ry="10" /><ellipse cx="598" cy="28" rx="17" ry="11" /><ellipse cx="622" cy="25" rx="20" ry="13" /></g>
      <g className="farm-cloud" style={{ '--n': 2 }}><ellipse cx="1010" cy="60" rx="30" ry="9" /><ellipse cx="1000" cy="54" rx="16" ry="10" /><ellipse cx="1020" cy="52" rx="17" ry="11" /></g>
    </g>
    <path d="M0 152 Q150 86 330 124 T640 112 T960 100 T1200 122 V200 H0Z" fill={c.far} />
    <path d="M0 168 Q200 112 430 150 T820 140 T1200 148 V200 H0Z" fill={c.mid} />
    {PINES.map(([x, y, k]) => <g key={x} transform={`translate(${x} ${y}) scale(${k})`}><rect x="-2" y="-4" width="4" height="10" fill={c.trunk} /><path d="M0 -34 L11 -12 H-11Z M0 -24 L14 0 H-14Z" fill={c.treeShade} /></g>)}
    {TREES.map(([x, y, k]) => <g key={x} transform={`translate(${x} ${y}) scale(${k})`}><rect x="-2.5" y="-6" width="5" height="14" fill={c.trunk} /><circle cx="0" cy="-18" r="15" fill={c.tree} /><circle cx="-6" cy="-13" r="9" fill={c.treeShade} /><circle cx="5" cy="-23" r="7" fill={c.tree} /></g>)}
    {/* Barn and silo, a little left of centre so the sun stays clear. */}
    <g transform="translate(505 104)">
      <rect x="62" y="-6" width="16" height="52" rx="3" fill={c.trim} /><path d="M62 -6 Q70 -18 78 -6Z" fill={c.roof} /><rect x="62" y="12" width="16" height="2.5" fill={c.barnShade} opacity=".5" />
      <rect x="0" y="16" width="58" height="32" fill={c.barn} /><rect x="38" y="16" width="20" height="32" fill={c.barnShade} />
      <path d="M-4 18 L10 0 H48 L62 18Z" fill={c.roof} /><path d="M10 0 H48 L29 -9Z" fill={c.roof} />
      <rect x="20" y="28" width="18" height="20" fill={c.trim} /><path d="M20 28 L38 48 M38 28 L20 48" stroke={c.barn} strokeWidth="2" />
      <rect x="24" y="6" width="10" height="8" rx="1" fill={c.window} />
    </g>
    <path d="M0 176 Q300 160 600 170 T1200 166 V200 H0Z" fill={c.near} />
    <path d="M0 188 Q300 178 600 184 T1200 181 V200 H0Z" fill={c.ground} />
    {/* Fence: posts and two rails along the near ridge. */}
    <g className="farm-fence-art">
      <path d="M0 176 H1200 M0 186 H1200" stroke={c.woodShade} strokeWidth="4.5" /><path d="M0 175 H1200 M0 185 H1200" stroke={c.wood} strokeWidth="2.5" />
      {Array.from({ length: 31 }, (_, i) => <g key={i} transform={`translate(${i * 40} 0)`}><rect x="-3.5" y="166" width="7" height="27" rx="1.5" fill={c.woodShade} /><rect x="-3.5" y="166" width="4.5" height="27" rx="1.5" fill={c.wood} /><path d="M-3.5 166 L0 161 L3.5 166Z" fill={c.wood} /></g>)}
    </g>
    <g stroke={c.tuft} strokeWidth="2.2" strokeLinecap="round" fill="none">{TUFTS.map(x => <path key={x} d={`M${x} 199 q-3 -7 -6 -9 M${x} 199 v-11 M${x} 199 q3 -6 7 -8`} />)}</g>
  </svg>
}

export default function FarmScene({ now, children }) {
  const { t } = useI18n()
  const phase = chicagoSkyPhase(now)
  const palette = SCENE_PALETTES[phase]
  return <section className={`farm-scene farm-scene--${phase}`} aria-label={t(`farm.scene.${phase}`)} style={{ '--farm-ground': palette.ground, '--farm-ground-low': palette.groundLow }}>
    <div className="farm-scenery" aria-hidden="true"><Backdrop phase={phase} /></div>
    <div className="farm-field">{children}</div>
  </section>
}
