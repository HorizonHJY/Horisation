import React from 'react'
import { useI18n } from '../../i18n'
import { chicagoSkyPhase } from '../../lib/farm'

// Art colours live with the art, as in CropArt. One palette per sky phase; the
// dark theme dims the whole backdrop in CSS instead of carrying a second set.
export const SCENE_PALETTES = {
  day: { skyTop: '#8ecbee', skyLow: '#e3f4f6', orb: '#ffd257', glow: '#fff3b8', cloud: '#ffffff', far: '#b4dcae', mid: '#8cc67d', near: '#74b562', tree: '#4f9a55', treeShade: '#3c7f47', trunk: '#7a5636',
    barn: '#c8523f', barnShade: '#a23f31', roof: '#6f3a2c', trim: '#f6ead3', window: '#5a3327', wood: '#c39a66', woodShade: '#93693d', ground: '#93c56c', groundLow: '#7fb55c', tuft: '#5f9f4b', flower: '#f9b4cd', flowerEye: '#fff1a8', hay: '#e9c46a', hayShade: '#c99a3c', arch: '#c9d6de', archLight: '#ffffff' },
  dusk: { skyTop: '#5a5b9e', skyLow: '#f7b680', orb: '#ff9a55', glow: '#ffcf9c', cloud: '#f9c7ae', far: '#9486ad', mid: '#77906f', near: '#628759', tree: '#47705a', treeShade: '#365847', trunk: '#5e4532',
    barn: '#a8463c', barnShade: '#853530', roof: '#55303a', trim: '#f0d9bf', window: '#ffd27a', wood: '#a98458', woodShade: '#7b5a38', ground: '#86a862', groundLow: '#709652', tuft: '#557f45', flower: '#e9a3b4', flowerEye: '#ffdf9c', hay: '#d9ae5f', hayShade: '#b08438', arch: '#e6b9a6', archLight: '#ffe3c8' },
  night: { skyTop: '#121a38', skyLow: '#32426f', orb: '#f3f1da', glow: '#9fb0d8', cloud: '#40507f', far: '#2b3c5d', mid: '#294a4b', near: '#27503f', tree: '#1e3b3a', treeShade: '#162c2e', trunk: '#3a3030',
    barn: '#5b3238', barnShade: '#45262d', roof: '#33202b', trim: '#8f8a86', window: '#ffd97a', wood: '#6d5d4a', woodShade: '#4c4033', ground: '#3d6a4b', groundLow: '#30573f', tuft: '#2a4a38', flower: '#6f7fa3', flowerEye: '#a9a37c', hay: '#8f8556', hayShade: '#6d6440', arch: '#5b6d92', archLight: '#9fb0d8' },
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
      : <g className="farm-orb" transform={phase === 'dusk' ? 'translate(0 62)' : undefined}><circle cx="820" cy="52" r="46" fill={c.glow} opacity=".45" /><g transform="translate(820 52)"><g className="farm-rays" stroke={c.glow} strokeWidth="5" strokeLinecap="round" opacity=".85">{Array.from({ length: 10 }, (_, i) => <path key={i} d="M0 -33 V-43" transform={`rotate(${i * 36})`} />)}</g></g><circle cx="820" cy="52" r="24" fill={c.orb} /><circle cx="813" cy="45" r="9" fill={c.glow} opacity=".55" /></g>}
    {phase === 'night' && <path className="farm-shoot" d="M560 22 l26 -10" stroke="#ffffff" strokeWidth="2" strokeLinecap="round" />}
    {phase !== 'night' && <g className="farm-birds" fill="none" stroke={c.treeShade} strokeWidth="2.2" strokeLinecap="round"><path d="M0 40 q6 -7 11 0 q5 -7 11 0" /><path d="M30 54 q5 -6 9 0 q4 -6 9 0" /><path d="M-22 58 q4 -5 8 0 q4 -5 8 0" /></g>}
    <g className="farm-clouds" fill={c.cloud} opacity={phase === 'night' ? .5 : .92}>
      <g className="farm-cloud" style={{ '--n': 0 }}><ellipse cx="330" cy="56" rx="42" ry="13" /><ellipse cx="312" cy="48" rx="22" ry="14" /><ellipse cx="344" cy="44" rx="26" ry="17" /></g>
      <g className="farm-cloud" style={{ '--n': 1 }}><ellipse cx="610" cy="34" rx="34" ry="10" /><ellipse cx="598" cy="28" rx="17" ry="11" /><ellipse cx="622" cy="25" rx="20" ry="13" /></g>
      <g className="farm-cloud" style={{ '--n': 2 }}><ellipse cx="1010" cy="60" rx="30" ry="9" /><ellipse cx="1000" cy="54" rx="16" ry="10" /><ellipse cx="1020" cy="52" rx="17" ry="11" /></g>
    </g>
    <path d="M0 152 Q150 86 330 124 T640 112 T960 100 T1200 122 V200 H0Z" fill={c.far} />
    <path className="farm-arch" d="M208 126 C214 40 262 40 268 126" fill="none" stroke={c.arch} strokeWidth="5" strokeLinecap="round" /><path d="M210 112 C216 44 258 42 265 104" fill="none" stroke={c.archLight} strokeWidth="1.6" strokeLinecap="round" opacity=".8" />
    <path d="M0 168 Q200 112 430 150 T820 140 T1200 148 V200 H0Z" fill={c.mid} />
    <g transform="translate(905 96)"><path d="M-9 44 L-5 0 H5 L9 44Z" fill={c.trim} /><path d="M-9 44 L-7.5 28 H7.5 L9 44Z" fill={c.barnShade} opacity=".35" /><rect x="-3" y="30" width="6" height="14" rx="3" fill={c.roof} /><path d="M-7 0 L0 -9 L7 0Z" fill={c.roof} />
      <g transform="translate(0 -1)"><g className="farm-mill">{[0, 90, 180, 270].map(a => <g key={a} transform={`rotate(${a + 20})`}><path d="M0 0 V-30" stroke={c.woodShade} strokeWidth="2" /><path d="M1.5 -8 H9 V-29 H1.5Z" fill={c.trim} stroke={c.woodShade} strokeWidth=".8" /></g>)}<circle r="3" fill={c.roof} /></g></g></g>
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

// Ground texture under the field: tufts, flowers and mown stripes, so the lawn is never a flat fill.
function Lawn({ phase }) {
  const c = SCENE_PALETTES[phase]
  const id = `farm-lawn-${phase}`
  return <svg className="farm-lawn" focusable="false">
    <defs><pattern id={id} width="198" height="144" patternUnits="userSpaceOnUse">
      <rect width="198" height="72" fill={c.groundLow} opacity=".22" />
      <g stroke={c.tuft} strokeWidth="1.8" strokeLinecap="round" fill="none" opacity=".6"><path d="M18 30 q-3 -6 -5 -8 M18 30 v-10 M18 30 q3 -5 6 -7" /><path d="M134 104 q-3 -6 -5 -8 M134 104 v-10 M134 104 q3 -5 6 -7" /><path d="M162 32 q-2 -5 -4 -6 M162 32 v-8 M162 32 q2 -4 5 -5" /><path d="M66 124 q-2 -5 -4 -6 M66 124 v-8" /><path d="M96 58 q-2 -4 -4 -5 M96 58 v-7 M96 58 q2 -3 4 -4" /></g>
      <g fill={c.flower}>{[[58, 26], [176, 112]].map(([x, y]) => <g key={x} transform={`translate(${x} ${y})`}>{[0, 72, 144, 216, 288].map(a => <ellipse key={a} cx="0" cy="-2.6" rx="1.6" ry="2.4" transform={`rotate(${a})`} />)}</g>)}</g><g fill={c.flowerEye}><circle cx="58" cy="26" r="1.3" /><circle cx="176" cy="112" r="1.3" /></g>
    </pattern></defs>
    <rect width="100%" height="100%" fill={`url(#${id})`} />
  </svg>
}

// Desktop only: things standing on the lawn either side of the field.
function Props({ phase, side }) {
  const c = SCENE_PALETTES[phase]
  return <svg className={`farm-props farm-props--${side}`} viewBox="0 0 190 250" focusable="false">
    {side === 'left' ? <>
      <ellipse cx="95" cy="232" rx="70" ry="9" fill="#000" opacity=".14" />
      {/* Scarecrow */}
      <rect x="92" y="96" width="7" height="134" rx="2" fill={c.woodShade} /><rect x="52" y="118" width="88" height="6" rx="3" fill={c.woodShade} />
      <path d="M64 114 H128 L122 176 H70Z" fill={c.barn} /><path d="M96 114 L122 176 H104Z" fill={c.barnShade} /><path d="M70 176 h52 l3 9 h-58Z" fill={c.hay} />
      <path d="M52 113 l-10 4 M52 121 l-11 1 M52 127 l-9 6 M140 113 l10 4 M140 121 l11 1 M140 127 l9 6" stroke={c.hay} strokeWidth="3" strokeLinecap="round" />
      <circle cx="96" cy="92" r="19" fill={c.trim} /><circle cx="89" cy="90" r="2.4" fill={c.roof} /><circle cx="103" cy="90" r="2.4" fill={c.roof} /><path d="M88 99 q8 6 16 0" fill="none" stroke={c.roof} strokeWidth="2" strokeLinecap="round" />
      <path d="M68 78 H124 L112 56 H80Z" fill={c.hay} /><rect x="62" y="76" width="68" height="6" rx="3" fill={c.hayShade} />
      {/* Hay bales and a pumpkin */}
      <rect x="20" y="188" width="56" height="42" rx="8" fill={c.hay} /><path d="M20 202 H76 M20 216 H76" stroke={c.hayShade} strokeWidth="3" /><rect x="118" y="198" width="50" height="34" rx="7" fill={c.hay} /><path d="M118 214 H168" stroke={c.hayShade} strokeWidth="3" />
      <ellipse cx="100" cy="226" rx="15" ry="11" fill="#e8892f" /><path d="M100 215 v22 M92 217 q-4 9 0 18 M108 217 q4 9 0 18" stroke="#c46a1c" strokeWidth="1.6" fill="none" /><rect x="98.5" y="210" width="3" height="6" rx="1" fill={c.treeShade} />
    </> : <>
      <ellipse cx="92" cy="232" rx="66" ry="9" fill="#000" opacity=".14" />
      {/* Well with a little roof */}
      <rect x="52" y="104" width="6" height="92" fill={c.woodShade} /><rect x="126" y="104" width="6" height="92" fill={c.woodShade} /><path d="M40 108 L92 72 L144 108Z" fill={c.roof} /><path d="M92 72 L144 108 H110Z" fill={c.barnShade} />
      <rect x="58" y="128" width="68" height="4" rx="2" fill={c.wood} /><path d="M92 132 V160" stroke={c.woodShade} strokeWidth="2" /><path d="M84 160 h16 l-2 14 h-12Z" fill={c.wood} />
      <path d="M44 190 H140 V226 q-48 12 -96 0Z" fill="#9a9a94" /><path d="M44 202 H140 M44 214 H140 M68 190 V202 M104 190 V202 M56 202 V214 M88 202 V214 M122 202 V214 M72 214 V230 M108 214 V230" stroke="#75756f" strokeWidth="2" /><ellipse cx="92" cy="190" rx="48" ry="9" fill="#b9b9b2" /><ellipse cx="92" cy="190" rx="38" ry="6" fill="#3f6f8f" />
      {/* Flower bush and a watering can */}
      <circle cx="160" cy="216" r="18" fill={c.tree} /><circle cx="148" cy="224" r="12" fill={c.treeShade} /><g fill={c.flower}><circle cx="156" cy="206" r="3.4" /><circle cx="170" cy="216" r="3" /><circle cx="150" cy="220" r="2.8" /></g>
      <path d="M12 206 h26 v24 h-26Z" fill="#6c9fb5" /><path d="M38 212 l14 -10 l3 3 l-13 14Z" fill="#6c9fb5" /><path d="M14 206 q11 -16 22 0" fill="none" stroke="#4f7f95" strokeWidth="3" /><rect x="12" y="214" width="26" height="4" fill="#4f7f95" />
    </>}
  </svg>
}

export default function FarmScene({ now, children }) {
  const { t } = useI18n()
  const phase = chicagoSkyPhase(now)
  const palette = SCENE_PALETTES[phase]
  return <section className={`farm-scene farm-scene--${phase}`} aria-label={t(`farm.scene.${phase}`)} style={{ '--farm-ground': palette.ground, '--farm-ground-low': palette.groundLow }}>
    <div className="farm-scenery" aria-hidden="true"><Lawn phase={phase} /><Backdrop phase={phase} /><Props phase={phase} side="left" /><Props phase={phase} side="right" /></div>
    <div className="farm-field">{children}</div>
  </section>
}
