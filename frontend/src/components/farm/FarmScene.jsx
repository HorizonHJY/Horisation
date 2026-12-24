import React, { memo, useEffect, useLayoutEffect, useRef, useState } from 'react'
import { useI18n } from '../../i18n'
import { chicagoSkyPhase } from '../../lib/farm'

// Art colours live with the art, as in CropArt. One palette per sky phase; the
// dark theme dims the whole backdrop in CSS instead of carrying a second set.
// The sun and the moon stand upper left, so every shape is lit from the left
// (`light`) and falls into shade, with its shadow, on the right (`shade`).
export const SCENE_PALETTES = {
  day: { light: '#fff6c8', shade: '#1f4a35', skyTop: '#7cc3ee', skyMid: '#b5e0f5', skyLow: '#f3f6e4', orb: '#ffd257', glow: '#fff3b8', cloud: '#ffffff', cloudShade: '#cfe3f1', far: '#bfe0ba', farLow: '#a5d29c', mid: '#98cf83', midLow: '#79b768', near: '#74b562', tree: '#57a45c', treeShade: '#3b7f49', treeLight: '#86c674', trunk: '#7a5636',
    barn: '#cf5a45', barnShade: '#9f3e31', roof: '#7a4133', roofLight: '#9a5745', trim: '#f8eed8', window: '#5a3327', wood: '#c99c68', woodShade: '#8f653b', ground: '#97c96f', groundLow: '#79b058', tuft: '#5b9c48', flower: '#f7a8c6', flowerEye: '#fff1a8', hay: '#efcb72', hayShade: '#c4963a', arch: '#b9c9d4', archLight: '#ffffff', path: '#d8b684', pathShade: '#b98f5e', water: '#6db7d6', waterLight: '#c5ebf5', stone: '#b4b4aa', stoneShade: '#82837d', stoneLight: '#d8d8cd', pumpkin: '#f29a3e', pumpkinShade: '#c0651d', can: '#76a9bf', canShade: '#4f8198', wool: '#fffaf0', woolShade: '#d9d3cb' },
  dusk: { light: '#ffcf94', shade: '#2c2848', skyTop: '#57589c', skyMid: '#c581a0', skyLow: '#fbbf84', orb: '#ff9a55', glow: '#ffcf9c', cloud: '#fbcdb0', cloudShade: '#c48ba2', far: '#a28fb0', farLow: '#8a86a0', mid: '#879b72', midLow: '#687f5f', near: '#628759', tree: '#4f7a5c', treeShade: '#375949', treeLight: '#8c9f63', trunk: '#5e4532',
    barn: '#b04e42', barnShade: '#7c3233', roof: '#5b343c', roofLight: '#8a5049', trim: '#f0d9bf', window: '#ffd27a', wood: '#b08a5c', woodShade: '#765439', ground: '#8dab62', groundLow: '#6b8f50', tuft: '#527a43', flower: '#ee9fae', flowerEye: '#ffdf9c', hay: '#deb163', hayShade: '#a97b38', arch: '#d3a8a0', archLight: '#ffe3c8', path: '#c39a6e', pathShade: '#98714e', water: '#8f86ae', waterLight: '#ffc99e', stone: '#a59a94', stoneShade: '#756c70', stoneLight: '#d3bfae', pumpkin: '#dd8744', pumpkinShade: '#a3532c', can: '#8295ab', canShade: '#57677f', wool: '#f3dccb', woolShade: '#bfa0a0' },
  night: { light: '#a9c0ef', shade: '#050b1c', skyTop: '#101735', skyMid: '#22305c', skyLow: '#41548a', orb: '#f5f2dc', glow: '#9fb0d8', cloud: '#4c5d8f', cloudShade: '#35446f', far: '#31456a', farLow: '#283a59', mid: '#2d5052', midLow: '#244442', near: '#27503f', tree: '#28504a', treeShade: '#193535', treeLight: '#3f6d66', trunk: '#3a3030',
    barn: '#6a3a40', barnShade: '#44262e', roof: '#33222d', roofLight: '#4f3743', trim: '#98938f', window: '#ffd97a', wood: '#776650', woodShade: '#4a3f33', ground: '#41704f', groundLow: '#2d5440', tuft: '#295040', flower: '#8791b8', flowerEye: '#b9b38a', hay: '#988d5a', hayShade: '#6a613f', arch: '#61739a', archLight: '#b4c4ea', path: '#6b6656', pathShade: '#4c4a41', water: '#2f4b7a', waterLight: '#b7c8ee', stone: '#6a7182', stoneShade: '#474e60', stoneLight: '#8d97ad', pumpkin: '#96653f', pumpkinShade: '#643f30', can: '#4d6b8c', canShade: '#334a68', wool: '#a9b0c8', woolShade: '#727b98' },
}

// The landscape is drawn from -800 to 2000 and centred on 600. CSS scales it by height, so a wide, short window sees more of it instead of a cropped sky.
const FAR = 'M-800 118 C-700 100 -600 150 -500 130 C-400 90 -300 100 -180 130 C-110 148 -60 178 0 152 Q150 86 330 124 T640 112 T960 100 T1200 122 C1260 103 1330 90 1420 110 S1600 150 1700 120 C1780 96 1900 118 2000 126'
const MID = 'M-800 160 C-700 140 -600 170 -500 150 C-400 130 -300 140 -200 156 C-130 168 -80 190 0 168 Q200 112 430 150 T820 140 T1200 148 C1290 171 1350 150 1450 140 S1620 160 1700 150 C1790 139 1900 168 2000 158'
const STARS = [[-400, 40, 1.4], [-290, 70, 1], [-180, 26, 1.6], [-70, 58, 1.2], [1270, 60, 1.2], [1350, 24, 1.6], [1480, 52, 1.1], [1590, 30, 1.4], [60, 26, 1.4], [130, 70, 1], [215, 22, 1.3], [400, 60, 1.1], [455, 22, 1.7], [530, 48, 1], [610, 66, 1.3], [660, 18, 1.2], [735, 40, 1], [805, 62, 1.5], [870, 22, 1.2], [955, 46, 1], [1020, 24, 1.6], [1090, 66, 1.1], [1160, 34, 1.4]]
const TREES = [[-700, 156, 1.05], [-560, 160, .85], [1750, 152, 1], [1900, 162, 1.1], [-440, 142, 1.1], [-330, 146, .85], [-215, 160, 1.05], [-60, 168, .9], [1258, 160, .95], [1330, 154, 1.1], [1476, 144, .85], [1600, 152, 1.1], [96, 140, 1.15], [150, 148, .8], [232, 142, 1], [372, 140, .85], [560, 142, .8], [628, 137, 1.05], [838, 143, .8], [990, 137, 1.1], [1044, 144, .8], [1140, 143, 1]]
const PINES = [[-630, 160, 1], [-510, 154, .8], [1820, 158, 1.05], [-388, 142, 1], [-280, 150, .8], [-140, 164, 1], [20, 164, 1], [1400, 147, 1], [1540, 150, .9], [186, 143, .9], [330, 141, 1.1], [352, 146, .75], [674, 143, .85], [806, 140, 1.05], [1090, 142, .95]]
const BUSHES = [[-360, 154, 1], [-20, 172, .9], [1300, 164, 1], [1440, 152, .8], [40, 158, 1], [268, 154, .8], [590, 152, .9], [700, 151, 1.1], [740, 153, .8], [950, 150, .9], [1180, 153, 1]]
const TUFTS = [-760, -660, -550, 1710, 1800, 1910, -450, -360, -270, -190, -100, -20, 1270, 1350, 1440, 1520, 1610, 50, 128, 210, 292, 372, 446, 560, 640, 716, 800, 884, 960, 1046, 1128, 1184]

// Fixed scatter for the lawn: looks loose, never repeats like wallpaper, and is the same on every render.
const scatter = (count, seed) => { let s = seed; const next = () => (s = (s * 16807) % 2147483647) / 2147483647; return Array.from({ length: count }, () => [Math.round(next() * 2200 - 500), Math.round(14 + next() * 780), +(0.7 + next() * .7).toFixed(2)]) }
// The outer 300 units on each side, seen only in a wide and very short window.
const outer = list => list.map(([x, y, k]) => [Math.round(x < 600 ? -800 + (x + 500) * .27 : 1700 + (x - 600) * .27), y, k])
const GRASS = [...scatter(250, 41), ...outer(scatter(66, 71))], BLOOMS = [...scatter(80, 977), ...outer(scatter(20, 313))], CLOVER = [...scatter(56, 5113), ...outer(scatter(14, 907))]
const BLADES = 'M0 0 q-3 -6 -6 -8 M0 0 q-1 -7 0 -11 M0 0 q3 -5 6 -7'

const Tree = ({ x, y, k, c }) => <g transform={`translate(${x} ${y}) scale(${k})`}>
  <ellipse cx="9" cy="8" rx="20" ry="4.5" fill={c.shade} opacity=".22" /><path d="M-3 9 L-2 -8 H2 L3.5 9Z" fill={c.trunk} />
  <path d="M-17 -14 a9 9 0 0 1 4 -14 a13 13 0 0 1 24 -3 a10 10 0 0 1 5 18 a9 9 0 0 1 -14 6 a11 11 0 0 1 -19 -7Z" fill={c.treeShade} />
  <path d="M-17 -14 a9 9 0 0 1 4 -14 a13 13 0 0 1 20 -6 a11 11 0 0 1 1 17 a9 9 0 0 1 -11 5 a8 8 0 0 1 -14 -2Z" fill={c.tree} />
  <path d="M-13 -20 a7 7 0 0 1 4 -9 a9 9 0 0 1 11 -5 a8 8 0 0 1 -5 9 a8 8 0 0 1 -10 5Z" fill={c.treeLight} /><circle cx="6" cy="-20" r="2.4" fill={c.treeLight} opacity=".6" />
</g>
const Pine = ({ x, y, k, c }) => <g transform={`translate(${x} ${y}) scale(${k})`}>
  <ellipse cx="8" cy="6" rx="16" ry="3.6" fill={c.shade} opacity=".22" /><rect x="-2" y="-4" width="4" height="11" fill={c.trunk} />
  {[[-1, 15], [-13, 12], [-24, 9]].map(([b, w]) => <React.Fragment key={b}><path d={`M0 ${b - 17} L${w} ${b} Q0 ${b + 4} ${-w} ${b}Z`} fill={c.treeShade} /><path d={`M0 ${b - 17} L${-w} ${b} Q-5 ${b + 3} -1 ${b + 2}Z`} fill={c.tree} /></React.Fragment>)}
</g>
const Bush = ({ x, y, k, c, bloom }) => <g transform={`translate(${x} ${y}) scale(${k})`}>
  <ellipse cx="5" cy="3" rx="21" ry="4" fill={c.shade} opacity=".22" /><path d="M-19 2 a8 8 0 0 1 5 -12 a11 11 0 0 1 20 -2 a9 9 0 0 1 12 14Z" fill={c.treeShade} /><path d="M-19 2 a8 8 0 0 1 5 -12 a11 11 0 0 1 17 -4 a9 9 0 0 1 4 13 a14 14 0 0 1 -14 3Z" fill={c.tree} /><path d="M-13 -7 a8 8 0 0 1 12 -6 a8 8 0 0 1 -12 6Z" fill={c.treeLight} />
  {bloom && [[-10, -5], [0, -9], [8, -4], [-2, -1]].map(([a, b]) => <g key={a}><circle cx={a} cy={b} r="2.6" fill={c.flower} /><circle cx={a} cy={b} r="1" fill={c.flowerEye} /></g>)}
</g>
const Cloud = ({ x, y, k, n, c }) => <g className="farm-cloud" style={{ '--n': n }}><g transform={`translate(${x} ${y}) scale(${k})`}>
  <path d="M-44 10 a11 11 0 0 1 4 -20 a17 17 0 0 1 29 -9 a21 21 0 0 1 36 7 a12 12 0 0 1 14 22Z" fill={c.cloudShade} /><path d="M-44 5 a11 11 0 0 1 4 -15 a17 17 0 0 1 29 -9 a21 21 0 0 1 35 6 a11 11 0 0 1 9 15 q-9 5 -20 0 q-10 6 -22 1 q-12 6 -22 1 q-7 4 -13 1Z" fill={c.cloud} />
</g></g>

const Backdrop = memo(function Backdrop({ phase }) {
  const c = SCENE_PALETTES[phase]
  const id = `farm-sky-${phase}`
  const night = phase === 'night'
  return <svg className="farm-backdrop" viewBox="0 0 1200 200" focusable="false">
    <defs>
      <linearGradient id={id} gradientUnits="userSpaceOnUse" x1="0" y1="0" x2="0" y2="200"><stop offset="0" stopColor={c.skyTop} /><stop offset=".45" stopColor={c.skyMid} /><stop offset=".78" stopColor={c.skyLow} /></linearGradient>
      <linearGradient id={`${id}-far`} x1="0" y1="0" x2="0" y2="1"><stop offset="0" stopColor={c.far} /><stop offset="1" stopColor={c.farLow} /></linearGradient>
      <linearGradient id={`${id}-mid`} x1="0" y1="0" x2="0" y2="1"><stop offset="0" stopColor={c.mid} /><stop offset="1" stopColor={c.midLow} /></linearGradient>
      <radialGradient id={`${id}-halo`}><stop offset=".25" stopColor={c.glow} stopOpacity={night ? .45 : .85} /><stop offset="1" stopColor={c.glow} stopOpacity="0" /></radialGradient>
    </defs>
    <rect x="-860" y="-60" width="2920" height="260" fill={`url(#${id})`} />
    {night && <g className="farm-stars" fill="#ffffff">{STARS.map(([x, y, r], n) => <circle key={x} cx={x} cy={y} r={r} style={{ '--n': n }} />)}</g>}
    <g className="farm-orb" transform={`translate(292 ${phase === 'dusk' ? 98 : 56})`}>
      <circle r={night ? 64 : 82} fill={`url(#${id}-halo)`} />
      {night ? <><circle r="23" fill={c.orb} /><path d="M9 -21 A23 23 0 0 1 9 21 A27 27 0 0 0 9 -21Z" fill="#cfd0c4" /><g fill="#d9d7c2"><circle cx="-8" cy="-6" r="4" /><circle cx="3" cy="7" r="5" /><circle cx="-10" cy="9" r="2.4" /><circle cx="5" cy="-11" r="2.6" /></g></>
        : <><g className="farm-rays" stroke={c.glow} strokeLinecap="round" opacity=".9">{Array.from({ length: 12 }, (_, i) => <path key={i} d={i % 2 ? 'M0 -32 V-38' : 'M0 -32 V-43'} strokeWidth={i % 2 ? 3.5 : 5} transform={`rotate(${i * 30})`} />)}</g><circle r="25" fill="#f3a93b" /><circle r="25" cx="-1.5" cy="-1.5" fill={c.orb} /><path d="M-18 -4 A19 19 0 0 1 0 -19" fill="none" stroke="#ffffff" strokeWidth="4" strokeLinecap="round" opacity=".6" /></>}
    </g>
    {night && <path className="farm-shoot" d="M560 22 l26 -10" stroke="#ffffff" strokeWidth="2" strokeLinecap="round" />}
    <g className="farm-clouds" opacity={night ? .7 : .96}><Cloud x={470} y={44} k={1.05} n={0} c={c} /><Cloud x={712} y={30} k={.7} n={1} c={c} /><Cloud x={1040} y={54} k={.95} n={2} c={c} /><Cloud x={118} y={50} k={.75} n={3} c={c} /><Cloud x={-520} y={48} k={.8} n={6} c={c} /><Cloud x={1700} y={52} k={.9} n={7} c={c} /><Cloud x={-190} y={34} k={1} n={4} c={c} /><Cloud x={1390} y={36} k={.8} n={5} c={c} /></g>
    {!night && <g className="farm-birds" fill="none" stroke={c.shade} strokeWidth="2.2" strokeLinecap="round" opacity=".75"><path d="M600 60 q6 -7 11 0 q5 -7 11 0" /><path d="M630 74 q5 -6 9 0 q4 -6 9 0" /><path d="M578 78 q4 -5 8 0 q4 -5 8 0" /></g>}
    <path d="M-800 130 L-500 120 Q-380 90 -260 116 T0 146 Q80 96 170 116 T360 108 T560 120 T780 98 T980 112 T1200 104 T1450 116 T1700 110 L2000 122 V200 H-800Z" fill={c.skyLow} opacity=".45" />
    <path d={`${FAR} V200 H-800Z`} fill={`url(#${id}-far)`} />
    <path d={FAR} fill="none" stroke={c.light} strokeWidth="2" opacity=".45" />
    {/* Far fields: rows that follow the slope. */}
    <g fill="none" stroke={c.midLow} strokeWidth="1.6" opacity=".45"><path d="M880 106 Q940 100 1006 107 M872 112 Q940 105 1018 113 M864 118 Q940 110 1030 119 M858 124 Q940 116 1040 126" /><path d="M96 118 Q130 108 176 112 M90 125 Q132 114 186 119 M86 132 Q134 121 194 126" /></g>
    <g className="farm-arch" fill="none" strokeLinecap="round"><path d="M728 122 C735 36 783 36 790 116" stroke={c.arch} strokeWidth="6" /><path d="M727 120 C734 35 779 33 788 98" stroke={c.archLight} strokeWidth="2" opacity=".9" /></g>
    <path d={`${MID} V200 H-800Z`} fill={`url(#${id}-mid)`} />
    <path d={MID} fill="none" stroke={c.light} strokeWidth="2.4" opacity=".4" />
    <g fill={c.light} opacity=".16"><ellipse cx="150" cy="154" rx="90" ry="9" /><ellipse cx="660" cy="158" rx="110" ry="7" /><ellipse cx="1060" cy="160" rx="90" ry="7" /></g>
    {PINES.map(([x, y, k]) => <Pine key={x} x={x} y={y} k={k} c={c} />)}
    {TREES.map(([x, y, k]) => <Tree key={x} x={x} y={y} k={k} c={c} />)}
    <g transform="translate(905 96)"><ellipse cx="14" cy="44" rx="24" ry="4.5" fill={c.shade} opacity=".25" /><path d="M-10 44 L-5.5 0 H5.5 L10 44Z" fill={c.trim} /><path d="M2 44 L2 0 H5.5 L10 44Z" fill={c.shade} opacity=".22" /><path d="M-8.6 30 H8.6 M-7.4 18 H7.4" stroke={c.woodShade} strokeWidth="1" opacity=".5" /><path d="M-3 44 v-10 a3 3 0 0 1 6 0 v10Z" fill={c.roof} /><rect x="-2" y="9" width="4" height="5" rx="1" fill={c.window} /><path d="M-8 1 Q0 -14 8 1Z" fill={c.roof} /><path d="M-8 1 Q-3 -10 0 -7 L-1 1Z" fill={c.roofLight} />
      <g transform="translate(0 -1)"><g className="farm-mill">{[0, 90, 180, 270].map(a => <g key={a} transform={`rotate(${a + 20})`}><path d="M0 0 V-32" stroke={c.woodShade} strokeWidth="2" /><path d="M1.5 -8 H9.5 V-31 H1.5Z" fill={c.trim} stroke={c.woodShade} strokeWidth=".8" /><path d="M5.5 -8 V-31 M1.5 -16 H9.5 M1.5 -23.5 H9.5" stroke={c.woodShade} strokeWidth=".7" /></g>)}<circle r="3.4" fill={c.roof} /><circle cx="-1" cy="-1" r="1.2" fill={c.roofLight} /></g></g></g>
    {/* Barn seen a little from the right: a lit front, a shaded side, planks, and a silo behind it. */}
    <g transform="translate(408 98)">
      <path d="M4 53 H118 L134 60 H16Z" fill={c.shade} opacity=".22" />
      <rect x="84" y="-10" width="21" height="63" fill={c.trim} /><rect x="96" y="-10" width="9" height="63" fill={c.shade} opacity=".2" /><path d="M84 -10 a10.5 11 0 0 1 21 0Z" fill={c.roof} /><path d="M84 -10 a10.5 11 0 0 1 9 -10.6 q-4 4 -4 10.6Z" fill={c.roofLight} /><path d="M84 4 H105 M84 18 H105 M84 32 H105" stroke={c.woodShade} strokeWidth="1.2" opacity=".45" />
      <path d="M46 20 H88 V53 H46Z" fill={c.barnShade} /><path d="M54 20 V53 M62 20 V53 M70 20 V53 M78 20 V53" stroke={c.shade} strokeWidth="1" opacity=".28" /><rect x="58" y="29" width="9" height="9" fill={c.trim} /><rect x="59.5" y="30.5" width="6" height="6" fill={c.window} /><rect x="73" y="29" width="9" height="9" fill={c.trim} /><rect x="74.5" y="30.5" width="6" height="6" fill={c.window} />
      <path d="M0 53 V20 L8 6 L23 -4 L38 6 L46 20 V53Z" fill={c.barn} /><path d="M8 14 V53 M15 6 V53 M31 6 V53 M38 14 V53" stroke={c.barnShade} strokeWidth="1" opacity=".55" />
      <path d="M23 -7 H64 L80 5 L92 21 H50 L40 5Z" fill={c.roof} /><path d="M23 -7 H64 L80 5 H40Z" fill={c.roofLight} /><path d="M44 9.5 H83.5 M47 15 H87.5" stroke={c.shade} strokeWidth="1" opacity=".35" />
      <path d="M-3 21 L6 5 L23 -7 L40 5 L50 21" fill="none" stroke={c.trim} strokeWidth="2.6" strokeLinejoin="round" />
      <rect x="12" y="29" width="22" height="24" fill={c.trim} /><rect x="14" y="31" width="18" height="22" fill={c.barnShade} /><path d="M14 31 L32 53 M32 31 L14 53 M23 31 V53" stroke={c.trim} strokeWidth="1.8" /><rect x="18" y="10" width="10" height="10" rx="1" fill={c.trim} /><rect x="19.5" y="11.5" width="7" height="7" fill={c.window} />
    </g>
    {BUSHES.map(([x, y, k]) => <Bush key={x} x={x} y={y} k={k} c={c} />)}
    <path d="M-800 176 L-500 172 Q-250 186 0 176 Q300 160 600 170 T1200 166 T1700 170 L2000 173 V200 H-800Z" fill={c.near} />
    <path d="M430 152 Q452 168 468 200 H524 Q488 168 450 152Z" fill={c.pathShade} /><path d="M433 152 Q456 168 473 200 H517 Q482 168 447 152Z" fill={c.path} />
    <path d="M-800 186 H-500 Q-250 192 0 189 Q240 180 460 184 L468 200 H-800Z M506 184 Q900 188 1200 182 Q1450 178 1700 186 H2000 V200 H524Z" fill={c.ground} />
    {/* Fence with a gap where the track comes through. */}
    <g className="farm-fence-art">
      <path d="M-800 195 H434 M550 195 H2000" stroke={c.shade} strokeWidth="4" opacity=".16" />
      <path d="M-800 176 H434 M-800 186.5 H434 M550 176 H2000 M550 186.5 H2000" stroke={c.woodShade} strokeWidth="5" /><path d="M-800 175 H434 M-800 185.5 H434 M550 175 H2000 M550 185.5 H2000" stroke={c.wood} strokeWidth="2.8" />
      {Array.from({ length: 71 }, (_, i) => i * 40 - 808).filter(x => x < 440 || x > 545).map(x => <g key={x} transform={`translate(${x} 0)`}><path d="M-4 194 V165 L0 160 L4 165 V194Z" fill={c.woodShade} /><path d="M-4 194 V165 L0 160 L1.2 161.6 V194Z" fill={c.wood} /><path d="M-3 190 V166 L0 162" fill="none" stroke={c.light} strokeWidth="1" opacity=".55" /></g>)}
    </g>
    <g stroke={c.tuft} strokeWidth="2.2" strokeLinecap="round" fill="none">{TUFTS.map(x => <path key={x} transform={`translate(${x} 200)`} d={BLADES} />)}</g>
  </svg>
})

const BigTree = ({ x, y, k = 1, c, apples }) => <g transform={`translate(${x} ${y}) scale(${k})`}>
  <ellipse cx="26" cy="2" rx="82" ry="15" fill={c.shade} opacity=".25" /><path d="M-11 4 Q-5 -30 -9 -62 H9 Q6 -30 14 4 Q0 9 -11 4Z" fill={c.trunk} /><path d="M2 5 Q0 -30 3 -62 H9 Q6 -30 14 4 Q8 7 2 5Z" fill={c.shade} opacity=".3" />
  <path d="M-68 -66 a26 26 0 0 1 12 -42 a38 38 0 0 1 66 -22 a34 34 0 0 1 54 34 a26 26 0 0 1 -10 44 a28 28 0 0 1 -44 8 a28 28 0 0 1 -46 -2 a24 24 0 0 1 -32 -20Z" fill={c.treeShade} />
  <path d="M-68 -66 a26 26 0 0 1 12 -42 a38 38 0 0 1 62 -24 a32 32 0 0 1 34 40 a24 24 0 0 1 -28 24 a26 26 0 0 1 -40 8 a24 24 0 0 1 -40 -6Z" fill={c.tree} />
  <path d="M-56 -84 a20 20 0 0 1 14 -24 a26 26 0 0 1 34 -16 a20 20 0 0 1 -14 24 a22 22 0 0 1 -34 16Z" fill={c.treeLight} /><g fill={c.treeLight} opacity=".75"><ellipse cx="16" cy="-106" rx="12" ry="7" transform="rotate(20 16 -106)" /><ellipse cx="-20" cy="-68" rx="12" ry="6" /><ellipse cx="30" cy="-76" rx="9" ry="5" /></g>
  {apples && [[-42, -62], [-8, -88], [20, -58], [44, -92], [-30, -96], [2, -118]].map(([x, y]) => <g key={x}><circle cx={x} cy={y} r="6.4" fill={c.barnShade} /><circle cx={x - .8} cy={y - .8} r="5.4" fill={c.barn} /><circle cx={x - 2.4} cy={y - 2.6} r="1.6" fill={c.light} opacity=".8" /></g>)}
  <Bush x={46} y={8} k={1.15} c={c} bloom />{apples && <><circle cx="-26" cy="8" r="5.4" fill={c.barnShade} /><circle cx="-26.8" cy="7.2" r="4.4" fill={c.barn} /></>}
</g>
const Hen = ({ x, y, k = 1, flip, c }) => <g transform={`translate(${x} ${y}) scale(${flip ? -k : k} ${k})`}>
  <ellipse cx={flip ? -6 : 6} cy="20" rx="24" ry="5" fill={c.shade} opacity=".25" /><path d="M-4 12 v8 l-4 2 M-4 20 l4 2 M6 12 v8 l-4 2 M6 20 l4 2" stroke={c.pumpkinShade} strokeWidth="2" fill="none" strokeLinecap="round" />
  <path d="M-24 -14 Q-20 2 -8 -2 L10 -8 Q8 -26 18 -27 Q28 -27 27 -14 Q28 12 4 15 Q-22 16 -24 -14Z" fill={c.wool} /><path d="M-23 -6 Q-18 12 4 12 Q22 10 26 -4 Q26 13 4 15 Q-20 15 -23 -6Z" fill={c.woolShade} /><path d="M-10 0 Q0 -6 10 0 Q6 9 -4 8 Q-10 6 -10 0Z" fill={c.woolShade} /><path d="M-8 1 Q0 -4 8 1" fill="none" stroke={c.wool} strokeWidth="1.6" />
  <path d="M12 -26 q-1 -7 4 -5 q2 -5 5 0 q5 -2 4 5Z" fill={c.barn} /><path d="M26 -20 L34 -17 L26 -14Z" fill={c.pumpkin} /><path d="M25 -14 q4 4 0 7 q-3 -3 0 -7Z" fill={c.barn} /><circle cx="21" cy="-20" r="1.9" fill={c.roof} />
</g>
const Sheep = ({ x, y, k = 1, flip, c }) => <g transform={`translate(${x} ${y}) scale(${flip ? -k : k} ${k})`}>
  <ellipse cx={flip ? -8 : 8} cy="26" rx="40" ry="7" fill={c.shade} opacity=".25" /><path d="M-18 10 V25 M-7 12 V27 M10 12 V27 M20 10 V25" stroke={c.roof} strokeWidth="5" strokeLinecap="round" />
  <path d="M-32 2 a11 11 0 0 1 2 -19 a13 13 0 0 1 20 -10 a14 14 0 0 1 22 0 a13 13 0 0 1 17 13 a11 11 0 0 1 -1 19 a12 12 0 0 1 -18 9 a13 13 0 0 1 -20 1 a12 12 0 0 1 -22 -13Z" fill={c.woolShade} /><path d="M-32 0 a11 11 0 0 1 2 -17 a13 13 0 0 1 20 -10 a14 14 0 0 1 22 0 a13 13 0 0 1 15 12 a10 10 0 0 1 -5 15 a12 12 0 0 1 -17 6 a13 13 0 0 1 -19 1 a11 11 0 0 1 -18 -7Z" fill={c.wool} />
  <path d="M-20 -12 q4 -6 9 -2 M-2 -18 q5 -5 9 0 M-14 0 q5 -5 9 0 M6 -4 q5 -5 9 0" fill="none" stroke={c.woolShade} strokeWidth="2" strokeLinecap="round" />
  <ellipse cx="24" cy="-19" rx="7" ry="3.4" fill={c.roof} transform="rotate(20 24 -19)" /><path d="M26 -24 Q38 -30 44 -18 Q48 -6 40 -2 Q30 0 27 -8Z" fill={c.roof} /><path d="M29 -22 Q36 -26 40 -20" fill="none" stroke={c.roofLight} strokeWidth="2.4" strokeLinecap="round" /><circle cx="38" cy="-15" r="2" fill={c.wool} /><circle cx="38.6" cy="-15" r="1" fill={c.shade} /><path d="M23 -22 a7 7 0 0 1 13 -5 a6 6 0 0 1 -5 7Z" fill={c.wool} />
</g>

// The meadow around the field: patches of light, loose grass and flowers, the end
// of the track, a pond on the left and an apple tree on the right. `edge` is how
// far the frame reaches from the middle, in drawing units: an animal or a tree the
// frame would cut in half is left out, and the apple tree moves in to stay whole.
const Lawn = memo(function Lawn({ phase, edge }) {
  const c = SCENE_PALETTES[phase]
  const whole = (x, r) => Math.abs(x - 600) + r <= edge
  const id = `farm-lawn-${phase}`
  return <svg className="farm-lawn" viewBox="0 0 1200 640" focusable="false">
    <defs><radialGradient id={id}><stop offset="0" stopColor={c.light} stopOpacity={phase === 'night' ? .14 : .42} /><stop offset="1" stopColor={c.light} stopOpacity="0" /></radialGradient><radialGradient id={`${id}-dark`}><stop offset="0" stopColor={c.shade} stopOpacity=".22" /><stop offset="1" stopColor={c.shade} stopOpacity="0" /></radialGradient></defs>
    {[[170, 60, 260, 80], [860, 40, 240, 60], [90, 330, 210, 70], [1080, 300, 230, 80], [520, 430, 300, 70], [-260, 180, 240, 90], [1460, 170, 240, 90]].map(([x, y, rx, ry]) => <ellipse key={x} cx={x} cy={y} rx={rx} ry={ry} fill={`url(#${id})`} />)}
    {[[60, 190, 220, 60], [1130, 170, 210, 60], [330, 400, 260, 70], [900, 430, 280, 70]].map(([x, y, rx, ry]) => <ellipse key={x} cx={x} cy={y} rx={rx} ry={ry} fill={`url(#${id}-dark)`} />)}
    <path d="M468 -1 Q486 40 506 90 H574 Q540 40 524 -1Z" fill={c.pathShade} /><path d="M473 -1 Q492 40 512 90 H566 Q534 40 517 -1Z" fill={c.path} /><g fill={c.pathShade}><ellipse cx="500" cy="18" rx="5" ry="1.8" /><ellipse cx="518" cy="42" rx="6" ry="2" /><ellipse cx="530" cy="66" rx="5" ry="2" /></g>
    <g fill={c.tuft} opacity=".35">{CLOVER.map(([x, y, k], n) => <g key={n} transform={`translate(${x} ${y}) scale(${k})`}><ellipse rx="13" ry="4" /><ellipse cx="11" cy="4" rx="9" ry="3" /><ellipse cx="-9" cy="4" rx="7" ry="2.6" /></g>)}</g>
    <g stroke={c.tuft} strokeWidth="2" strokeLinecap="round" fill="none">{GRASS.map(([x, y, k], n) => <path key={n} transform={`translate(${x} ${y}) scale(${k})`} d={BLADES} />)}</g>
    {BLOOMS.map(([x, y, k], n) => <g key={n} transform={`translate(${x} ${y}) scale(${k * 1.15})`}><path d="M0 0 V8 M0 6 q3 -3 5 -3" stroke={c.tuft} strokeWidth="1.5" fill="none" /><g fill={n % 3 === 0 ? c.trim : n % 3 === 1 ? c.flower : c.hay}>{[0, 72, 144, 216, 288].map(a => <ellipse key={a} cy="-3" rx="2" ry="2.8" transform={`rotate(${a})`} />)}</g><circle r="1.6" fill={n % 3 === 2 ? c.hayShade : c.flowerEye} /></g>)}
    <g transform="translate(262 78)">
      <ellipse cx="3" cy="4" rx="96" ry="34" fill={c.shade} opacity=".18" /><ellipse rx="93" ry="32" fill={c.pathShade} /><ellipse cy="-1" rx="91" ry="30" fill={c.path} /><ellipse cy="2" rx="82" ry="25" fill={c.shade} opacity=".3" /><ellipse cy="4" rx="80" ry="22.5" fill={c.water} />
      <path d="M-62 -2 Q-30 -13 6 -12 M-40 6 h26 M10 14 h34 M-2 -3 h18" stroke={c.waterLight} strokeWidth="2.6" strokeLinecap="round" fill="none" opacity=".85" />
      <g><ellipse cx="36" cy="4" rx="13" ry="5" fill={c.treeShade} /><path d="M36 3 L24 0 A13 5 0 1 1 27 6Z" fill={c.tree} /><ellipse cx="54" cy="10" rx="9" ry="3.6" fill={c.tree} /><g transform="translate(37 0)">{[-40, 0, 40].map(a => <ellipse key={a} cy="-4" rx="2.4" ry="5" fill={c.flower} transform={`rotate(${a})`} />)}<circle cy="-1" r="1.6" fill={c.flowerEye} /></g></g>
      {[[-78, 14], [-64, 21], [72, 18]].map(([x, y]) => <g key={x} transform={`translate(${x} ${y})`} fill="none" strokeLinecap="round"><path d="M0 0 Q-2 -20 -8 -30 M2 0 Q4 -18 3 -36 M4 0 Q8 -14 14 -24" stroke={c.treeShade} strokeWidth="3" /><path d="M3 -30 V-40" stroke={c.woodShade} strokeWidth="5" /></g>)}
      {[[-34, 28, 9], [-14, 31, 7], [8, 30, 10], [48, 25, 8]].map(([x, y, r]) => <g key={x}><ellipse cx={x} cy={y} rx={r} ry={r * .6} fill={c.stoneShade} /><ellipse cx={x - 1} cy={y - 1.4} rx={r * .82} ry={r * .42} fill={c.stone} /><ellipse cx={x - 2} cy={y - 2.4} rx={r * .4} ry={r * .16} fill={c.stoneLight} /></g>)}
    </g>
    <BigTree x={Math.min(985, 500 + edge)} y={96} c={c} apples />{[[-215, 92, .95], [1420, 120, 1.05]].filter(([x,, k]) => whole(x, 112 * k)).map(([x, y, k]) => <BigTree key={x} x={x} y={y} k={k} c={c} />)}
    {[[66, 194, 1], [138, 216, .8, true]].filter(([x,, k]) => whole(x, 36 * k)).map(([x, y, k, flip]) => <Hen key={x} x={x} y={y} k={k} flip={flip} c={c} />)}{[[94, 224], [112, 240], [34, 220]].filter(([x]) => whole(x, 14)).map(([x, y]) => <g key={x} transform={`translate(${x} ${y})`}><ellipse cx="3" cy="6" rx="8" ry="2.4" fill={c.shade} opacity=".25" /><ellipse rx="7" ry="6" fill={c.hay} /><circle cx="5" cy="-6" r="4.4" fill={c.hay} /><path d="M9 -6 l4 1.4 l-4 1.6Z" fill={c.pumpkin} /><circle cx="6.4" cy="-7" r=".9" fill={c.roof} /><path d="M-4 0 q4 4 7 0" fill="none" stroke={c.hayShade} strokeWidth="1.4" /></g>)}
    {[[1096, 204, 1], [1206, 226, .85, true], [-165, 214, 1], [1396, 232, .95, true]].filter(([x,, k]) => whole(x, 50 * k)).map(([x, y, k, flip]) => <Sheep key={x} x={x} y={y} k={k} flip={flip} c={c} />)}
    {[[66, 150, 1.5, true], [1236, 150, 1.6]].filter(([x,, k]) => whole(x, 28 * k)).map(([x, y, k, bloom]) => <Bush key={x} x={x} y={y} k={k} c={c} bloom={bloom} />)}<Bush x={402} y={16} k={1.1} c={c} bloom /><Bush x={760} y={14} k={1.2} c={c} /><Bush x={800} y={20} k={.9} c={c} bloom />
    {phase === 'night' && <g className="farm-fireflies" fill="#fff0a0">{[[150, 130], [330, 150], [400, 60], [800, 80], [880, 150], [1060, 200], [90, 260], [1130, 300], [250, 330], [960, 340]].map(([x, y], n) => <g key={x} style={{ '--n': n }}><circle cx={x} cy={y} r="7" opacity=".22" /><circle cx={x} cy={y} r="2.4" /></g>)}</g>}
  </svg>
})

const Bale = ({ x, y, k = 1, c }) => <g transform={`translate(${x} ${y}) scale(${k})`}>
  <path d="M0 0 L12 -13 H66 L54 0Z" fill={c.hay} /><path d="M3 -1 L14 -12 H64" fill="none" stroke={c.light} strokeWidth="2" opacity=".7" /><path d="M54 0 L66 -13 V20 L54 36Z" fill={c.hayShade} /><rect width="54" height="36" rx="2" fill={c.hay} /><rect y="22" width="54" height="14" rx="2" fill={c.hayShade} opacity=".45" />
  <path d="M4 7 h9 M20 5 h12 M38 9 h10 M8 15 h13 M28 17 h9 M43 19 h7 M5 25 h10 M22 28 h14 M41 30 h8" stroke={c.hayShade} strokeWidth="1.8" strokeLinecap="round" /><path d="M14 0 V36 L14 0 L26 -13 M40 0 V36 L40 0 L52 -13" stroke={c.barnShade} strokeWidth="2.4" fill="none" />
</g>

// Things standing on the grass in front of the field, one group in each lower corner.
const Props = memo(function Props({ phase, side }) {
  const c = SCENE_PALETTES[phase]
  return <svg className={`farm-props farm-props--${side}`} viewBox="0 0 190 250" focusable="false">
    {side === 'left' ? <>
      <ellipse cx="108" cy="233" rx="80" ry="11" fill={c.shade} opacity=".25" />
      <Bale x={8} y={186} c={c} /><Bale x={22} y={150} k={.92} c={c} />
      {/* Scarecrow */}
      <rect x="96" y="100" width="8" height="134" rx="2" fill={c.woodShade} /><rect x="96" y="100" width="3" height="134" rx="1.5" fill={c.wood} />
      <path d="M46 122 l-13 -6 M46 126 l-14 2 M47 130 l-11 9 M154 122 l13 -6 M154 126 l14 2 M153 130 l11 9" stroke={c.hay} strokeWidth="3.4" strokeLinecap="round" />
      <path d="M46 117 L80 110 H120 L154 117 V135 L124 134 L130 184 Q100 192 70 184 L76 134 L46 135Z" fill={c.barn} /><path d="M108 110 H120 L154 117 V135 L124 134 L130 184 Q121 187 111 188Z" fill={c.barnShade} /><path d="M78 114 L73 180" stroke={c.light} strokeWidth="3" opacity=".3" strokeLinecap="round" />
      <path d="M88 111 L84 187 M116 111 L119 186 M73 150 H127 M71 168 H129 M60 115 V134 M140 115 V134" stroke={c.trim} strokeWidth="1.8" opacity=".4" /><path d="M84 154 h16 v14 h-16Z" fill={c.hay} /><path d="M84 154 h16 v14 h-16Z" fill="none" stroke={c.woodShade} strokeWidth="1.4" strokeDasharray="3 2.4" />
      <path d="M71 184 l-4 12 M79 187 l-3 12 M88 188 l-1 13 M112 188 l1 13 M121 187 l3 12 M129 184 l4 12" stroke={c.hay} strokeWidth="3.4" strokeLinecap="round" /><path d="M82 110 Q100 122 118 110 L114 104 H86Z" fill={c.hayShade} />
      <circle cx="100" cy="88" r="21" fill={c.trim} /><path d="M108 69 A21 21 0 0 1 108 107 A26 26 0 0 0 108 69Z" fill={c.shade} opacity=".2" /><g fill={c.roof}><circle cx="92" cy="87" r="3.2" /><circle cx="107" cy="87" r="3.2" /></g><g fill={c.flower} opacity=".8"><circle cx="86" cy="95" r="3.4" /><circle cx="113" cy="95" r="3.4" /></g><path d="M92 97 q8 8 16 0" fill="none" stroke={c.roof} strokeWidth="2.2" strokeLinecap="round" /><path d="M97 90 h7 l-3.5 5Z" fill={c.pumpkin} /><g fill={c.wool}><circle cx="91.2" cy="86" r="1" /><circle cx="106.2" cy="86" r="1" /></g>
      <ellipse cx="100" cy="75" rx="39" ry="9.5" fill={c.hayShade} /><ellipse cx="99" cy="73" rx="37.5" ry="8" fill={c.hay} /><path d="M78 73 Q80 44 94 42 Q104 38 112 46 Q121 52 122 73 Q100 81 78 73Z" fill={c.hay} /><path d="M109 44 Q121 50 122 73 Q116 76 108 77 Q113 58 109 44Z" fill={c.hayShade} /><path d="M78.5 66 Q100 74 121.5 66 L122 73 Q100 81 78 73Z" fill={c.barn} /><path d="M86 62 Q86 50 93 46" fill="none" stroke={c.light} strokeWidth="3" strokeLinecap="round" opacity=".6" />
      {[[138, 218, 1.1], [168, 226, .75]].map(([x, y, k]) => <g key={x} transform={`translate(${x} ${y}) scale(${k})`} fill={c.pumpkin}><ellipse cx="9" rx="9" ry="12" fill={c.pumpkinShade} /><ellipse cx="-9" rx="9" ry="12" /><ellipse rx="9.5" ry="13.5" fill={c.pumpkin} /><path d="M-3 -9 Q-6 0 -3 8" fill="none" stroke={c.light} strokeWidth="2.4" strokeLinecap="round" /><path d="M-2 -12 Q0 -20 6 -21 L7 -17 Q3 -16 3 -12Z" fill={c.treeShade} /></g>)}
    </> : <>
      <ellipse cx="106" cy="231" rx="78" ry="12" fill={c.shade} opacity=".25" />
      {/* Well with a shingled roof */}
      <path d="M48 193 V223 Q92 246 136 223 V193Z" fill={c.stone} /><path d="M104 200 L136 193 V223 Q122 231 104 234Z" fill={c.stoneShade} opacity=".7" />
      <g stroke={c.stoneShade} strokeWidth="2" fill="none"><path d="M48 205 Q92 226 136 205 M48 215 Q92 236 136 215" /><path d="M62 200 v10 M80 205 v10 M100 206 v10 M120 202 v9 M70 213 v10 M91 216 v10 M111 214 v10 M57 219 v7 M80 225 v9 M101 226 v9 M124 219 v8" /></g><path d="M53 209 h6 M72 217 h7 M66 206 h8 M84 211 h8" stroke={c.stoneLight} strokeWidth="2.6" strokeLinecap="round" />
      <ellipse cx="92" cy="193" rx="47" ry="13" fill={c.stoneShade} /><ellipse cx="91.5" cy="191" rx="46" ry="12" fill={c.stoneLight} /><ellipse cx="92" cy="192" rx="36" ry="8.5" fill={c.shade} /><ellipse cx="92" cy="195" rx="31" ry="5.5" fill={c.water} /><path d="M74 194 h14 M96 197 h10" stroke={c.waterLight} strokeWidth="2" strokeLinecap="round" />
      <rect x="50" y="110" width="8" height="84" fill={c.wood} /><rect x="55" y="110" width="3" height="84" fill={c.woodShade} /><rect x="126" y="110" width="8" height="84" fill={c.wood} /><rect x="130" y="110" width="4" height="84" fill={c.woodShade} />
      <rect x="54" y="130" width="76" height="7" rx="3" fill={c.woodShade} /><rect x="54" y="130" width="76" height="3" rx="1.5" fill={c.wood} /><path d="M92 136 V160" stroke={c.hayShade} strokeWidth="2.4" /><path d="M86 129 v9 M92 129 v9 M98 129 v9" stroke={c.hay} strokeWidth="3" /><path d="M81 162 a11 9 0 0 1 22 0" fill="none" stroke={c.stoneShade} strokeWidth="2" /><path d="M80 162 H104 L101 181 Q92 184 83 181Z" fill={c.wood} /><path d="M95 162 H104 L101 181 Q98 183 94 183Z" fill={c.woodShade} /><path d="M81 169 H103" stroke={c.stoneShade} strokeWidth="2" /><ellipse cx="92" cy="162" rx="12" ry="3" fill={c.woodShade} />
      <path d="M34 116 L62 76 H138 L152 116Z" fill={c.roof} /><path d="M34 116 L62 76 H104 L96 116Z" fill={c.roofLight} /><path d="M41 106 H148 M48 96 H145 M55 86 H141 M50 116 l5 -10 M68 116 l3 -10 M86 116 l2 -10 M104 116 v-10 M122 116 l-1 -10 M140 116 l-3 -10 M62 106 l4 -10 M80 106 l2 -10 M98 106 v-10 M116 106 v-10 M133 106 l-2 -10 M70 96 l3 -10 M88 96 l1 -10 M106 96 v-10 M124 96 v-10" stroke={c.shade} strokeWidth="1.5" opacity=".38" fill="none" /><path d="M34 116 H152" stroke={c.woodShade} strokeWidth="4" strokeLinecap="round" /><path d="M61 76 H139" stroke={c.wood} strokeWidth="5" strokeLinecap="round" />
      <Bush x={163} y={226} k={1.25} c={c} bloom />
      <ellipse cx="28" cy="235" rx="24" ry="5" fill={c.shade} opacity=".25" /><path d="M34 216 L52 202 l4 4 L36 226Z" fill={c.canShade} /><ellipse cx="55" cy="203" rx="3" ry="6" transform="rotate(-42 55 203)" fill={c.can} /><path d="M9 210 H35 L37 234 Q22 239 7 234Z" fill={c.can} /><path d="M25 210 H35 L37 234 Q32 236 26 236.500Z" fill={c.canShade} /><ellipse cx="22" cy="210" rx="13" ry="3.6" fill={c.shade} /><path d="M11 208 Q22 186 33 208" fill="none" stroke={c.canShade} strokeWidth="3.6" /><path d="M12 215 V230" stroke={c.light} strokeWidth="2.6" strokeLinecap="round" />
    </>}
  </svg>
})

// Measures the page around the scene. `--scene-rest` is every pixel that is not the
// scene: what stands above it (banner, header, tabs, guide) and below it (note, a
// bar, padding). Neither depends on the scene's height, so this settles at once.
function useSceneRoom(ref) {
  const [edge, setEdge] = useState(1100)
  useLayoutEffect(() => {
    const el = ref.current, page = el.closest('.farm-page'), frame = el.closest('.page-content') || page
    const measure = () => {
      const box = el.getBoundingClientRect()
      if (!box.width) return
      const rest = box.top + window.scrollY + frame.getBoundingClientRect().bottom - box.bottom
      el.style.setProperty('--scene-rest', `${Math.ceil(rest)}px`)
      // The backdrop is 1200 units wide, whatever its size on screen.
      setEdge(Math.floor(box.width * 600 / el.querySelector('.farm-backdrop').getBoundingClientRect().width))
    }
    measure()
    const observer = new ResizeObserver(measure)
    observer.observe(frame); observer.observe(el)
    window.addEventListener('resize', measure)
    return () => { observer.disconnect(); window.removeEventListener('resize', measure) }
  }, [ref])
  return edge
}

export default function FarmScene({ now, children }) {
  const { t } = useI18n()
  const phase = chicagoSkyPhase(now)
  const palette = SCENE_PALETTES[phase]
  const ref = useRef(null)
  const edge = useSceneRoom(ref)
  // Nothing moves while the scene is scrolled out of view.
  useEffect(() => {
    const el = ref.current
    const observer = new IntersectionObserver(([entry]) => el.toggleAttribute('data-offscreen', !entry.isIntersecting))
    observer.observe(el)
    return () => observer.disconnect()
  }, [])
  return <section ref={ref} className={`farm-scene farm-scene--${phase}`} aria-label={t(`farm.scene.${phase}`)} style={{ '--farm-ground': palette.ground, '--farm-ground-low': palette.groundLow }}>
    <div className="farm-scenery" aria-hidden="true"><Backdrop phase={phase} /><Lawn phase={phase} edge={edge} /><Props phase={phase} side="left" /><Props phase={phase} side="right" /></div>
    <div className="farm-field">{children}</div>
  </section>
}
