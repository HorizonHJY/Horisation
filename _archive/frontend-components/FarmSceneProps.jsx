// Archived 2026-12-24 from frontend/src/components/farm/FarmScene.jsx: the scarecrow with hay bales (left)
// and the well with a watering can (right) that stood in the lower corners of the farm scene. Removed on
// Horizon's request; the corners now belong to the animals. Colours came from SCENE_PALETTES (`can` and
// `canShade` were #76a9bf / #4f8198 by day, #8295ab / #57677f at dusk, #4d6b8c / #334a68 at night).
// CSS that placed them: .farm-props { position: absolute; bottom: 4px; width: 25%; max-width: 150px; height: auto }
// .farm-props--left { left: 1.5% } .farm-props--right { right: 1.5% }; desktop: height calc(var(--scene-h) * .37), bottom 14px, 3% from the side.
import React, { memo } from 'react'
import { SCENE_PALETTES } from '../../frontend/src/components/farm/FarmScene'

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

