import React from 'react'
import { art } from '../../lib/farmArt'

// The fruit trees' icons are still drawn here; a picture `icon-mango` or `icon-durian` in src/assets/farm replaces them.
const TREES = {
  mango: <><path d="M60 100 Q57 84 60 68 M60 78 Q50 72 46 64" stroke="#7a5a3a" strokeWidth="6" fill="none" strokeLinecap="round" strokeLinejoin="round" />
    <g fill="#5c9450"><circle cx="60" cy="46" r="23" /><circle cx="40" cy="58" r="17" /><circle cx="80" cy="58" r="17" /></g>
    <g fill="#6fa862" opacity=".8"><ellipse cx="52" cy="38" rx="10" ry="4" transform="rotate(-25 52 38)" /><ellipse cx="74" cy="48" rx="10" ry="4" transform="rotate(25 74 48)" /><ellipse cx="38" cy="56" rx="9" ry="3.6" transform="rotate(-10 38 56)" /></g>
    {[[44, 64, 15], [60, 56, -10], [76, 66, 15], [62, 72, 0]].map(([x, y, r]) => <g key={x} transform={`rotate(${r} ${x} ${y})`}><ellipse cx={x} cy={y} rx="5.6" ry="7.6" fill="#f0a23c" /><ellipse cx={x + 1.6} cy={y - 2} rx="2.6" ry="3.6" fill="#e2683c" opacity=".75" /></g>)}</>,
  durian: <><path d="M60 100 L60 50" stroke="#7a5a3a" strokeWidth="7" strokeLinecap="round" />
    <g fill="#3f6f45"><ellipse cx="60" cy="70" rx="31" ry="14" /><ellipse cx="60" cy="52" rx="25" ry="13" /><ellipse cx="60" cy="35" rx="17" ry="12" /></g>
    <g fill="#558a5b" opacity=".7"><ellipse cx="50" cy="66" rx="12" ry="4" /><ellipse cx="68" cy="49" rx="10" ry="3.6" /><ellipse cx="57" cy="32" rx="7" ry="3" /></g>
    {[[42, 78, .62], [62, 84, .7], [80, 76, .62]].map(([x, y, s]) => <path key={x} transform={`translate(${x} ${y}) scale(${s})`} d="M0 -13 L5 -8 12 -8 10 -1 15 5 8 9 7 16 0 13 -7 16 -8 9 -15 5 -10 -1 -12 -8 -5 -8Z" fill="#b8b45f" stroke="#6f7036" strokeWidth="1.5" />)}</>,
}

/** A crop's icon: its produce, or the seed `packet` the shop sells. */
export default function CropArt({ crop, size = 96, packet = false }) {
  const seed = packet && art(`seed-${crop}`), src = seed || art(`icon-${crop}`)
  if (src) return <img className="farm-crop" data-crop={crop} src={src} alt="" width={Math.round(size * (seed ? 13 / 18 : 1))} height={size} draggable={false} />
  return <svg className="farm-crop" data-crop={crop} width={size} height={size} viewBox="0 0 120 120" aria-hidden="true" focusable="false">
    {size > 44 && <><ellipse cx="60" cy="101" rx="46" ry="11" fill="#826347" /><path d="M24 101 Q60 89 96 101" fill="none" stroke="#ae8b63" strokeWidth="2" /></>}
    {TREES[crop]}
  </svg>
}
