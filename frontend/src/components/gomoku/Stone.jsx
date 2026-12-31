import React, { memo } from 'react'
import { rankGradients } from './Rank'

/* One go stone, drawn: slate for black, clamshell for white. The gradients
   live once per page in <StoneDefs>; every stone refers to them. */

const R = 18

export function StoneDefs() {
  return (
    <svg className="gk-defs" width="0" height="0" aria-hidden="true" focusable="false">
      <defs>
        <radialGradient id="gk-black" cx=".36" cy=".28" r=".78">
          <stop offset="0" stopColor="#737b86" />
          <stop offset=".18" stopColor="#474d56" />
          <stop offset=".5" stopColor="#1e2126" />
          <stop offset=".84" stopColor="#0a0b0d" />
          <stop offset="1" stopColor="#23262b" />
        </radialGradient>
        <radialGradient id="gk-white" cx=".36" cy=".28" r=".82">
          <stop offset="0" stopColor="#ffffff" />
          <stop offset=".42" stopColor="#fbf8f1" />
          <stop offset=".74" stopColor="#e6dfd1" />
          <stop offset=".93" stopColor="#c3b8a4" />
          <stop offset="1" stopColor="#dcd3c3" />
        </radialGradient>
        <radialGradient id="gk-glint" cx=".5" cy=".5" r=".5">
          <stop offset="0" stopColor="#fff" stopOpacity=".95" />
          <stop offset=".45" stopColor="#fff" stopOpacity=".38" />
          <stop offset="1" stopColor="#fff" stopOpacity="0" />
        </radialGradient>
        <radialGradient id="gk-bounce" cx=".7" cy=".82" r=".42">
          <stop offset="0" stopColor="#e9b66a" stopOpacity=".42" />
          <stop offset="1" stopColor="#e9b66a" stopOpacity="0" />
        </radialGradient>
        <radialGradient id="gk-shadow" cx=".5" cy=".5" r=".5">
          <stop offset=".55" stopColor="#2a1402" stopOpacity=".62" />
          <stop offset=".8" stopColor="#2a1402" stopOpacity=".26" />
          <stop offset="1" stopColor="#2a1402" stopOpacity="0" />
        </radialGradient>
        {rankGradients}
        <clipPath id="gk-disc"><circle r={R - .6} /></clipPath>
      </defs>
    </svg>
  )
}

/** The stone itself, centred on 0,0. `turn` varies the shell's growth lines. */
export const Stone = memo(function Stone({ color, turn = 0 }) {
  return (
    <>
      <circle r={R} fill={`url(#gk-${color})`} />
      {color === 'white' && (
        <g clipPath="url(#gk-disc)" transform={`rotate(${turn})`} fill="none" stroke="#8f8267" strokeOpacity=".17" strokeWidth=".9">
          <path d="M-20 -9Q0 -15 20 -9M-20 -3Q0 -9 20 -3M-20 3Q0 -3 20 3M-20 9Q0 3 20 9M-20 15Q0 9 20 15" />
        </g>
      )}
      <circle r={R} fill="url(#gk-bounce)" opacity={color === 'black' ? 1 : .6} />
      <ellipse cx="-6" cy="-8.6" rx="7.6" ry="4.6" transform="rotate(-34 -6 -8.6)" fill="url(#gk-glint)" opacity={color === 'black' ? .82 : 1} />
      <circle r={R - .4} fill="none" stroke={color === 'black' ? '#000' : '#94866c'} strokeOpacity=".5" strokeWidth=".7" />
    </>
  )
})

/** A stone beside a name. Decorative: the text next to it names the colour. */
export function StoneIcon({ color, size = 26, className = '' }) {
  return (
    <svg className={`gk-stone-icon ${className}`.trim()} width={size} height={size} viewBox="-21 -20 42 43" aria-hidden="true" focusable="false">
      <ellipse cx="1.5" cy="4" rx="20" ry="18.5" fill="url(#gk-shadow)" />
      <Stone color={color} turn={-18} />
    </svg>
  )
}

/** A turned wooden bowl full of one player's stones. */
const PILE = [[-15, -4], [0, -6], [15, -4], [-22, 0], [-8, 1], [7, 1], [22, 0]]
export function Bowl({ color }) {
  return (
    <svg className="gk-bowl" viewBox="-46 -30 92 72" aria-hidden="true" focusable="false">
      <defs>
        <linearGradient id="gk-bowl-side" x1="0" x2="1">
          <stop offset="0" stopColor="#5b2f17" /><stop offset=".26" stopColor="#a4623a" />
          <stop offset=".42" stopColor="#8a4c2a" /><stop offset="1" stopColor="#35190b" />
        </linearGradient>
        <clipPath id="gk-bowl-mouth"><path d="M-36 -40H36V-2A36 13 0 0 1 -36 -2Z" /></clipPath>
      </defs>
      <ellipse cx="4" cy="34" rx="37" ry="7" fill="url(#gk-shadow)" />
      <path d="M-40 -2C-44 20 -28 36 0 36S44 20 40 -2Z" fill="url(#gk-bowl-side)" />
      <path d="M-41 8C-34 19 34 19 41 8M-37 18C-28 27 28 27 37 18" fill="none" stroke="#2a1206" strokeOpacity=".34" strokeWidth="1.2" />
      <path d="M-31 6C-31 18 -25 26 -17 30" fill="none" stroke="#ffd9ad" strokeOpacity=".36" strokeWidth="3" strokeLinecap="round" />
      <ellipse cy="-2" rx="40" ry="14" fill="#9a5a34" />
      <ellipse cy="-2" rx="36" ry="11.5" fill="#1f0e05" />
      <g clipPath="url(#gk-bowl-mouth)">
        {PILE.map(([x, y], i) => (
          <g key={i} transform={`translate(${x} ${y}) scale(.56 .42)`}><Stone color={color} turn={i * 37} /></g>
        ))}
      </g>
      <path d="M-40 -2A40 14 0 0 0 40 -2" fill="none" stroke="#d99a68" strokeOpacity=".55" strokeWidth="1.4" />
    </svg>
  )
}
