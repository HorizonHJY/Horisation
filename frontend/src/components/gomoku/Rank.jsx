import React from 'react'
import { useI18n } from '../../i18n'

/* A rank is a go stone cut from its own material: struck metal, then cut gems,
   then two carved pieces. Colours run from the light to the dark side. */
const METAL = <><circle r="13.6" fill="none" stroke="#fff" strokeOpacity=".5" strokeWidth="1.1" /><circle r="12.4" fill="none" stroke="#1c0d02" strokeOpacity=".34" strokeWidth="1.2" /></>
const GEM = (
  <g strokeLinejoin="round">
    <path d="M-7 -16.6L-3.7 -9 3.7 -9 7 -16.6A18 18 0 0 0 -7 -16.6ZM-16.6 -7L-9 -3.7 -3.7 -9 -7 -16.6A18 18 0 0 0 -16.6 -7Z" fill="#fff" fillOpacity=".34" />
    <path d="M16.6 7L9 3.7 3.7 9 7 16.6A18 18 0 0 0 16.6 7ZM-7 16.6L-3.7 9 3.7 9 7 16.6A18 18 0 0 1 -7 16.6Z" fill="#04101a" fillOpacity=".26" />
    <path d="M-3.7 -9H3.7L9 -3.7V3.7L3.7 9H-3.7L-9 3.7V-3.7ZM-3.7 -9L-7 -16.6M3.7 -9L7 -16.6M9 -3.7L16.6 -7M9 3.7L16.6 7M3.7 9L7 16.6M-3.7 9L-7 16.6M-9 3.7L-16.6 7M-9 -3.7L-16.6 -7" fill="none" stroke="#fff" strokeOpacity=".55" strokeWidth=".9" />
  </g>
)
const RANKS = {
  bronze: [['#f0bd8e', '#b87343', '#6d3717'], METAL],
  silver: [['#ffffff', '#b9c0c7', '#666f79'], METAL],
  gold: [['#fff0b0', '#dfab3a', '#8b5a0c'], METAL],
  platinum: [['#f2fffc', '#8fc3c0', '#33686c'], GEM],
  emerald: [['#b9f5cf', '#2f9d68', '#0a4a31'], GEM],
  diamond: [['#eaf6ff', '#6fa9e6', '#27519c'], GEM],
  master: [['#e9c8f7', '#8a4fb0', '#3d1a5b'], <><circle r="14.2" fill="none" stroke="#f2d58a" strokeWidth="1.5" /><path d="M0 -11L2.6 -2.6 11 0 2.6 2.6 0 11 -2.6 2.6 -11 0 -2.6 -2.6Z" fill="#fdeec0" stroke="#6b4310" strokeOpacity=".5" strokeWidth=".7" /></>],
  king: [['#ff9c7d', '#c22f1f', '#650f0c'], <><circle r="15.2" fill="none" stroke="#f5cd6a" strokeWidth="2.4" /><path d="M-9 6.4L-10.4 -4.6 -4.7 -.4 0 -8.6 4.7 -.4 10.4 -4.6 9 6.4Z" fill="#ffe29a" stroke="#6b2a08" strokeOpacity=".6" strokeWidth=".8" strokeLinejoin="round" /></>],
}

/** Once per page, inside <StoneDefs>. */
export const rankGradients = Object.entries(RANKS).map(([rank, [[light, body, dark]]]) => (
  <radialGradient key={rank} id={`gk-rank-${rank}`} cx=".34" cy=".26" r=".86">
    <stop offset="0" stopColor={light} /><stop offset=".45" stopColor={body} /><stop offset="1" stopColor={dark} />
  </radialGradient>
))

export function RankStone({ rank, size = 18 }) {
  return (
    <svg className="gk-rank__stone" width={size} height={size} viewBox="-20 -20 40 42" aria-hidden="true" focusable="false">
      <ellipse cx="1" cy="3" rx="19" ry="18" fill="url(#gk-shadow)" />
      <circle r="18" fill={`url(#gk-rank-${rank})`} />
      {RANKS[rank][1]}
      <ellipse cx="-6" cy="-9" rx="7" ry="4" transform="rotate(-34 -6 -9)" fill="url(#gk-glint)" opacity=".8" />
      <circle r="17.6" fill="none" stroke="#1c0d02" strokeOpacity=".45" strokeWidth=".8" />
    </svg>
  )
}

/** Stone and name of a person's rank. Nothing for someone without one: the computer, an empty seat. */
export function Rank({ person, size }) {
  const { t } = useI18n()
  if (!person?.rank) return null
  return <span className="gk-rank" data-rank={person.rank}><RankStone rank={person.rank} size={size} />{t(`games.gomoku.online.rank.${person.rank}`)}</span>
}

/** Ranked, casual, or ranked between two who cannot win points from each other. */
export function Mode({ room }) {
  const { t } = useI18n()
  if (!room.mode) return null
  return (
    <span className={`gk-mode is-${room.mode}`} data-mode={room.mode}>
      {t(room.mode === 'ranked' && room.counts === false ? 'games.gomoku.online.noPoints' : `games.gomoku.online.mode.${room.mode}`)}
    </span>
  )
}

export const signed = n => `${n < 0 ? '−' : '+'}${Math.abs(n)}`
