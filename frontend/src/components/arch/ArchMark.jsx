import React, { useEffect, useId, useState } from 'react'
import { useLocation } from 'react-router-dom'
import { seasonAt } from './season'
import './arch.css'

const layers = {
  spring: () => import('./spring'),
  summer: () => import('./summer'),
  autumn: () => import('./autumn'),
  winter: () => import('./winter'),
}
const header = {
  width: 'clamp(64px, 10vw, 96px)', height: 'auto',
  marginBottom: 'clamp(0.5rem, 2vh, 1.25rem)', color: 'var(--brand-arch)',
}

function current(search, menu) {
  let storage
  try { storage = window.sessionStorage } catch { /* storage blocked */ }
  return seasonAt({ search, storage, login: !menu })
}

function SeasonalMark({ menu, hidden }) {
  const { search } = useLocation()
  const [background, setBackground] = useState(() => typeof document !== 'undefined' && document.hidden)
  const [season, setSeason] = useState(() => current(search, menu))
  const [layer, setLayer] = useState(null)
  const id = useId().replace(/:/g, '')

  useEffect(() => {
    const refresh = () => {
      setBackground(document.hidden)
      if (!document.hidden) setSeason(current(search, menu))
    }
    refresh()
    const timer = setInterval(refresh, 15 * 60 * 1000)
    document.addEventListener('visibilitychange', refresh)
    return () => {
      clearInterval(timer)
      document.removeEventListener('visibilitychange', refresh)
    }
  }, [search, menu])

  useEffect(() => {
    if (!season) return
    let alive = true
    layers[season]().then(mod => {
      if (alive) setLayer({ season, Art: mod.default })
    }, () => { if (alive) setLayer(null) }) // Offline: keep the original mark.
    return () => { alive = false }
  }, [season])

  const Art = layer?.season === season ? layer.Art : null
  return <Mark menu={menu} paused={hidden || background} season={Art && season}>
    {Art && <Art menu={menu} id={id}><Base /></Art>}
  </Mark>
}

function Mark({ menu, paused, season, children }) {
  return (
    <svg viewBox="0 0 160 130" fill="none" xmlns="http://www.w3.org/2000/svg"
         style={menu ? { height: 40, width: 'auto' } : header}
         className="arch-mark" aria-hidden="true" focusable="false"
         data-season={season} data-paused={paused || undefined}>
      {children || <Base />}
    </svg>
  )
}

export default function ArchMark({ slot, hidden }) {
  return slot ? <SeasonalMark menu={slot === 'menu'} hidden={hidden} /> : <Mark />
}

function Base() {
  return (
    <g className="arch-base">
      <path d="M14 118 C14 118 14 34 80 16 C146 34 146 118 146 118 L128 118 C128 118 128 50 80 34 C32 50 32 118 32 118 Z" fill="currentColor"/>
      <path d="M48 118 C48 92 112 92 112 118 Z" fill="currentColor"/>
      <ellipse cx="80" cy="120" rx="66" ry="6" fill="currentColor" opacity="0.15"/>
    </g>
  )
}
