import React, { useEffect, useState } from 'react'
import { createPortal } from 'react-dom'
import { Coins, PartyPopper, Sparkles } from 'lucide-react'
import { plantArt } from '../../lib/farmArt'
import CropArt from './CropArt'
import TreeArt from './TreeArt'

// The accessible status is owned by Farm; these are decorations of that response.
const Plant = ({ crop }) => { const src = plantArt(crop, 'growing'); return src ? <img src={src} alt="" /> : <TreeArt crop={crop} stage="growing" /> }
export default function FarmEffects({ effect, plot = false }) {
  if (!effect || (!plot && !effect.text && !effect.xp)) return null
  return <div key={effect.id} className={`farm-fx farm-fx--${plot ? 'plot' : 'banner'} farm-fx--${effect.action}`} aria-hidden="true">
    {plot && effect.action === 'uproot' && effect.crop && <><Plant crop={effect.crop} /><span className="farm-dirt">{[0, 1, 2, 3, 4, 5].map(n => <i key={n} style={{ '--n': n }} />)}</span></>}
    {plot && effect.action === 'help' && <span className="farm-feed">{[0, 1, 2, 3, 4, 5, 6, 7].map(n => <i key={n} style={{ '--n': n }} />)}</span>}
    {effect.action === 'sell' && <div className="farm-coin-burst">{[0, 1, 2, 3, 4].map(n => <Coins key={n} size={24} style={{ '--coin': n }} />)}</div>}
    {effect.text && <strong>{effect.text}</strong>}
    {!plot && effect.xp && <span className="farm-xp-banner"><Sparkles size={20} />{effect.xp}</span>}
  </div>
}

/** Fruit leaving a harvested plot for the Warehouse tab. Decoration only: the
 *  stock was already added by the server response that created this effect.
 *  A batch (`effect.from`) sends one fruit per plot, from six plots at most. */
export function HarvestFlight({ effect }) {
  const [flight, setFlight] = useState(null)
  useEffect(() => { // after the summary has scrolled itself into view, so the path is measured on the final page
    setFlight(null)
    if (effect?.action !== 'harvest' || window.matchMedia('(prefers-reduced-motion: reduce)').matches) return
    const to = document.querySelector('.farm-ui [data-tab="warehouse"]')?.getBoundingClientRect()
    if (!to) return
    const sources = effect.from ? effect.from.slice(0, 6) : Array(4).fill({ slot: effect.slot, crop: effect.crop })
    setFlight({ id: effect.id, paths: sources.flatMap(({ slot, crop }) => {
      const from = document.querySelector(`.farm-land[data-slot="${slot}"]`)?.getBoundingClientRect()
      if (!from) return []
      const x = from.left + from.width / 2, y = from.top + from.height * .55
      return [{ crop, x, y, dx: to.left + to.width / 2 - x, dy: to.top + to.height / 2 - y }]
    }) })
  }, [effect])
  // The path belongs to one effect; a cleared or newer effect must not reuse it.
  if (!flight || flight.id !== effect?.id) return null
  return createPortal(<div key={effect.id} className="farm-flight" aria-hidden="true" style={{ left: 0, top: 0 }}>
    {flight.paths.map((path, n) => <span key={n} style={{ left: path.x - 22, top: path.y - 22, '--n': n, '--dx': `${path.dx}px`, '--dy': `${path.dy}px` }}><CropArt crop={path.crop} size={44} /></span>)}
  </div>, document.body)
}

/** A short, non-blocking cheer for a level-up or newly unlocked crops. */
export function Celebration({ celebration }) {
  if (!celebration) return null
  return <div key={celebration.id} className="farm-celebrate" aria-hidden="true">
    <span className="farm-confetti">{Array.from({ length: 10 }, (_, n) => <i key={n} style={{ '--n': n }} />)}</span>
    <PartyPopper size={22} />
    {celebration.crops.slice(0, 3).map(crop => <CropArt key={crop} crop={crop} size={40} />)}
    <strong>{celebration.text}</strong>
  </div>
}

// The real balance is always exposed; interpolation is decorative and sell-only.
export function WalletCoins({ coins, effect, label }) {
  const [display, setDisplay] = useState(coins)
  useEffect(() => {
    const media = window.matchMedia('(prefers-reduced-motion: reduce)')
    if (effect?.action !== 'sell' || effect.toCoins !== coins || media.matches) { setDisplay(coins); return }
    let frame
    const start = performance.now()
    const tick = time => {
      const progress = Math.min(1, (time - start) / 650)
      setDisplay(Math.round(effect.fromCoins + (coins - effect.fromCoins) * progress))
      if (progress < 1) frame = requestAnimationFrame(tick)
    }
    const finish = () => { cancelAnimationFrame(frame); setDisplay(coins) }
    media.addEventListener('change', finish)
    frame = requestAnimationFrame(tick)
    return () => { cancelAnimationFrame(frame); media.removeEventListener('change', finish) }
  }, [coins, effect])
  return <strong><span className="visually-hidden">{label(coins)}</span><span aria-hidden="true">{label(effect?.action === 'sell' ? display : coins)}</span></strong>
}
