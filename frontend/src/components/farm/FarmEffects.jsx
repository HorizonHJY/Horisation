import React, { useEffect, useLayoutEffect, useState } from 'react'
import { createPortal } from 'react-dom'
import { Coins, PartyPopper, Sparkles } from 'lucide-react'
import CropArt from './CropArt'

// The accessible status is owned by Farm; these are decorations of that response.
export default function FarmEffects({ effect, plot = false }) {
  if (!effect) return null
  return <div key={effect.id} className={`farm-fx farm-fx--${plot ? 'plot' : 'banner'} farm-fx--${effect.action}`} aria-hidden="true">
    {plot && effect.action === 'uproot' && effect.crop && <><CropArt crop={effect.crop} size={72} stage="growing" ground={false} /><span className="farm-dirt">{[0, 1, 2, 3, 4, 5].map(n => <i key={n} style={{ '--n': n }} />)}</span></>}
    {effect.action === 'sell' && <div className="farm-coin-burst">{[0, 1, 2, 3, 4].map(n => <Coins key={n} size={24} style={{ '--coin': n }} />)}</div>}
    {effect.text && <strong>{effect.text}</strong>}
    {!plot && effect.xp && <span className="farm-xp-banner"><Sparkles size={20} />{effect.xp}</span>}
  </div>
}

/** Fruit leaving a harvested plot for the Warehouse tab. Decoration only: the
 *  stock was already added by the server response that created this effect. */
export function HarvestFlight({ effect }) {
  const [path, setPath] = useState(null)
  useLayoutEffect(() => {
    setPath(null)
    if (effect?.action !== 'harvest' || window.matchMedia('(prefers-reduced-motion: reduce)').matches) return
    const from = document.querySelector(`.farm-land[data-slot="${effect.slot}"]`)?.getBoundingClientRect()
    const to = document.querySelector('[data-farm-tab="warehouse"]')?.getBoundingClientRect()
    if (!from || !to) return
    setPath({ id: effect.id, x: from.left + from.width / 2, y: from.top + from.height * .55, dx: to.left + to.width / 2 - (from.left + from.width / 2), dy: to.top + to.height / 2 - (from.top + from.height * .55) })
  }, [effect])
  // The path belongs to one effect; a cleared or newer effect must not reuse it.
  if (!path || path.id !== effect?.id) return null
  return createPortal(<div key={effect.id} className="farm-flight" aria-hidden="true" style={{ left: path.x, top: path.y, '--dx': `${path.dx}px`, '--dy': `${path.dy}px` }}>
    {[0, 1, 2, 3].map(n => <span key={n} style={{ '--n': n }}><CropArt crop={effect.crop} size={44} ground={false} /></span>)}
  </div>, document.body)
}

/** A short, non-blocking cheer for a level-up or newly unlocked crops. */
export function Celebration({ celebration }) {
  if (!celebration) return null
  return <div key={celebration.id} className="farm-celebrate" aria-hidden="true">
    <span className="farm-confetti">{Array.from({ length: 10 }, (_, n) => <i key={n} style={{ '--n': n }} />)}</span>
    <PartyPopper size={22} />
    {celebration.crops.slice(0, 3).map(crop => <CropArt key={crop} crop={crop} size={40} ground={false} />)}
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
