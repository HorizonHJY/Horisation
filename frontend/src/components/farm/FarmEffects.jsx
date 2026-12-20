import React, { useEffect, useState } from 'react'
import { Coins, Sparkles } from 'lucide-react'
import CropArt from './CropArt'

// The accessible status is owned by Farm; these are decorations of that response.
export default function FarmEffects({ effect, plot = false }) {
  if (!effect) return null
  return <div key={effect.id} className={`farm-fx farm-fx--${plot ? 'plot' : 'banner'} farm-fx--${effect.action}`} aria-hidden="true">
    {plot && effect.crop && <CropArt crop={effect.crop} size={72} stage={effect.action === 'plant' ? 'sprout' : 'ripe'} />}
    {effect.action === 'sell' && <div className="farm-coin-burst">{[0, 1, 2, 3, 4].map(n => <Coins key={n} size={24} style={{ '--coin': n }} />)}</div>}
    <strong>{effect.text}</strong>
    {!plot && effect.xp && <span className="farm-xp-banner"><Sparkles size={20} />{effect.xp}</span>}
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
