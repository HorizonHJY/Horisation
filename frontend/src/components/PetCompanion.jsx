import React, { useEffect, useRef } from 'react'
import { useLocation } from 'react-router-dom'
import { LOOKS, lookOf, render } from '../lib/cat3d'
import { mix, poseAt } from '../lib/catClips'
import { useSetting } from '../lib/displaySettings'
import { useMyPet } from '../lib/myPet'
import { advance, newCat, place, stepOf } from '../lib/petRounds'
import { catCanvasStyle, putCat } from './CatCanvas'
import './PetCompanion.css'

/**
 * A member's own cat, out in the shell.
 *
 *   <PetCompanion spot="nav" user={user} />      // on the navigation bar: Sidebar, GlassDock
 *   <PetCompanion spot="topbar" user={user} />   // in the top bar
 *
 * One cat shared by both lanes, so it is never in two places; lib/petRounds.js says what it does.
 * Decoration only: hidden from assistive technology, no pointer events. Nothing at all for a
 * guest, a member without a cat or one who switched roaming off on /pet, and on /pet itself,
 * where the cat is. Each one stands inside a HolidayDecor: a holiday theme keeps the cat home.
 */
const UNIT = 13                // CSS px per cat unit: about 40 px tall on its feet
const MIN_WIDTH = UNIT * 6     // a shorter lane has no room to run
const LEAP = 44                // px from the end of the bar where it takes off
const RUN_MS = 1000 / 30, NAP_MS = 1000 / 10, WAIT_MS = 500
// The clips that repeat, as seconds and frames a round. Each frame is drawn once and
// kept while it lasts, so a cat asleep on every page costs next to nothing.
const LOOP = { sleep: [3.6, 36], run: [0.42, 14] }
const FADE_S = { sleep: 0.9, stretch: 0.5 }

const cat = newCat()
const lanes = {}               // spot → can the cat be there right now

function Lane({ spot, breed, stage }) {
  const trackRef = useRef(null), boxRef = useRef(null), canvasRef = useRef(null)

  useEffect(() => {
    const track = trackRef.current, box = boxRef.current
    const look = lookOf(breed, stage), pace = look.shape.z * look.shape.size
    const still = window.matchMedia('(prefers-reduced-motion: reduce)')
    const kept = new Map()
    let timer = 0, frame = 0, last = 0, key = '', from = null, pose = null

    // A closed sidebar and a dock that stepped aside are inert. Standing still, the cat only naps.
    const open = () => !track.closest('[inert]') && track.clientWidth >= MIN_WIDTH && !(still.matches && spot === 'topbar')
    lanes[spot] = open

    // One frame; returns how long to wait for the next one.
    const draw = (dt) => {
      if (cat.spot !== spot && !lanes[cat.spot]?.() && open()) place(cat, spot)
      const alone = !lanes[spot === 'nav' ? 'topbar' : 'nav']?.()
      if (cat.spot === spot && open()) {
        if (still.matches) place(cat, spot)
        else advance(cat, dt, { width: track.clientWidth / UNIT, pace, alone })
      }
      const here = cat.spot === spot && open()
      box.style.visibility = here ? '' : 'hidden'
      if (!here) { pose = null; return WAIT_MS }

      const { clip } = stepOf(cat, alone), w = track.clientWidth, x = cat.x * w
      if (key !== clip + cat.dir) { key = clip + cat.dir; from = pose; kept.clear() }
      const [s, n] = LOOP[clip] || [], i = Math.floor((cat.age % s) / s * n)
      const now = poseAt(clip, still.matches ? 1.2 : s ? i * s / n : cat.age, cat.dir), k = cat.age / (FADE_S[clip] || 0.28)
      const fading = from && k < 1 && !still.matches, px = UNIT * Math.min(3, Math.max(2, window.devicePixelRatio || 1))
      pose = fading ? mix(from, now, k * k * (3 - 2 * k)) : now
      const id = !fading && s && !still.matches && `${i} ${px}`
      let image = kept.get(id)
      if (!image) {
        image = render(pose, look, px)
        if (id) kept.set(id, image = { ...image, data: image.data.slice() })   // the renderer reuses its pixels
      }
      putCat(canvasRef.current, image)
      const end = Math.min(x, w - x)            // the bar on a phone has round ends: leap off them
      const y = spot === 'nav' && end < LEAP ? Math.sin((LEAP - end) / LEAP * Math.PI / 2) * UNIT : 0
      box.style.transform = `translate3d(${x}px, ${-y}px, 0)`
      return still.matches ? WAIT_MS : clip === 'sleep' && k >= 1 ? NAP_MS : RUN_MS
    }

    // No frames arrive while the page is hidden, so the cat waits too.
    const tick = (ts) => {
      const wait = draw(Math.min(0.2, (ts - last) / 1000))
      last = ts
      timer = setTimeout(() => { frame = requestAnimationFrame(tick) }, wait - 8)
    }
    frame = requestAnimationFrame((ts) => { last = ts; tick(ts) })
    return () => {
      clearTimeout(timer)
      cancelAnimationFrame(frame)
      if (lanes[spot] === open) delete lanes[spot]
    }
  }, [spot, breed, stage])

  return (
    <div className={`pet-lane pet-lane--${spot}`} ref={trackRef} aria-hidden="true">
      <div className="pet-lane__cat" ref={boxRef} style={{ visibility: 'hidden' }}>
        <canvas ref={canvasRef} style={catCanvasStyle(UNIT)} />
      </div>
    </div>
  )
}

export default function PetCompanion({ spot, user }) {
  const { pathname } = useLocation()
  const [roam] = useSetting('pet_roam')
  const pet = useMyPet(roam === 'on' ? user?.username : null, pathname)
  if (!pet || !LOOKS[pet.breed] || pathname === '/pet') return null
  return <Lane spot={spot} breed={pet.breed} stage={pet.stage} />
}
