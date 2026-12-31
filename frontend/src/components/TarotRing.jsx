import React, { useEffect, useRef, useState } from 'react'
import { useI18n } from '../i18n'
import astrolabe from '../assets/tarot/astrolabe.webp'
import {
  CARD_PX, OPEN, RIFFLED, STEP_S, clamp, coast, coastAt, frontOf, place, riffle, seats, sizeFor, smooth, unfold,
} from '../lib/tarotRing'

/* Every card of a deck drawn on one canvas: 78 elements that move and change
   their order each frame are what makes a phone stutter. */
const BLEED = 12       // on a phone the ring runs to the frame line of the table
const ABOVE = 56       // canvas above the deck's box, and below it
const BELOW = 36
const TILT = 0.36      // seen from a little above: a card's far edge sits higher
const CLOSE = 2.5      // the ring folds up this much faster than it unfolds
const GAP_S = 0.6      // the time a taken card's place takes to close
const SHADES = 24
const GATHER_WAIT = 0.75   // the turn of the last card: .tarot__flipper

const loose = Array.from({ length: 78 }, (_, i) => {    // a hand-squared pile, the same one every time
  const n = Math.sin((i + 1) * 12.9898) * 43758.5453
  return ((n - Math.floor(n)) - 0.5) * 5.2 * Math.PI / 180
})

function rounded(g, x, y, w, h, r) {     // roundRect() is newer than the oldest Safari we serve
  g.beginPath()
  g.moveTo(x + r, y)
  g.arcTo(x + w, y, x + w, y + h, r); g.arcTo(x + w, y + h, x, y + h, r)
  g.arcTo(x, y + h, x, y, r); g.arcTo(x, y, x + w, y, r)
  g.closePath()
}

function put(g, { el, x, y, w, h }, alpha = 1) {
  if (alpha < 0.01) return
  g.globalAlpha = alpha
  g.drawImage(el, x, y, w, h)
}

/** The pile around the origin, squared up (t = 0) or being riffled. */
function stack(g, { face, shadow }, n, t) {
  for (let i = 0; i < n; i++) {
    const { x, y, rot } = riffle(i, n, t)
    g.save()
    g.translate(x, y - i * 0.13)
    g.rotate(loose[i] + rot * Math.PI / 180)
    if (i === 0 || i === n - 1) put(g, shadow, i ? 0.4 : 1)
    put(g, face)
    g.restore()
  }
}

/** The card, the pile, and their light and shade, each painted once at screen
 *  resolution. Without `back` (it did not load) the card is plain. */
function paintSprites(back, { w, h }, scale) {
  const sprite = (margin, paint) => {
    const el = document.createElement('canvas')
    el.width = Math.ceil((w + 2 * margin) * scale)
    el.height = Math.ceil((h + 2 * margin) * scale)
    const g = el.getContext('2d')
    g.scale(scale, scale)
    g.translate(margin, margin)
    paint(g)
    return { el, x: -w / 2 - margin, y: -h / 2 - margin, w: el.width / scale, h: el.height / scale }
  }
  const line = (g, color, out) => { g.strokeStyle = color; rounded(g, -out, -out, w + 2 * out, h + 2 * out, 7); g.stroke() }
  const cast = (margin, color, dy, blur) => sprite(margin, g => {
    Object.assign(g, { fillStyle: '#281334', shadowColor: color, shadowBlur: blur * scale, shadowOffsetY: dy * scale })
    rounded(g, 1, 1, w - 2, h - 2, 7); g.fill()
  })
  const face = (g) => {
    rounded(g, 0, 0, w, h, 7); g.save(); g.clip()
    g.fillStyle = '#281334'; g.fillRect(0, 0, w, h)
    g.imageSmoothingQuality = 'high'
    if (back) g.drawImage(back, 1, 1, w - 2, h - 2)
    g.restore()
    line(g, 'rgba(216, 175, 116, .6)', -0.5)
  }
  const dark = (g) => { rounded(g, 0, 0, w, h, 7); g.fillStyle = '#0f0a20'; g.fill() }
  const side = (g) => {
    const shade = g.createLinearGradient(0, 0, w, 0)
    shade.addColorStop(0, 'rgba(15, 10, 32, 0)'); shade.addColorStop(1, '#0f0a20')
    rounded(g, 0, 0, w, h, 7); g.fillStyle = shade; g.fill()
  }
  const sprites = {
    face: sprite(2, face),
    lit: sprite(2, g => { face(g); line(g, '#ffda94', 0.5) }),
    glow: cast(36, 'rgba(255, 206, 122, .5)', 0, 22),
    shadow: cast(48, 'rgba(12, 10, 18, .5)', 14, 28),
    dark: sprite(0, dark),
    side: sprite(0, side),
    foot: sprite(0, g => {
      const shade = g.createRadialGradient(w / 2, w / 2, 0, w / 2, w / 2, w / 2)
      shade.addColorStop(0, 'rgba(0, 0, 0, .6)'); shade.addColorStop(1, 'rgba(0, 0, 0, 0)')
      g.fillStyle = shade; g.fillRect(0, 0, w, w)
    }),
  }
  sprites.pile = sprite(72, g => { g.translate(w / 2, h / 2); stack(g, sprites, loose.length, 0) })
  // All but the front card stand at one angle, so a card and its shade are one picture.
  const shades = []
  sprites.shaded = (dim, sideOn) => shades[Math.round(dim * SHADES)] ??= sprite(2, g => {
    g.save(); g.translate(w / 2, h / 2); put(g, sprites.face); g.restore()
    g.globalAlpha = 0.6 * dim; dark(g)
    g.globalAlpha = sideOn; side(g)
  })
  return sprites
}

/** One frame. `ring` is the state kept by the component below. */
function paint(g, ring) {
  const { size, sprites, width, height, scale, t, n, pos, gap, turn, glow } = ring
  const mid = width / 2
  const halo = (y, r, stops) => {
    const light = g.createRadialGradient(mid, y, 0, mid, y, r)
    stops.forEach(([at, color]) => light.addColorStop(at, color))
    g.globalAlpha = 1; g.fillStyle = light; g.fillRect(mid - r, y - r, 2 * r, 2 * r)
  }
  const origin = (x, y, rot = 0, k = 1) => {
    g.setTransform(scale, 0, 0, scale, 0, 0); g.translate(x, y + ABOVE); g.rotate(rot); g.scale(k, k)
  }
  g.setTransform(scale, 0, 0, scale, 0, 0)
  g.globalCompositeOperation = 'source-over'
  g.clearRect(0, 0, width, height)

  if (t < RIFFLED) {                                        // the pile: breathing, or being shuffled
    const breath = ring.awake * (0.5 - Math.cos(ring.clock * 2 * Math.PI / 4.4) / 2)
    halo(size.pile + ABOVE, 112 * size.w / 84, [
      [0, `rgba(255, 218, 148, ${0.24 * breath})`], [0.5, `rgba(255, 218, 148, ${0.08 * breath})`], [1, 'rgba(255, 218, 148, 0)']])
    origin(mid, size.pile, 0, 1 + 0.07 * breath)
    if (t) stack(g, sprites, n, t)
    else put(g, sprites.pile)
    return
  }

  const shown = smooth((t - RIFFLED) / 1.1)
  const moved = smooth((t - RIFFLED) / 0.6)
  const open = turn * smooth((t - RIFFLED - 0.3) / 0.8)
  halo(size.front + ABOVE - 26, 170 * size.w / 84, [
    [0, `rgba(255, 198, 110, ${0.13 * shown})`], [0.5, `rgba(185, 140, 255, ${0.06 * shown})`], [1, 'rgba(185, 140, 255, 0)']])
  const cards = seats(n, pos, gap).map((seat, i) => {
    const u = seat * unfold(seat, n, t)
    return { i, u, ...place(u, n + (gap ? gap.open : 0), size, turn, open) }
  }).filter(c => Math.abs(c.x) < mid + size.w / 2).sort((a, b) => a.z - b.z || a.i - b.i)

  for (const { x, y, s, yaw } of cards) {                   // where they stand on the cloth
    const w = (size.w * Math.cos(yaw) + 28) * s
    origin(mid + x, size.front + y + (size.h / 2 + 3) * s)
    g.globalAlpha = shown * shown
    g.drawImage(sprites.foot.el, 0, 0, size.w * scale, size.w * scale, -w / 2, -9 * s, w, 18 * s)
  }
  for (const { i, u, x, y, s, yaw } of cards) {
    const lit = glow * Math.exp(-((u / 0.42) ** 2))
    const [cos, sin] = [Math.cos(yaw), Math.sin(yaw)]
    const k = s * (1 + 0.03 * lit)
    const dim = Math.min(0.8, (1 - s) * 0.8 + 0.16 * sin * sin + 0.1 * glow * (1 - lit)) * shown
    origin(mid + x, size.front + y + (size.pile - i * 0.13 - size.front) * (1 - moved), loose[i] * (1 - moved))
    g.transform(k * cos, -k * sin * TILT, 0, k, 0, 0)
    put(g, sprites.glow, lit)
    if (sin > 0.05) {                                       // the thin edge that faces you
      const edge = 1.7 * size.w / 84 * sin / cos
      g.globalAlpha = 1 - 1.1 * (1 - s); g.fillStyle = '#b8926a'
      g.fillRect(-size.w / 2 - edge, -size.h / 2 + 3, edge + 1, size.h - 6)
    }
    const sideOn = Math.min(0.92, 0.4 * dim + 0.42 * sin * shown)
    if (shown === 1 && Math.abs(u) >= 1) { put(g, sprites.shaded(dim, sideOn)); continue }
    put(g, sprites.face)
    put(g, sprites.lit, lit)
    put(g, sprites.dark, 0.6 * dim)
    put(g, sprites.side, sideOn)
  }
}

/**
 * The tarot deck as one thing you can handle: a breathing pile you tap to
 * shuffle, then a ring of every card left. A swipe only rolls the ring (another
 * one while it rolls adds to it); the front card is drawn when it is tapped.
 *
 * phase       ready | shuffling | choosing | done, as pages/Tarot.jsx has it
 * onShuffle() the pile was tapped
 * onTake(i, el)  the front card, the i-th of those left, was tapped. True when
 *             it was taken; `el` lies exactly on that card.
 * takeLabel   what the front card says to a screen reader
 *
 * The one button is always the thing to press: the pile, then the front card.
 * Arrow keys roll the ring a card at a time.
 */
export default function TarotRing({ total, phase, onShuffle, onTake, takeLabel, reducedMotion }) {
  const { t } = useI18n()
  const boxRef = useRef(null)
  const canvasRef = useRef(null)
  const [size, setSize] = useState(() => sizeFor(0))
  const ringRef = useRef(null)
  ringRef.current ??= {
    t: 0,                  // where the shuffle is: 0 the pile, OPEN the ring
    n: total, pos: 0, gap: null,
    roll: null, drag: null,
    turn: 1, glow: 0,      // both let go while the ring rolls
    awake: 0, clock: 0, wait: 0, seen: true,
    restart() { Object.assign(this, { fold: false, t: 0, n: total, pos: 0, gap: null, roll: null }) },
    wake() {},
  }
  const ring = ringRef.current
  ring.reducedMotion = reducedMotion

  useEffect(() => {
    if (phase === 'shuffling') {
      ring.fold = ring.seen && ring.t > RIFFLED          // started over: back to the pile first
      if (!ring.fold) ring.restart()
    }
    ring.wait = phase === 'done' && !ring.reducedMotion ? GATHER_WAIT : 0
    ring.phase = phase
    ring.drag = null
    ring.wake()
  }, [ring, phase])

  // ── One frame after another, for as long as something moves ──
  useEffect(() => {
    const g = canvasRef.current.getContext('2d')
    const image = new Image()
    let id = 0
    let last = 0

    const step = (now) => {
      id = 0
      const dt = Math.max(0, now - last) / 1000            // however slow the frames, the page's own timers don't wait
      last = now
      const still = ring.reducedMotion
      const toward = (key, want, s) => {
        ring[key] += (want - ring[key]) * (still ? 1 : 1 - Math.exp(-dt / s))
        if (Math.abs(want - ring[key]) < 0.002) ring[key] = want
        return ring[key] !== want
      }

      // The shuffle, forward or folding up.
      const rest = ring.phase === 'ready' || ring.phase === 'done' ? 0 : OPEN
      const goal = ring.fold ? 0 : rest
      if (ring.wait > 0) ring.wait -= dt
      else if (still) ring.t = goal
      else if (goal) ring.t = Math.min(goal, ring.t + dt)
      else if (ring.t > RIFFLED) ring.t = Math.max(RIFFLED, ring.t - dt * CLOSE)
      else ring.t = 0
      if (ring.fold && !ring.t) ring.restart()

      // The roll.
      const before = ring.pos
      if (ring.roll) {
        ring.roll.at += dt
        ring.pos = still ? ring.roll.to : coastAt(ring.roll, ring.roll.at)
        if (ring.pos === ring.roll.to || ring.roll.at >= ring.roll.s) { ring.pos = ring.roll.to; ring.roll = null }
      }
      if (ring.gap) {
        ring.gap.s += dt
        ring.gap.open = still ? 0 : (1 + Math.cos(Math.PI * clamp(ring.gap.s / GAP_S))) / 2
        if (!ring.gap.open) ring.gap = null
      }
      const speed = ring.drag ? (now - ring.drag.at > 80 ? 0 : Math.abs(ring.drag.v)) : dt ? Math.abs(ring.pos - before) / dt : 0
      const easing = [
        toward('turn', 1 - smooth((speed - 6) / 9), 0.09),
        toward('glow', ring.phase === 'choosing' && ring.t === OPEN ? 1 - smooth((speed - 0.6) / 5) : 0, 0.16),
        toward('awake', ring.phase === 'ready' && !still ? 1 : 0, 0.12),
      ].some(Boolean)
      ring.clock = ring.awake ? ring.clock + dt : 0

      paint(g, ring)
      if (ring.seen && (ring.awake || easing || ring.t !== rest || ring.roll || ring.gap || ring.drag)) id = requestAnimationFrame(step)
    }
    ring.wake = () => {
      if (id || !ring.sprites || !ring.seen) return
      last = performance.now()
      id = requestAnimationFrame(step)
    }

    const fit = () => {
      const room = boxRef.current.clientWidth
      const next = sizeFor(room)
      const scale = Math.min(3, window.devicePixelRatio || 1)
      const same = ring.sprites && ring.size === next && ring.scale === scale
      if (same && ring.room === room) return
      Object.assign(ring, {
        room, size: next, scale,
        width: Math.min(room + 2 * BLEED, next.radius * 2),
        height: next.box + ABOVE + BELOW,
        sprites: same ? ring.sprites : image.complete ? paintSprites(image.naturalWidth ? image : null, next, scale) : null,
      })
      const el = canvasRef.current
      el.width = Math.round(ring.width * scale); el.height = Math.round(ring.height * scale)
      el.style.width = `${ring.width}px`; el.style.height = `${ring.height}px`
      setSize(next)
      ring.wake()
    }
    image.onload = image.onerror = fit
    image.src = astrolabe
    const watch = new ResizeObserver(fit)
    watch.observe(boxRef.current)
    const view = new IntersectionObserver((seen) => { ring.seen = seen.at(-1).isIntersecting; ring.wake() })
    view.observe(canvasRef.current)
    return () => { watch.disconnect(); view.disconnect(); cancelAnimationFrame(id); image.onload = image.onerror = null; ring.wake = () => {} }
  }, [ring])

  // ── The hand ─────────────────────────────────────────────────
  const live = () => phase === 'choosing' && ring.t === OPEN && !ring.fold
  const rollTo = (to) => { ring.roll = { from: ring.pos, to, s: STEP_S, at: 0 }; ring.wake() }

  const onPointerDown = (e) => {
    if (e.button || !e.isPrimary || !live()) return
    // Held, the ring stops. What it was doing counts again if this is one more flick.
    const speed = ring.roll ? (coastAt(ring.roll, ring.roll.at + 0.01) - ring.pos) / 0.01 : 0
    ring.drag = { id: e.pointerId, x0: e.clientX, x: e.clientX, at: e.timeStamp, from: ring.pos, v: 0, speed, since: e.timeStamp }
    ring.spoiled = !!ring.roll && Math.abs(ring.roll.to - ring.pos) > 0.5   // a press that stops the ring is not a tap on a card
    ring.roll = null
  }
  const onPointerMove = (e) => {
    const d = ring.drag
    if (d?.id !== e.pointerId) return
    if (e.pointerType === 'mouse' && !e.buttons) return onPointerEnd(e)
    if (!d.moved) {
      if (Math.abs(e.clientX - d.x0) < 8) return
      d.moved = true
      ring.spoiled = true
      boxRef.current.setPointerCapture(e.pointerId)
    }
    const dt = (e.timeStamp - d.at) / 1000
    if (dt > 0) d.v = d.v * 0.4 + (d.x - e.clientX) / CARD_PX / dt * 0.6
    d.x = e.clientX; d.at = e.timeStamp
    ring.pos = d.from + (d.x0 - e.clientX) / CARD_PX
    ring.wake()
  }
  const onPointerEnd = (e) => {
    const d = ring.drag
    if (d?.id !== e.pointerId) return
    ring.drag = null
    if (!ring.spoiled && Number.isInteger(ring.pos)) return
    let v = e.timeStamp - d.at > 80 ? 0 : d.v                      // held still, then let go: no flick
    if (v * d.speed > 0 && e.timeStamp - d.since < 400) v += d.speed
    ring.roll = { ...coast(ring.pos, e.type === 'pointerup' ? v : 0), at: 0 }
    ring.wake()
  }

  const onPress = (e) => {
    if (phase === 'ready') return onShuffle()
    if (!live() || (e.detail && ring.spoiled)) return             // detail 0: the keyboard
    if (ring.roll?.s > STEP_S) return                             // Enter while it still rolls: not a card you have seen
    if (ring.roll) { ring.pos = ring.roll.to; ring.roll = null }
    const at = frontOf(ring.pos, ring.n)
    if (!onTake(at, e.currentTarget)) return
    ring.n -= 1
    ring.pos = at
    ring.gap = { at, open: 1, s: 0 }
    ring.wake()
  }
  /** A tap beside the front card brings the card that was tapped round to the front. */
  const onBoxClick = (e) => {
    if (e.target.closest('button') || !live() || ring.spoiled) return
    const box = boxRef.current.getBoundingClientRect()
    const x = e.clientX - box.left - box.width / 2
    const by = u => Math.abs(place(u, ring.n, size).x - x)
    const near = seats(ring.n, ring.pos).filter(u => Math.abs(u) < ring.n / 4).sort((a, b) => by(a) - by(b))[0]
    rollTo(Math.round(ring.pos + near))
  }
  const onKeyDown = (e) => {
    const by = { ArrowRight: 1, ArrowLeft: -1 }[e.key]
    if (!by || !live()) return
    e.preventDefault()
    rollTo((ring.roll ? ring.roll.to : Math.round(ring.pos)) + by)
  }

  const ready = phase === 'ready'
  const choosing = phase === 'choosing'
  return (
    <div
      ref={boxRef}
      className={`tarot__deck tarot__deck--${phase}`}
      style={{ height: size.box }}
      data-nodrag
      onPointerDown={onPointerDown}
      onPointerMove={onPointerMove}
      onPointerUp={onPointerEnd}
      onPointerCancel={onPointerEnd}
      onPointerLeave={onPointerEnd}
      onClick={onBoxClick}
    >
      <canvas ref={canvasRef} className="tarot__ring" style={{ top: -ABOVE }} aria-hidden="true" />
      {phase !== 'done' && (
        <button
          type="button"
          className="tarot__grip"
          style={{ width: size.w, height: size.h, top: (choosing ? size.front : size.pile) - size.h / 2 }}
          aria-label={(choosing && takeLabel) || t('tarot.page.shuffleAria')}
          aria-disabled={phase === 'shuffling' || undefined}   // not `disabled`: that drops the keyboard's place
          onClick={onPress}
          onKeyDown={onKeyDown}
        />
      )}
      {ready && (
        <svg
          className="tarot__hint" viewBox="0 0 104 88" width="104" height="88" aria-hidden="true"
          style={{ top: size.pile - 88, marginLeft: size.w / 2 + 16 }}
        >
          <text x="64" y="26" textAnchor="middle">{t('tarot.page.shuffleHint')}</text>
          <path pathLength="1" d="M66 36C62 62 34 78 2 72" />
          <path pathLength="1" d="M11.5 65.5 2 72l8 8.5" />
        </svg>
      )}
    </div>
  )
}
