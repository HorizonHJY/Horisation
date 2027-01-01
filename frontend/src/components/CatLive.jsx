import React, { useEffect, useRef } from 'react'
import { lookOf } from '../lib/cat3d'
import { ONCE, SPEED, mix, poseAt } from '../lib/catClips'
import { catCanvasStyle, paintCat } from './CatCanvas'

/**
 * The cat that lives inside the pet page, with every clip in lib/catClips.js.
 *
 *   <CatLive breed="calico" stage="adult" stageRef={stageRef} size={140} />
 *
 * A single rAF loop drives the state machine (idle, walk, sit, sleep, …), draws the pose and
 * writes `transform` on the wrapper: no layout work per frame. The loop skips while
 * `document.hidden`, holds one still pose under `prefers-reduced-motion: reduce`, and clamps
 * the cat inside its stage.
 *
 * Two cats can share a stage: `at` is where across it one begins, `onPet` hears each tap on it, and
 * only a cat that `follows` walks to where the stage is tapped.
 */
const RESTS = ['idle', 'sit', 'lie']
const TRICKS = ['groom', 'play', 'stretch', 'roll', 'spin', 'pounce', 'meow']
const FRAME_MS = 1000 / 30
const FADE_MS = 280
const SLOW_MS = 14          // average frame time that lowers the resolution; under 70 % of it raises it
const MAX_PX = 64           // canvas pixels per cat unit, at best …
const MIN_PX = 36           // … and at worst, which is also where a cold start begins
const oneOf = (list) => list[Math.floor(Math.random() * list.length)]

export default function CatLive({ breed, stage, stageRef, size = 140, at = 0.5, follows = true, onPet }) {
  const wrapRef = useRef(null)
  const modeRef = useRef('idle')
  // Position in stage pixels (top-left of the cat box).
  const posRef = useRef({ x: 0, y: 0, tx: 0, ty: 0, dir: 1, stageH: 1 })
  const timeRef = useRef({ last: 0, lastInteract: 0, nextDecision: 0 })
  const reducedRef = useRef(false)
  const lookRef = useRef(null)
  const look = lookRef.current ||= lookOf(breed, stage)
  const pace = look.shape.z * look.shape.size     // short legs take short steps
  const canvasRef = useRef(null)
  const drawRef = useRef({ px: MIN_PX, at: 0, ms: SLOW_MS / 2 })
  const unit = size / 3.1                       // CSS pixels per cat unit
  const catW = size * 1.25, catH = catW
  // The loop below lives as long as the cat, so it reads the size from here.
  const boxRef = useRef(null)
  boxRef.current = { catW, catH, unit }

  const setMode = (m) => { modeRef.current = m }

  const applyTransform = () => {
    const p = posRef.current
    if (wrapRef.current) {
      const depth = 0.8 + 0.25 * (p.y + boxRef.current.catH) / p.stageH
      wrapRef.current.style.zIndex = Math.round(p.y)      // the nearer cat is in front
      wrapRef.current.style.transform = `translate3d(${p.x}px, ${p.y}px, 0) scale(${depth})`
    }
  }

  const stageBox = () => {
    const el = stageRef.current
    if (!el) return { w: 400, h: 320 }
    const r = el.getBoundingClientRect()
    return { w: r.width, h: r.height }
  }

  // One frame. A new clip or direction fades in from the last pose drawn.
  const draw = (ts) => {
    const d = drawRef.current, clip = modeRef.current, { dir } = posRef.current
    const still = reducedRef.current
    const px = Math.min(still ? MAX_PX : d.px, boxRef.current.unit * Math.max(1.3, window.devicePixelRatio || 1))
    const key = clip + dir
    if (key !== d.key) { d.key = key; d.since = ts; d.from = d.pose }
    else if (still ? px === d.drawnPx : ts - d.at < FRAME_MS - 4) return
    const age = ts - d.since, k = Math.min(1, age / FADE_MS)
    d.pose = poseAt(clip, still ? 0 : age / 1000, dir)
    if (k < 1 && d.from && !still) d.pose = mix(d.from, d.pose, k * k * (3 - 2 * k))
    d.at = ts
    d.drawnPx = px
    const start = performance.now()
    paintCat(canvasRef.current, d.pose, look, px)
    applyTransform()                            // body and feet move in the same frame
    d.ms += (performance.now() - start - d.ms) * 0.1
    if (d.ms > SLOW_MS) d.px = Math.max(MIN_PX, px * 0.95)
    else if (d.ms < SLOW_MS * 0.7) d.px = Math.min(MAX_PX, px * 1.02)
  }

  const clampTarget = (x, y) => {
    const { w, h } = stageBox()
    const { catW, catH, unit: u } = boxRef.current
    const m = 8, side = u * 0.6      // room for the tail
    posRef.current.stageH = h
    return {
      x: Math.max(side, Math.min(w - catW - side, x)),
      y: Math.max(m, Math.min(h - catH - m, y)),
    }
  }

  const pickRoam = () => {
    const { w, h } = stageBox()
    const { catW, catH } = boxRef.current
    const m = 12
    const nx = m + Math.random() * Math.max(10, w - catW - m * 2)
    const ny = m + Math.random() * Math.max(10, h - catH - m * 2)
    const c = clampTarget(nx, ny)
    const p = posRef.current
    p.tx = c.x
    p.ty = c.y
    p.dir = p.tx > p.x ? 1 : -1
  }

  // Init position and wire up loops.
  useEffect(() => {
    reducedRef.current = typeof window !== 'undefined'
      && window.matchMedia?.('(prefers-reduced-motion: reduce)').matches

    // Start near the centre.
    const { w, h } = stageBox()
    const p = posRef.current
    Object.assign(p, clampTarget(w * at - catW / 2, h / 2 - catH / 2))
    p.tx = p.x
    p.ty = p.y
    applyTransform()

    const now = performance.now()
    timeRef.current.last = now
    timeRef.current.lastInteract = now
    timeRef.current.nextDecision = now + 1500

    let rafId = 0
    let shown = true                            // no drawing while the stage is scrolled away
    const io = 'IntersectionObserver' in window
      ? new IntersectionObserver(([e]) => { shown = e.isIntersecting }) : null
    if (stageRef.current) io?.observe(stageRef.current)
    const tick = (ts) => {
      const t = timeRef.current
      const dt = Math.min(60, ts - t.last)
      t.last = ts
      if (!document.hidden) {
        const curMode = modeRef.current

        if (SPEED[curMode] && !reducedRef.current) {
          const pp = posRef.current
          const dx = pp.tx - pp.x
          const dy = pp.ty - pp.y
          const dist = Math.hypot(dx, dy)
          const speed = SPEED[curMode] * pace * boxRef.current.unit // px/s
          const step = speed * dt / 1000
          if (dist < step + 0.5) {
            pp.x = pp.tx; pp.y = pp.ty
            setMode(Math.random() < 0.4 ? 'sit' : 'idle')
            t.nextDecision = ts + 2500 + Math.random() * 4500
          } else {
            pp.x += dx / dist * step
            pp.y += dy / dist * step
            pp.dir = dx >= 0 ? 1 : -1
          }
        }

        if (ts >= t.nextDecision) {
          const sinceTouch = ts - t.lastInteract
          if (reducedRef.current) {
            setMode('idle')
            t.nextDecision = ts + 60000
          } else if (sinceTouch > 60000 && curMode !== 'sleep') {
            setMode('sleep')
            t.nextDecision = ts + 8000 + Math.random() * 12000
          } else if (curMode === 'sleep') {
            // wake up eventually
            setMode('stretch')
            t.lastInteract = ts // reset timer so sleep is not immediate
            t.nextDecision = ts + ONCE.stretch * 1000
          } else if (!RESTS.includes(curMode)) {
            // Rest between one trick or walk and the next.
            setMode(oneOf(RESTS))
            t.nextDecision = ts + 2500 + Math.random() * 4000
          } else {
            if (Math.random() < 0.55) {
              pickRoam()
              setMode('walk')
              t.nextDecision = ts + 18000 // safety: give up and re-decide
            } else {
              const trick = oneOf(TRICKS)
              setMode(trick)
              t.nextDecision = ts + ONCE[trick] * 1000
            }
            applyTransform()
          }
        }
        if (shown) draw(ts)
      }
      rafId = requestAnimationFrame(tick)
    }
    rafId = requestAnimationFrame(tick)

    const onVis = () => {
      // When the tab comes back, reset dt so we don't jump.
      if (!document.hidden) timeRef.current.last = performance.now()
    }
    document.addEventListener('visibilitychange', onVis)

    // ResizeObserver: if the stage resizes, keep the cat inside.
    let ro = null
    if (stageRef.current && 'ResizeObserver' in window) {
      ro = new ResizeObserver(() => {
        const c = clampTarget(posRef.current.x, posRef.current.y)
        posRef.current.x = c.x; posRef.current.y = c.y
        posRef.current.tx = c.x; posRef.current.ty = c.y
        applyTransform()
      })
      ro.observe(stageRef.current)
    }

    return () => {
      cancelAnimationFrame(rafId)
      document.removeEventListener('visibilitychange', onVis)
      ro?.disconnect()
      io?.disconnect()
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  // Stage click: walk toward the click point (cat clicks are stopped below).
  useEffect(() => {
    const stage = stageRef.current
    if (!stage || !follows) return
    const onStageClick = (e) => {
      if (reducedRef.current) return
      if (e.target.closest('[data-cat-live]')) return
      const r = stage.getBoundingClientRect()
      const { catW, catH } = boxRef.current
      const x = e.clientX - r.left - catW / 2
      const y = e.clientY - r.top - catH / 2
      const c = clampTarget(x, y)
      const p = posRef.current
      p.tx = c.x; p.ty = c.y
      p.dir = p.tx > p.x ? 1 : -1
      timeRef.current.lastInteract = performance.now()
      timeRef.current.nextDecision = performance.now() + 18000
      setMode(Math.hypot(p.tx - p.x, p.ty - p.y) > 220 ? 'run' : 'walk')
      applyTransform()
    }
    stage.addEventListener('click', onStageClick)
    return () => stage.removeEventListener('click', onStageClick)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [stageRef])

  const onCatPointer = (e) => {
    e.stopPropagation()
    onPet?.()
    if (reducedRef.current) return
    const now = performance.now()
    timeRef.current.lastInteract = now
    const clip = modeRef.current === 'sleep' ? 'stretch' : 'love'   // a sleeping cat wakes up, any other one enjoys it
    setMode(clip)
    timeRef.current.nextDecision = now + ONCE[clip] * 1000
  }

  return (
    <div
      ref={wrapRef}
      data-cat-live="1"
      className="catlive"
      style={{
        position: 'absolute',
        top: 0,
        left: 0,
        width: catW,
        height: catH,
        transformOrigin: '50% 100%',
        willChange: 'transform',
        cursor: 'pointer',
        touchAction: 'manipulation',
      }}
      onClick={onCatPointer}
    >
      <canvas ref={canvasRef} style={catCanvasStyle(unit)} />
    </div>
  )
}
