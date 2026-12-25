import React, { useEffect, useRef } from 'react'
import DockItem from './DockItem'
import { easeSettle, nearestTurn, restingOffset, ringDistance, ringTwin, ringVisible } from '../lib/dockRing'

const SETTLE_MS = 420
const DRAG_START = 6   // px before a press counts as a drag

const calm = () => window.matchMedia('(prefers-reduced-motion: reduce)').matches
const placeOf = (d, n) => ({
  transform: `translateX(${(d * 100).toFixed(2)}%)`,
  visibility: ringVisible(d, n) ? '' : 'hidden',   // '' keeps the bar's own when it steps aside
})

/**
 * Layout A: the pages sit on a loop and the current one is always brought to
 * the middle. Dragging turns the loop to look around; letting go only settles
 * it on a whole slot. Nothing opens until a page is tapped.
 *
 * Every page is drawn twice (see `ringTwin`), so the loop has no seam at the
 * edges of the bar. Positions are written straight to the nodes: a drag
 * renders nothing.
 */
export default function DockRing({ items, activeIndex, counts, away, onPick }) {
  const n = items.length
  const ring = useRef(null)
  const nodes = useRef([])
  const twins = useRef([])
  const offset = useRef(activeIndex)
  const frame = useRef(0)
  const drag = useRef(null)
  const dragged = useRef(false)

  const place = () => {
    for (let i = 0; i < n; i++) {
      const d = ringDistance(i, offset.current, n)
      // A focusable page is never `hidden`, or Tab could not reach it.
      if (nodes.current[i]) nodes.current[i].style.transform = placeOf(d, n).transform
      if (twins.current[i]) Object.assign(twins.current[i].style, placeOf(ringTwin(d, n), n))
    }
  }
  const stop = () => { cancelAnimationFrame(frame.current); frame.current = 0 }
  const turnTo = (target, glide = true) => {
    stop()
    const from = offset.current
    if (!glide || calm() || Math.abs(target - from) < 0.001) { offset.current = target; place(); return }
    const t0 = performance.now()
    const step = (now) => {
      const t = Math.max(0, (now - t0) / SETTLE_MS)
      offset.current = from + (target - from) * easeSettle(t)
      place()
      frame.current = t < 1 ? requestAnimationFrame(step) : 0
    }
    frame.current = requestAnimationFrame(step)
  }
  const centre = (index, glide) => turnTo(nearestTurn(offset.current, index, n), glide)

  // The current page goes to the middle; out of sight it is simply there.
  useEffect(() => { drag.current = null; centre(activeIndex, !away) }, [activeIndex, away, n]) // eslint-disable-line react-hooks/exhaustive-deps
  useEffect(() => stop, [])

  const onPointerDown = (e) => {
    dragged.current = false
    if (!e.isPrimary || e.button > 0) return
    drag.current = { id: e.pointerId, x: e.clientX, from: 0, slot: 1, on: false, lastX: e.clientX, lastT: e.timeStamp, v: 0 }
  }
  const onPointerMove = (e) => {
    const g = drag.current
    if (!g || g.id !== e.pointerId) return
    if (e.buttons === 0) { drag.current = null; return }   // released outside the bar
    if (!g.on) {
      if (Math.abs(e.clientX - g.x) < DRAG_START) return
      stop()
      g.on = true
      g.x = e.clientX                // start from here, so the loop does not jump
      g.from = offset.current
      g.slot = nodes.current[0]?.offsetWidth || 1
      dragged.current = true
      ring.current.setPointerCapture?.(e.pointerId)
    }
    const dt = e.timeStamp - g.lastT
    if (dt > 0) g.v = 0.6 * g.v + 0.4 * (-(e.clientX - g.lastX) / g.slot / dt)
    g.lastX = e.clientX; g.lastT = e.timeStamp
    offset.current = g.from - (e.clientX - g.x) / g.slot
    place()
  }
  const onPointerEnd = (e) => {
    const g = drag.current
    if (!g || g.id !== e.pointerId) return
    drag.current = null
    if (!g.on) return
    const held = e.timeStamp - g.lastT > 80   // stopped before letting go: no flick
    turnTo(restingOffset(offset.current, held || e.type === 'pointercancel' ? 0 : g.v))
  }
  // The click that ends a drag opens nothing. A keyboard click has detail 0.
  const onClickCapture = (e) => {
    if (!dragged.current || e.detail === 0) return
    e.preventDefault(); e.stopPropagation()
  }
  const pick = (i) => (e) => {
    onPick?.(i, e)
    if (i === activeIndex) centre(i)   // looked elsewhere, tapped the current page
  }
  // Tab may land on a page that is out of view: turn it in. A press also
  // focuses, but then a pointer is down. (Safari 14 throws on :focus-visible.)
  const onFocus = (i) => () => {
    if (!drag.current && !ringVisible(ringDistance(i, offset.current, n) * 1.2, n)) centre(i)
  }

  return (
    <div
      ref={ring}
      className="glass-dock__track glass-dock__ring"
      onPointerDown={onPointerDown}
      onPointerMove={onPointerMove}
      onPointerUp={onPointerEnd}
      onPointerCancel={onPointerEnd}
      onClickCapture={onClickCapture}
      onDragStart={(e) => e.preventDefault()}
      onScroll={(e) => { e.currentTarget.scrollLeft = 0 }}   // focus must not scroll the clipped strip
    >
      {items.map((item, i) => {
        const d = ringDistance(i, offset.current, n)
        const shared = { item, active: i === activeIndex, count: counts[item.to] || 0, onClick: pick(i) }
        return (
          <React.Fragment key={item.to}>
            <DockItem {...shared} ref={el => { nodes.current[i] = el }} onFocus={onFocus(i)} style={{ transform: placeOf(d, n).transform }} />
            <DockItem {...shared} twin ref={el => { twins.current[i] = el }} style={placeOf(ringTwin(d, n), n)} />
          </React.Fragment>
        )
      })}
    </div>
  )
}
