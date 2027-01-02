import { useEffect, useRef } from 'react'

const HOLD_MS = 450   // before Android's own long press (500), so only one of them acts
const SLACK = 10      // px a resting finger may drift; more is a scroll

/** Props for a button with a second act behind a long press (Shift+Enter on a
 *  keyboard). Without `onHold` it is a plain button. */
export function useHold(onClick, onHold) {
  const press = useRef({}), hold = useRef(onHold), { current: drop } = useRef(() => clearTimeout(press.current.timer))
  hold.current = onHold
  useEffect(() => {
    const second = e => { if (!e.isPrimary) drop() }   // a second finger anywhere is a pinch
    window.addEventListener('pointerdown', second)
    return () => { window.removeEventListener('pointerdown', second); drop() }
  }, [])
  return {
    onPointerDown: e => {
      drop()
      if (!e.isPrimary) return
      press.current = !onHold || e.button ? {} : { x: e.clientX, y: e.clientY, timer: setTimeout(() => { press.current.held = true; hold.current?.() }, HOLD_MS) }
    },
    onPointerMove: e => { if (Math.hypot(e.clientX - press.current.x, e.clientY - press.current.y) > SLACK) drop() },
    onPointerUp: drop, onPointerCancel: drop, onPointerLeave: drop,
    onContextMenu: e => { if (press.current.timer) e.preventDefault() },
    // The release of a long press is not a click as well. A key press has no detail.
    onClick: e => { const held = press.current.held && e.detail; press.current = {}; if (!held) onClick(e) },
    // Keys held down repeat; the repeats are neither a second planting nor a click.
    onKeyDown: e => { if (e.shiftKey && e.key === 'Enter' && (onHold || e.repeat)) { e.preventDefault(); if (!e.repeat) onHold() } },
    'aria-keyshortcuts': onHold ? 'Shift+Enter' : undefined,
  }
}
