import React from 'react'
import LandPlot, { LockedPit, WastePlot } from './LandPlot'
import { fieldPlots, isPit } from '../../lib/farm'

// The same field for its owner and for a visiting friend. A visitor's tiles only
// tell what grows there (`peekSlot`); land without a handler cannot be pressed.
export default function PlotGrid({ plots: all, visitor = false, peekSlot, pits = [], onLockedPit, locked = 0, onLocked, menuSlot, pendingSlot, highlightSlot, bubbles = {}, onOpen, ...props }) {
  // Isometric field: each tile knows its column and row for both layouts (3 wide on a phone, 4 on a desktop); CSS places it.
  // --f is how far across the field the tile stands (0 left, 1 right), so its bubble opens inwards.
  // Tree pits stand behind the field's back edges. They come after the field in the DOM, so Tab walks the field first, and CSS puts them under it; the farther pit is drawn before the nearer.
  const plots = fieldPlots(all), trees = all.filter(isPit)
  const land = plot => ({ plot, now: props.now, busy: props.busy, effect: props.effect, onOpen, visitor, peek: visitor && peekSlot === plot.slot, active: menuSlot === plot.slot, pending: pendingSlot === plot.slot, highlight: highlightSlot === plot.slot, bubble: bubbles[plot.slot] })
  const count = plots.length + locked, rows3 = Math.ceil(count / 3) || 1, rows4 = Math.ceil(count / 4) || 1
  const across = (c, r, cols, rows) => +((c - r + rows - 1) / (cols + rows - 2)).toFixed(3)
  const pos = i => { const c3 = i % 3, r3 = Math.floor(i / 3), c4 = i % 4, r4 = Math.floor(i / 4); return { '--c3': c3, '--r3': r3, '--f3': across(c3, r3, 3, rows3), '--c4': c4, '--r4': r4, '--f4': across(c4, r4, 4, rows4) } }
  return <div className={`farm-grid farm-grid--land${pits.length ? ' farm-grid--pits' : ''}`} style={{ '--rows3': rows3, '--rows4': rows4 }}>
    {plots.map((plot, i) => <LandPlot key={plot.slot} pos={pos(i)} {...land(plot)} />)}
    {Array.from({ length: locked }, (_, i) => <WastePlot key={`locked-${i}`} slot={plots.length + i} pos={pos(plots.length + i)} busy={props.busy} onOpen={onLocked} />)}
    {pits.map((pit, n) => [pit, n]).reverse().map(([pit, n]) => { const plot = trees.find(p => p.slot === pit.slot)
      return plot ? <LandPlot key={pit.slot} pit={n} {...land(plot)} /> : <LockedPit key={pit.slot} pit={n} info={pit} busy={props.busy} onOpen={onLockedPit} /> })}
  </div>
}
