import React from 'react'
import PlotCard from './PlotCard'
import LandPlot, { WastePlot } from './LandPlot'

// Visitors keep the labelled card (tap to steal); the owner gets bare land.
export default function PlotGrid({ plots, visitor, locked = 0, onLocked, menuSlot, pendingSlot, highlightSlot, bubbles = {}, onOpen, ...props }) {
  if (visitor) return <div className="farm-grid">{plots.map(plot => <PlotCard key={plot.slot} plot={plot} {...props} />)}</div>
  // Isometric field: each tile knows its column and row for both layouts (3 wide on a phone, 4 on a desktop); CSS places it.
  const count = plots.length + locked
  const pos = i => ({ '--c3': i % 3, '--r3': Math.floor(i / 3), '--c4': i % 4, '--r4': Math.floor(i / 4) })
  return <div className="farm-grid farm-grid--land" style={{ '--rows3': Math.ceil(count / 3) || 1, '--rows4': Math.ceil(count / 4) || 1 }}>
    {plots.map((plot, i) => <LandPlot key={plot.slot} plot={plot} pos={pos(i)} now={props.now} busy={props.busy} effect={props.effect} onOpen={onOpen}
      active={menuSlot === plot.slot} pending={pendingSlot === plot.slot} highlight={highlightSlot === plot.slot} bubble={bubbles[plot.slot]} />)}
    {Array.from({ length: locked }, (_, i) => <WastePlot key={`locked-${i}`} slot={plots.length + i} pos={pos(plots.length + i)} busy={props.busy} onOpen={onLocked} />)}
  </div>
}
