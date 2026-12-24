import React from 'react'
import PlotCard from './PlotCard'
import LandPlot, { WastePlot } from './LandPlot'

// Visitors keep the labelled card (tap to steal); the owner gets bare land.
export default function PlotGrid({ plots, visitor, locked = 0, onLocked, menuSlot, pendingSlot, highlightSlot, bubbles = {}, onOpen, ...props }) {
  if (visitor) return <div className="farm-grid">{plots.map(plot => <PlotCard key={plot.slot} plot={plot} {...props} />)}</div>
  return <div className="farm-grid farm-grid--land">
    {plots.map(plot => <LandPlot key={plot.slot} plot={plot} now={props.now} busy={props.busy} effect={props.effect} onOpen={onOpen}
      active={menuSlot === plot.slot} pending={pendingSlot === plot.slot} highlight={highlightSlot === plot.slot} bubble={bubbles[plot.slot]} />)}
    {Array.from({ length: locked }, (_, i) => <WastePlot key={`locked-${i}`} slot={plots.length + i} busy={props.busy} onOpen={onLocked} />)}
  </div>
}
