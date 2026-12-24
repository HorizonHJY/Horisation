import React from 'react'

// The one highlight of a plot. Hover, keyboard focus, the guide and the open plot
// menu all draw this element; its shape is the tile's own box (Farm.css,
// .farm-ring), so the outline is the same diamond wherever it is drawn.
export default function PlotRing({ style }) {
  return <span className="farm-ring" aria-hidden="true" style={style} />
}
