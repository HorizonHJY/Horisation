import React from 'react'
import PlotCard from './PlotCard'
export default function PlotGrid({ plots, ...props }) {
  return <div className="farm-grid">{plots.map(plot => <PlotCard key={plot.slot} plot={plot} {...props} />)}</div>
}
