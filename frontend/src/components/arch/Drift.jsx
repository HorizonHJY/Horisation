import React from 'react'
import './drift.css'

// The outer transform also places each ornament at rest for reduced motion.
export default function Drift({ x, phase, size, children }) {
  return <g transform={`translate(${x} 0)`}>
    <g className="arch-drift" style={{ animationDelay: -8 * phase + 's' }}
       transform={`translate(0 ${18 + phase * 85}) rotate(${phase * 110})`}>
      <g transform={`scale(${size})`}>{children}</g>
    </g>
  </g>
}
