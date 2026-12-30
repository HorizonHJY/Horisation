import React, { useLayoutEffect, useRef } from 'react'
import { LOOKS, lookOf } from '../lib/cat3d'
import { poseAt } from '../lib/catClips'
import { catCanvasStyle, paintCat } from './CatCanvas'

const UNIT = { kitten: 0.31, adult: 0.24 }   // one cat unit, as a share of the box: both fill it

/**
 * A sitting cat, the same one that walks around /pet.
 *
 *   <Cat breed="calico" stage="adult" size={200} />
 *
 * The stage is not a second drawing: a kitten is the same cat on a smaller, rounder body.
 * `--cat` lets a stylesheet resize it. A cat whose breed was taken off the list is shown as the
 * mascot until its owner picks another.
 */
export default function Cat({ breed, stage = 'adult', size = 200, className, title }) {
  const ref = useRef(null)
  const unit = UNIT[stage] || UNIT.adult
  const box = `var(--cat, ${size}px)`
  useLayoutEffect(() => {
    const look = lookOf(LOOKS[breed] ? breed : 'tuxedo', stage)
    paintCat(ref.current, poseAt('sit', 0), look, size * unit * Math.max(2, window.devicePixelRatio || 1))
  }, [breed, stage, size, unit])
  return (
    <span className={className} role="img" aria-label={title}
          style={{ display: 'block', position: 'relative', width: box, height: box }}>
      <canvas ref={ref} style={catCanvasStyle(unit * 100, '%')} />
    </span>
  )
}
