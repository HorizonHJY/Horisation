import React, { memo } from 'react'
import { CROP_COLOURS, drawPlant, WILT } from './CropArt'

// The crop of one plot as plants standing in its furrows. Each plant is the same
// drawing as the shop icon (CropArt), placed on a ridge by lib/cropField and
// kept upright whatever the tile's tilt. Light comes from the upper left, as in
// the scene: every plant is drawn twice, a shaded copy a little to the right
// and the lit one over it, which gives the flat drawing a dark side.
const SHADE = [22, 48, 31]
const shaded = hex => {
  const n = parseInt(hex.slice(1), 16)
  return `#${[n >> 16, (n >> 8) & 255, n & 255].map((c, i) => Math.round(c * .58 + SHADE[i] * .42).toString(16).padStart(2, '0')).join('')}`
}
const DRY = '#a08a63', SEEDLING = '#5d9f4f'

export default memo(function FieldCrop({ crop, stage, plants, wilt = false, mature = false }) {
  // Seedlings are one drawing for every crop.
  const kind = stage === 'sprout' ? undefined : crop
  const [leaf, fruit] = stage === 'sprout' ? [SEEDLING, SEEDLING] : CROP_COLOURS[crop] || CROP_COLOURS.carrot
  // A ripe carrot is drawn pulled out: sink it so only the shoulder stands out of the ridge.
  const sunk = crop === 'carrot' && stage === 'ripe'
  return plants.map(plant => <svg key={plant.n} className={`farm-crop${sunk ? ' farm-crop--sunk' : ''}`} data-crop={crop || undefined} data-stage={stage} viewBox="0 0 120 100"
    style={{ '--x': `${plant.x}%`, '--y': `${plant.y}%`, '--k': plant.k, '--n': plant.n }} aria-hidden="true" focusable="false">
    <g className="farm-crop-plant" style={wilt ? WILT : undefined}><g className={plant.along ? 'farm-crop-along' : undefined}><g transform={`translate(0 ${sunk ? 9 : 1.4})`}>
      <g transform="translate(2 .9)">{drawPlant(kind, stage, shaded(leaf), shaded(fruit), mature, shaded(DRY))}</g>
      {drawPlant(kind, stage, leaf, fruit, mature, DRY, true)}
    </g></g></g>
  </svg>)
})
