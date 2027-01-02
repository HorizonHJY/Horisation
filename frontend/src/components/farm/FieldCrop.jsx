import React, { memo } from 'react'
import { plantArt } from '../../lib/farmArt'

const WILT = { transform: 'skewX(-9deg) scaleY(.92)', filter: 'saturate(.5) brightness(.95)' }
// The picture itself; a ripe crop close to withering droops.
const Picture = ({ crop, stage, wilt }) => <img className="farm-crop-plant" src={plantArt(crop, stage)} alt="" decoding="sync" draggable={false} style={wilt ? WILT : undefined} />

/** A fruit tree, standing in the middle of its tile. `mature` keeps it full-size, with green fruit, between fruit cycles. */
export const Tree = memo(({ crop, stage, mature = false, wilt = false }) => <span className="farm-tree" data-crop={crop} data-stage={stage} aria-hidden="true">
  <Picture crop={crop} stage={mature && stage === 'growing' ? 'mature' : stage} wilt={wilt} />
</span>)

// The crop of one plot: one picture per plant, each standing with its root on its
// own point of the soil (lib/cropField) and upright whatever the tile's tilt.
export default memo(function FieldCrop({ crop, stage, plants, wilt = false, mature = false }) {
  if (plants[0]?.tree) return <Tree crop={crop} stage={stage} mature={mature} wilt={wilt} />
  return plants.map(plant => <span key={plant.n} className="farm-crop" data-crop={crop || undefined} data-stage={stage}
    style={{ '--x': `${plant.x}%`, '--y': `${plant.y}%`, '--k': plant.k, '--n': plant.n }} aria-hidden="true">
    <Picture crop={crop} stage={stage} wilt={wilt} />
  </span>)
})
