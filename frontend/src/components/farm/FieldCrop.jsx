import React, { memo } from 'react'
import { plantArt } from '../../lib/farmArt'
import TreeArt, { WILT } from './TreeArt'

// The crop of one plot: one picture per plant, each standing with its root on its
// own point of the soil (lib/cropField) and upright whatever the tile's tilt.
export default memo(function FieldCrop({ crop, stage, plants, wilt = false, mature = false }) {
  if (plants[0]?.tree) return <TreeArt crop={crop} stage={stage} mature={mature} wilt={wilt} />
  return plants.map(plant => <span key={plant.n} className="farm-crop" data-crop={crop || undefined} data-stage={stage}
    style={{ '--x': `${plant.x}%`, '--y': `${plant.y}%`, '--k': plant.k, '--n': plant.n }} aria-hidden="true">
    <img className="farm-crop-plant" src={plantArt(crop, stage)} alt="" decoding="sync" draggable={false} style={wilt ? { ...WILT, transformOrigin: '50% 83%' } : undefined} />
  </span>)
})
