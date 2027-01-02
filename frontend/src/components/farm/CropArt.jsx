import React from 'react'
import { art } from '../../lib/farmArt'

/** A crop's icon: its produce, or the seed `packet` the shop sells. */
export default function CropArt({ crop, size = 96, packet = false }) {
  return <img className="farm-crop" data-crop={crop} src={art(`${packet ? 'seed' : 'icon'}-${crop}`)} alt="" width={Math.round(size * (packet ? 13 / 18 : 1))} height={size} draggable={false} />
}
