import { BOX, LOOKS, render } from './cat3d'
import { poseAt } from './catClips'

/* A cat's head as a picture: the cat of /pet, sitting and facing you, cut at
   the chin. Drawn once per coat and kept, so fifty cards share one picture. */

const HEAD = { x: 2.32, y: 1.89, w: 2.36, h: 2.18 }      // in cat units, from the top left of BOX
const done = {}

/** An image address for <img src> or url(); `px` = pixels per cat unit. */
export function catFace(breed, px = 64) {
  return done[breed + px] ??= cut(render({ ...poseAt('sit', 0), yaw: 0 }, LOOKS[breed], px), px)
}

function cut({ data, w, h }, px) {
  const canvas = document.createElement('canvas')
  canvas.width = Math.round(HEAD.w * px)
  canvas.height = Math.round(HEAD.h * px)
  canvas.getContext('2d').putImageData(new ImageData(data, w, h), -Math.round(HEAD.x * w / BOX.w), -Math.round(HEAD.y * h / BOX.h))
  return canvas.toDataURL()
}
