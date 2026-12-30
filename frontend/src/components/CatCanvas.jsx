import { BOX, render } from '../lib/cat3d'

/** Where a cat canvas sits in its box: centred, paws on the bottom edge; u = CSS length of one cat unit. */
export const catCanvasStyle = (u, css = 'px') => ({
  position: 'absolute',
  left: '50%',
  bottom: (0.3 - BOX.ground) * u + css,
  width: BOX.w * u + css,
  height: BOX.h * u + css,
  maxWidth: 'none',
  marginLeft: -BOX.w * u / 2 + css,
  pointerEvents: 'none',
})

/** One pose as an image; `px` = canvas pixels per cat unit. The renderer reuses its pixels: `keep` copies them. */
export function catImage(pose, look, px, keep = false) {
  const { data, w, h } = render(pose, look, px)
  return new ImageData(keep ? data.slice() : data, w, h)
}

export function putCat(canvas, image) {
  if (canvas.width !== image.width || canvas.height !== image.height) { canvas.width = image.width; canvas.height = image.height }
  canvas.getContext('2d').putImageData(image, 0, 0)
}

export const paintCat = (canvas, pose, look, px) => putCat(canvas, catImage(pose, look, px))
