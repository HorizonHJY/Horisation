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

/** Paint one pose; `px` = canvas pixels per cat unit. */
export const paintCat = (canvas, pose, look, px) => putCat(canvas, render(pose, look, px))

/** Put a rendered picture on a canvas. */
export function putCat(canvas, { data, w, h }) {
  if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h }
  canvas.getContext('2d').putImageData(new ImageData(data, w, h), 0, 0)
}
