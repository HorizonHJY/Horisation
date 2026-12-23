// Pure geometry for the upload crop dialog (components/ImageCropModal.jsx).
//
// The crop is described independently of screen size: `zoom` (1 = the largest
// rectangle of the requested aspect that fits in the picture) and the centre
// of that rectangle as a fraction of the picture (`cx`, `cy`, 0–1). Everything
// here is in source-image pixels, so the same numbers drive the on-screen
// preview and the canvas export.

export const MIN_ZOOM = 1
export const MAX_ZOOM = 4

const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v))

export function clampZoom(zoom) {
  return clamp(Number.isFinite(zoom) ? zoom : MIN_ZOOM, MIN_ZOOM, MAX_ZOOM)
}

/** The source rectangle {sx, sy, sw, sh} the crop covers. Never leaves the
 *  picture: a centre too close to an edge is pulled back in. */
export function cropRect({ nw, nh, aspect, zoom = 1, cx = 0.5, cy = 0.5 }) {
  if (!(nw > 0) || !(nh > 0) || !(aspect > 0)) return { sx: 0, sy: 0, sw: 0, sh: 0 }
  const z = clampZoom(zoom)
  const fitW = Math.min(nw, nh * aspect)
  const sw = fitW / z
  const sh = sw / aspect
  const sx = clamp(cx * nw - sw / 2, 0, nw - sw)
  const sy = clamp(cy * nh - sh / 2, 0, nh - sh)
  return { sx, sy, sw, sh }
}

/** The centre the crop really has after clamping, so a drag past the edge
 *  does not bank invisible distance. */
export function clampCenter(crop) {
  const { sx, sy, sw, sh } = cropRect(crop)
  if (!sw) return { cx: 0.5, cy: 0.5 }
  return { cx: (sx + sw / 2) / crop.nw, cy: (sy + sh / 2) / crop.nh }
}

/** Move the crop by a drag of (dx, dy) screen pixels on a frame `frameW` wide.
 *  Dragging the picture right shows what is further left. */
export function panBy(crop, dx, dy, frameW) {
  const { sw } = cropRect(crop)
  if (!sw || !(frameW > 0)) return clampCenter(crop)
  const perPx = sw / frameW
  return clampCenter({
    ...crop,
    cx: crop.cx - (dx * perPx) / crop.nw,
    cy: crop.cy - (dy * perPx) / crop.nh,
  })
}

/** Pixel size of the exported picture: the crop at full resolution, shrunk to
 *  `maxW` when larger. Never upscales. */
export function outputSize({ sw, sh }, maxW) {
  if (!(sw > 0) || !(sh > 0)) return { w: 0, h: 0 }
  const k = Math.min(1, maxW / sw)
  return { w: Math.max(1, Math.round(sw * k)), h: Math.max(1, Math.round(sh * k)) }
}

/** `photo.HEIC.png` → `photo.HEIC.jpg`; the export is always JPEG. */
export function croppedName(name) {
  const base = String(name || '').replace(/\.[^./\\]*$/, '').trim()
  return `${base || 'image'}.jpg`
}
