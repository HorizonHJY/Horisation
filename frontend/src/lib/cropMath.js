// Pure geometry for the upload crop dialog (components/ImageCropModal.jsx).
//
// The crop is described independently of screen size: `zoom` (1 = the largest
// rectangle of the requested aspect that fits in the picture; below 1 the
// rectangle is larger than the picture) and the centre of that rectangle as a
// fraction of the picture (`cx`, `cy`, 0–1). Everything here is in source-image
// pixels, so the same numbers drive the on-screen preview and the canvas export.

export const MAX_ZOOM = 4

const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v))

/** The zoom at which the whole picture is inside the frame, corners included
 *  when the frame is round. */
export function minZoom({ nw, nh, aspect, round = false }) {
  const w = nw, h = nh * aspect                   // both measured along the frame's width
  return Math.min(w, h) / (round ? Math.hypot(w, h) : Math.max(w, h))
}

export function clampZoom(zoom, min = 1) {
  return clamp(Number.isFinite(zoom) ? zoom : 1, min, MAX_ZOOM)
}

// Along one axis: a crop inside the picture stays inside it, and a picture
// smaller than the crop sits in the middle.
const place = (centre, size, full) => (size < full ? clamp(centre * full - size / 2, 0, full - size) : (full - size) / 2)

/** The source rectangle {sx, sy, sw, sh} the crop covers. */
export function cropRect({ nw, nh, aspect, round, zoom = 1, cx = 0.5, cy = 0.5 }) {
  if (!(nw > 0) || !(nh > 0) || !(aspect > 0)) return { sx: 0, sy: 0, sw: 0, sh: 0 }
  const z = clampZoom(zoom, minZoom({ nw, nh, aspect, round }))
  const fitW = Math.min(nw, nh * aspect)
  const sw = fitW / z
  const sh = sw / aspect
  return { sx: place(cx, sw, nw), sy: place(cy, sh, nh), sw, sh }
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

/** Where the whole picture is drawn on a w × h canvas that shows `rect`. Edges
 *  are rounded, not sizes, so a picture that fills the frame fills it to the last pixel. */
export function drawBox({ nw, nh }, rect, { w, h }) {
  const kx = w / rect.sw, ky = h / rect.sh
  const x = Math.round(-rect.sx * kx), y = Math.round(-rect.sy * ky)
  return [x, y, Math.round((nw - rect.sx) * kx) - x, Math.round((nh - rect.sy) * ky) - y]
}

/** `photo.HEIC.png` → `photo.HEIC.jpg`; the export is always JPEG. */
export function croppedName(name) {
  const base = String(name || '').replace(/\.[^./\\]*$/, '').trim()
  return `${base || 'image'}.jpg`
}
