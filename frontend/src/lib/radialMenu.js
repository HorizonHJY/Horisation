// Geometry for the farm plot menu. Pure numbers: x grows right, y grows down,
// everything is relative to the menu centre (the tapped plot).

export const RADIAL = { button: 52, gap: 6, outerR: 140, innerR: 82, toolR: 114, maxOuter: 7, maxInner: 5, margin: 8, caption: 140, minButton: 44 }

const polar = (r, degrees) => ({ x: Math.round(r * Math.cos(degrees * Math.PI / 180) * 100) / 100, y: Math.round(-r * Math.sin(degrees * Math.PI / 180) * 100) / 100 })

/** `count` points spread evenly from 9 o'clock over the top to 3 o'clock. */
export function arc(count, r) {
  if (count <= 0) return []
  if (count === 1) return [polar(r, 90)]
  return Array.from({ length: count }, (_, i) => polar(r, 180 - i * 180 / (count - 1)))
}

/** Shovel at 7 o'clock, close at 6, hand at 5. They never move. */
export function toolPositions(r = RADIAL.toolR) {
  return { shovel: polar(r, 240), close: polar(r, 270), hand: polar(r, 300) }
}

export function minDistance(points) {
  let min = Infinity
  for (let i = 0; i < points.length; i++) for (let j = i + 1; j < points.length; j++) {
    min = Math.min(min, Math.hypot(points[i].x - points[j].x, points[i].y - points[j].y))
  }
  return min
}

/**
 * Lay out `seeds` buttons for a viewport `width`.
 * mode 'ring': one arc up to seven, otherwise seven outside and up to five inside.
 * mode 'scroll': the viewport is too narrow (or there are more than twelve) for
 * rings without overlap, so the seeds become one horizontally scrolling row.
 */
export function radialLayout({ seeds = 0, width = 390, options = {} } = {}) {
  const o = { ...RADIAL, ...options }
  const available = Math.max(0, width - 2 * o.margin)
  const half = o.button / 2
  const tools = toolPositions(o.toolR)
  const toolPoints = Object.values(tools)
  const outerCount = Math.min(seeds, o.maxOuter)
  const innerCount = seeds - outerCount
  const outerR = Math.min(o.outerR, (available - o.button) / 2)
  const innerR = Math.min(o.innerR, outerR - o.button - o.gap)
  const points = [...arc(outerCount, outerR), ...arc(innerCount, innerR)]
  const need = o.button + o.gap - 0.01
  // The centre disc keeps 4 px clear of the nearest ring of buttons.
  const centre = (innerCount ? innerR - half : outerR - half) - 4
  const fits = innerCount <= o.maxInner && outerR > 0 && (!innerCount || innerR > 0) &&
    (points.length + toolPoints.length < 2 || minDistance([...points, ...toolPoints]) >= need) && centre >= 40
  const bottom = o.toolR + half + o.caption
  if (fits) {
    const reach = seeds ? outerR + half : o.toolR * Math.sin(Math.PI / 6) + half
    const side = Math.max(reach, Math.min(available, 300) / 2)
    return { mode: 'ring', seeds: points, tools, outerR, innerR, centre: Math.min(50, centre),
      box: { left: -side, right: side, top: -(seeds ? outerR + half : 56), bottom } }
  }
  // Scroll row sits above the centre disc; tools keep their arc.
  const rowY = -(50 + o.gap + half + 4)
  const rowWidth = Math.min(available, 340)
  return { mode: 'scroll', seeds: [], tools, rowY, rowWidth, centre: 50,
    box: { left: -rowWidth / 2, right: rowWidth / 2, top: rowY - half - 6, bottom } }
}

/** Keep the whole menu on screen: nudge the centre inward, never resize. */
export function placeMenu({ anchor, box, viewport, insets = {} }) {
  const pad = { top: 8, right: 8, bottom: 8, left: 8, ...insets }
  const clamp = (value, min, max) => min > max ? (min + max) / 2 : Math.min(max, Math.max(min, value))
  return {
    x: Math.round(clamp(anchor.x, pad.left - box.left, viewport.width - pad.right - box.right)),
    y: Math.round(clamp(anchor.y, pad.top - box.top, viewport.height - pad.bottom - box.bottom)),
  }
}
