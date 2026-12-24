/* Where everything in the Spring Festival top bar goes. Numbers only, so
   `node --test` runs it.

   The free space of the bar holds, left to right: a string of firecrackers,
   a row of plum-blossom posts the lion hops along, two lanterns, a second
   string of firecrackers. When the space is narrow (a phone) everything is
   drawn smaller and the lanterns hang above the lion instead of beside it. */

export const BAR_H = 60
// The lion drawing is 72 × 44 units; its two pairs of feet are centred on
// 19.5 and 52.5, so they are 33 units apart and mirror onto each other.
export const LION = { w: 72, h: 44, rear: 19.5, front: 52.5 }
const POST_HEIGHTS = [9, 14, 7, 12, 8, 14, 6, 11, 13, 8, 12, 9]
/** How high a hop lifts the lion, before scaling. */
export const LIFT = 7
// The lion leans with the posts under it, but only part of the way: a full
// lean reads as falling over.
const LEAN = 0.45

const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v))

export function layoutFestival(width, phone) {
  const compact = phone || width < 300
  const scale = compact ? 0.5 : 1
  const crackerW = compact ? 7 : 14
  const lanternW = compact ? 12 : 24
  // One post per pair of feet: the spacing is the distance between them.
  const lionW = Math.round(58 * scale)
  const spacing = ((LION.front - LION.rear) / LION.w) * lionW
  const edge = crackerW + (compact ? 2 : 10)

  let room = width - 2 * edge
  if (!compact) room -= 2 * (lanternW + 14)
  const count = clamp(Math.floor(room / spacing), 0, compact ? 8 : 12)
  if (count < 2) return { mode: 'none' }

  const postsW = count * spacing
  const left = compact ? (width - postsW) / 2 : edge
  const posts = Array.from({ length: count }, (_, i) => ({
    x: left + i * spacing + spacing / 2,                 // centre of the post
    h: Math.round(POST_HEIGHTS[i % POST_HEIGHTS.length] * scale),
  }))
  const lanterns = compact
    ? [width * 0.3 - lanternW / 2, width * 0.7 - lanternW / 2]
    : [left + postsW + 12, width - edge - lanternW]

  return {
    mode: compact ? 'compact' : 'wide',
    scale, spacing, posts, lanterns, lanternW, crackerW,
    lion: { w: lionW, h: (lionW * LION.h) / LION.w },
  }
}

/** The lion standing with its rear feet on post `i` and front feet on `i + 1`. */
export function lionPose(layout, i) {
  const a = layout.posts[i]
  const b = layout.posts[i + 1]
  const rearLocal = (LION.rear / LION.w) * layout.lion.w
  return {
    x: a.x - rearLocal,
    y: (a.h + b.h) / 2,
    tilt: (-(Math.atan2(b.h - a.h, layout.spacing) * 180) / Math.PI) * LEAN,
  }
}
