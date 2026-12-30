/* Where everything in the Spring Festival top bar goes. Numbers only, so
   `node --test` runs it.

   A string of firecrackers hangs at each end of the free space. Between them
   plum-blossom posts run the whole way, the lion hops along them from left to
   right, and two lanterns hang behind it. On a phone everything is smaller. */

export const BAR_H = 60
// The lion drawing is 72 × 44 units; its two pairs of feet are centred on
// 19.5 and 52.5, and the firecrackers that chase it reach 24 units behind it.
export const LION = { w: 72, h: 44, rear: 19.5, front: 52.5, chaser: 24 }
const POST_HEIGHTS = [9, 14, 7, 12, 8, 14, 6, 11, 13, 8, 12, 9]
/** How high a hop lifts the lion, before scaling. */
export const LIFT = 7
// The lion leans with the posts under it, but only part of the way: a full
// lean reads as falling over.
const LEAN = 0.45

export function layoutFestival(width, phone) {
  const compact = phone || width < 300
  const scale = compact ? 0.5 : 1
  const crackerW = compact ? 7 : 14
  const lanternW = compact ? 12 : 24
  // One post per pair of feet: the spacing is the distance between them.
  const lionW = Math.round(58 * scale)
  const spacing = ((LION.front - LION.rear) / LION.w) * lionW
  const edge = crackerW + (compact ? 2 : 10)

  const count = Math.floor((width - 2 * edge) / spacing)
  if (count < 2) return { mode: 'none' }

  const left = (width - count * spacing) / 2
  const posts = Array.from({ length: count }, (_, i) => ({
    x: left + i * spacing + spacing / 2,                 // centre of the post
    h: Math.round(POST_HEIGHTS[i % POST_HEIGHTS.length] * scale),
  }))
  const lanterns = [0.3, 0.7].map((at) => width * at - lanternW / 2)

  return {
    mode: compact ? 'compact' : 'wide',
    width, scale, spacing, posts, lanterns, lanternW, crackerW,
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

/** Just out of sight: before the left end of the bar, and past the right end. */
export function offstage(layout) {
  const { posts, lion, width } = layout
  return {
    enter: { x: -lion.w, y: posts[0].h, tilt: 0 },
    exit: { x: width + (LION.chaser / LION.w) * lion.w, y: posts[posts.length - 1].h, tilt: 0 },
  }
}
