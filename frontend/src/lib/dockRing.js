/**
 * Geometry of the dock's "ring" layout (components/DockRing.jsx). Numbers
 * only: no React, no DOM.
 *
 * The pages sit on a loop. `offset` is the (fractional) index standing in the
 * middle; a page's distance `d` is counted in slots, 0 = middle.
 */

/** Slots the bar shows: always odd, so one of them is the middle. */
export const ringSlots = (n) => (n <= 3 ? 3 : 5)

/** Distance of page `i` from the middle, the short way round: [-n/2, n/2). */
export function ringDistance(i, offset, n) {
  const half = n / 2
  return ((((i - offset + half) % n) + n) % n) - half
}

/** The same page seen the other way round the loop. With an even number of
 *  pages the one opposite the middle is on both sides at once. */
export const ringTwin = (d, n) => (d < 0 ? d + n : d - n)

/** Is any part of a slot at distance `d` inside the bar? */
export const ringVisible = (d, n) => Math.abs(d) < ringSlots(n) / 2 + 0.5 - 1e-6

/** The offset nearest to `offset` that puts page `index` in the middle. */
export const nearestTurn = (offset, index, n) => offset + ringDistance(index, offset, n)

const GLIDE_MS = 120   // how far ahead a flick is projected
const GLIDE_MAX = 2    // slots a flick may add

/** Where a drag comes to rest: on a whole slot, a little further for a flick.
 *  `velocity` is in slots per ms. */
export function restingOffset(offset, velocity = 0) {
  const glide = Math.max(-GLIDE_MAX, Math.min(GLIDE_MAX, velocity * GLIDE_MS))
  return Math.round(offset + glide)
}

/** Ease-out with a slight overshoot, like the row layout's sliding pill. */
export function easeSettle(t) {
  if (t >= 1) return 1
  const c = 1.1, u = t - 1
  return 1 + (c + 1) * u * u * u + c * u * u
}
