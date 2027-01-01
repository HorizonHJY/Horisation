/* The tarot ring: where each of the 78 face-down cards stands, and how a flick
   carries them round. No React and no DOM, so `node --test` can import it.

   `u` is a card's distance from the front, in cards: 0 is the one in front of
   you, positive to the right. Lengths are CSS pixels from the front card's centre. */

// min: the deck's width from which a size applies. radius, rise and push shape
// the ring; pile and front are centres and box the height, from the deck's top.
const SIZES = [
  { min: 0, w: 84, radius: 250, rise: 192, push: 49, pile: 96, front: 138, box: 212 },
  { min: 720, w: 112, radius: 470, rise: 236, push: 66, pile: 120, front: 164, box: 272 },
  { min: 2000, w: 132, radius: 555, rise: 278, push: 78, pile: 136, front: 192, box: 312 },
].map(s => ({ ...s, h: s.w * 600 / 350 }))
export const sizeFor = (width) => SIZES.filter(s => width >= s.min).pop()

export const clamp = (x, lo = 0, hi = 1) => Math.min(hi, Math.max(lo, x))
export const smooth = (x) => { const v = clamp(x); return v * v * (3 - 2 * v) }
const mod = (x, n) => ((x % n) + n) % n
export const wrap = (u, n) => mod(u + n / 2, n) - n / 2

/* ── The ring ─────────────────────────────────────────────── */
const STAND = 66 * Math.PI / 180    // every card stands at this one angle; only the front one turns square on

/** `turn` 0..1: how far the front card has turned; `open` 0..1: the room beside it. */
export function place(u, n, size, turn = 1, open = 1) {
  const a = 2 * Math.PI * u / n
  const s = 2 / (3 - Math.cos(a))                                    // smaller toward the back
  const near = Math.abs(u)
  const room = Math.sin(Math.PI / 2 * Math.min(1, near)) * Math.exp(-Math.max(0, near - 1) / 5)
  return {
    s,
    x: size.radius * Math.sin(a) * s + Math.sign(u) * size.push * open * room,
    y: size.rise * (s - 1),
    yaw: STAND * (1 - turn * (1 - smooth(near))),
    // Drawn from low to high. The back left goes under everything, so no seam shows.
    z: a >= -Math.PI / 2 ? Math.cos(a - STAND) : -3 - (a + Math.PI / 2),
  }
}

/** Every card's `u`. `gap` is the place a card was just taken from and how much
 *  of it is still open (1..0); `n` already counts without that card. */
export function seats(n, pos, gap) {
  const at = gap ? gap.at : 0
  const open = gap ? gap.open : 0
  return Array.from({ length: n }, (_, i) => wrap(mod(i - at, n) + open - (pos - at), n + open))
}
export const frontOf = (pos, n) => mod(Math.round(pos), n)

/* ── The roll ─────────────────────────────────────────────── */
export const CARD_PX = 48           // a drag this long brings the next card round
const MAX_SPEED = 45                // cards per second
const EASE = 3.2
export const STEP_S = 0.32          // one card along, or settling square on one

/** Let go at `pos` with `v` cards per second: the card it stops on, and when.
 *  It always stops square on a card. */
export function coast(pos, v) {
  const speed = Math.min(MAX_SPEED, Math.abs(v))
  const s = Math.min(4, 0.8 + 0.14 * speed)
  const to = Math.round(pos + Math.sign(v) * speed * s / EASE)
  const way = (to - pos) * Math.sign(v)
  return speed < 1.5 || way <= 0 ? { from: pos, to: Math.round(pos), s: STEP_S } : { from: pos, to, s: EASE * way / speed }
}
export const coastAt = ({ from, to, s }, t) => from + (to - from) * (1 - (1 - clamp(t / s)) ** EASE)

/* ── The shuffle, in seconds since the tap ────────────────── */
export const RIFFLED = 1.08         // squared up again after two riffles; the ring unfolds from here
export const OPEN = 2.47

const BEATS = [[0, 0, 0, 0], [0.1, 0, 0, 0], [0.27, 78, -20, 5], [0.54, 0, 0, 0], [0.74, 48, -13, -4], [0.98, 0, 0, 0]]
/** One card of the pile while it is riffled: the two halves part and fall back. */
export function riffle(i, n, t) {
  const at = t - i * 0.0012
  const k = BEATS.findIndex(b => at < b[0])
  if (k < 1) return { x: 0, y: 0, rot: 0 }
  const [a, b] = [BEATS[k - 1], BEATS[k]]
  const e = smooth((at - a[0]) / (b[0] - a[0]))
  const [x, y, rot] = [1, 2, 3].map(j => a[j] + (b[j] - a[j]) * e)
  return { x: i < n / 2 ? -x : x, y, rot }
}
/** How far a card at `u` has gone from the pile to its place on the ring. */
export function unfold(u, n, t) {
  const q = clamp((t - RIFFLED - (1 - Math.min(1, 2 * Math.abs(u) / n)) * 0.38) / 0.98)
  return (1 - Math.cos(Math.PI * q)) / 2
}
