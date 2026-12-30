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
export const LIFT = 9.6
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
  const edge = crackerW + 2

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

// The distance between dancers is 235 drawing units. The same choreography
// drives all parts, including the moment each foot meets its own post.
export const STRIDE = 235
const clamp = x => Math.max(0, Math.min(1, x))
const ease = x => x * x * (3 - 2 * x)
const smooth = (a, b, x) => ease(clamp((x - a) / (b - a)))
const mix = (a, b, u) => a + (b - a) * u
const beat = (t, center, width) => Math.exp(-(((t - center) / width) ** 2))

// Seconds from entry. Always land at the middle and the last pair of posts,
// including when a two-post stride would otherwise skip them.
export function dancePlan(layout) {
  const last = layout.posts.length - 2
  const center = Math.floor(last / 2)
  const steps = layout.mode === 'compact' ? [1, 1, 2, 1, 1, 2, 1, 1, 2, 1] : [1, 2, 2, 1, 2, 1, 2, 2, 1, 1, 2, 2, 1, 1, 2]
  const stops = [0]
  let index = 0
  for (const end of [center, last]) {
    for (let j = end === center ? 0 : 4; index < end; j++) {
      index = Math.min(end, index + steps[j % steps.length])
      stops.push(index)
    }
  }
  const { enter, exit } = offstage(layout)
  const unit = layout.spacing / STRIDE
  const hops = []
  let from = { ...enter, slope: 0 }
  let duration = 0
  let show = 0
  for (const [i, stop] of [...stops, last + 1].entries()) {
    const leaving = stop > last
    const edge = leaving || i === 0
    const big = !edge && stop - stops[i - 1] === 2
    const to = leaving ? { ...exit, slope: 0 } : {
      ...lionPose(layout, stop),
      slope: (layout.posts[stop].h - layout.posts[stop + 1].h) / (2 * unit),
    }
    const flight = edge ? .56 : big ? .444 : [.325, .286, .31, .34][i % 4]
    const lift = edge ? 8.7 : big ? LIFT : [5.2, 6.7, 4.6][i % 3]
    let hold = [.135, .14, .22, .13, .245][i % 5]
    if (leaving) hold = 0
    else if (stop === center) { hold = 2.44; show = duration + flight }
    else if (stop === 0) hold = .625
    else if (stop === last) hold = .32
    hops.push({ from, to, start: duration, flight, hold, lift: lift * layout.scale })
    duration += flight + hold
    from = to
  }
  return { hops, duration, show, unit }
}

export function dancePose(plan, elapsed) {
  const t = elapsed % plan.duration
  const hop = plan.hops.find(h => t < h.start + h.flight + h.hold) || plan.hops[plan.hops.length - 1]
  const { from, to, start, flight, lift, hold } = hop
  const u = clamp((t - start) / flight)
  const air = 4 * u * (1 - u)
  const launch = Math.sin(2 * Math.PI * u) * air
  const front = smooth(0, .38, u) * (1 - smooth(.52, .93, u))
  const rear = smooth(.14, .52, u) * (1 - smooth(.67, 1, u))
  const landed = t - start - flight
  const r = t - plan.show
  // Short landings absorb the fall and launch again in one movement.
  let press = 0
  if (landed > 0 && hold > 0) {
    press = hold < .185 ? .88 * Math.sin(Math.PI * landed / hold)
      : .7 * Math.sin(Math.PI * clamp(landed / .16))
        + .54 * Math.sin(Math.PI * clamp(1 - (hold - landed) / Math.min(.23, hold)))
  }
  const dip = beat(r, 1.53, .142) + .61 * beat(r, 1.88, .085) + .63 * beat(t, .83, .1)
  const proud = smooth(.12, .47, r) * (1 - smooth(1.26, 1.54, r))
    + .74 * beat(r, 1.715, .11) + .43 * beat(r, 2.12, .13)
  const y = mix(from.y, to.y, u) + lift * air
  const slope = mix(from.slope, to.slope, ease(u)) * (1 - air) - launch * 24
  const shake = Math.sin((r - .65) * Math.PI * 6.8) * smooth(.62, .78, r) * (1 - smooth(1.15, 1.44, r))
  press += dip * .66
  const bob = press * 38 + 6 * Math.sin(9 * t) - proud * 15
  const pitch = .14 * press + .16 * dip - .11 * proud - .14 * launch + .215 * shake + .035 * Math.sin(12 * t)
  // Reserve space for the horn even at maximum pitch on a tall post.
  const limit = -(BAR_H - 1 - y) / plan.unit + 149 + Math.abs(pitch) * 42
  return {
    x: mix(from.x, to.x, .86 * u + .14 * ease(u)), y, t, air, launch, front, rear,
    press, slope, bob, pitch, shake, proud,
    headY: Math.max(limit, -174 + bob * 1.17 + slope * .48 - 11 * proud - 9 * launch + 10 * dip),
    turn: 1 - smooth(.13, .485, r) + smooth(1.96, 2.345, r),
    blink: Math.max(beat(r, .51, .046), beat(r, 1.54, .056), beat(t, .82, .05), beat(t, plan.duration - 1.5, .045)),
    open: .14 + .53 * air + .69 * beat(r, .78, .18) + .7 * beat(r, 1.15, .13) + .82 * beat(r, 1.73, .1) + .15 * proud,
  }
}
