/**
 * The cat's motions. Each clip is a function of seconds → the pose numbers that differ from STAND,
 * so a clip can be tested, previewed and cross-faded without a browser.
 * Feet: a / b = front (cat's +x / -x side), d / e = back. Angles in radians, lengths in cat units.
 */
const { sin, cos, PI, abs, max, min } = Math
const TAU = PI * 2
const ease = (t) => t * t * (3 - 2 * t)
/** Keyframes: kf(t, 0, a, 0.4, b, …) eases from one value to the next and holds the ends. */
function kf(t, ...k) {
  if (t <= k[0]) return k[1]
  for (let i = 2; i < k.length; i += 2) if (t < k[i]) return k[i - 1] + (k[i + 1] - k[i - 1]) * ease((t - k[i - 2]) / (k[i] - k[i - 2]))
  return k[k.length - 1]
}
const blink = (t) => (t % 3.7 > 3.5 || (t % 11.1 > 3.95 && t % 11.1 < 4.1) ? 0 : 1)
const twitch = (t, at) => { const u = t % 5.3 - at; return u > 0 && u < 0.3 ? sin(u / 0.3 * PI) * 0.35 : 0 }

export const STAND = {
  y: 0, yaw: 0, pitch: 0, roll: 0, fat: 1,
  hx: 0, hy: 0.98, hz: -0.72, cx: 0, cy: 1.02, cz: 0.5, bend: 0, arch: 0,
  nx: 0, ny: 0.86, nz: 0.5, hY: 0, hP: 0.12, hR: 0,
  ax: 0.33, ay: 0.19, az: 0.55, bx: -0.33, by: 0.19, bz: 0.55, dx: 0.36, dy: 0.19, dz: -0.78, ex: -0.36, ey: 0.19, ez: -0.78,
  tp: 1.0, tc: 0.9, ts: 0, tw: 0.3,
  eo: 0, eb: 0, el: 0, er: 0,
  open: 1, joy: 0, mouth: 0, gx: 0, gy: 0, pupil: 1,
  ball: 0, bax: 0, baz: 1.5, bs: 0,
}
const SIT = {
  hy: 0.66, hz: -0.4, cy: 1.2, cz: 0.12, arch: 0.02, ny: 0.84, nz: 0.34, hP: 0.1, fat: 1.04,
  ax: 0.21, az: 0.42, bx: -0.21, bz: 0.42, dx: 0.52, dz: 0.12, ex: -0.52, ez: 0.12,
  tp: -1.15, tc: 1.2, ts: -0.6, tw: -1.9,
}
const LIE = {
  hy: 0.6, hz: -0.72, cy: 0.66, cz: 0.4, arch: 0.02, ny: 0.8, nz: 0.42, fat: 1.08,
  ax: 0.26, az: 1.12, bx: -0.26, bz: 1.12, dx: 0.56, dz: -0.35, ex: -0.56, ez: -0.35,
  tp: -0.9, tc: 1, ts: -0.4, tw: -1.7,
}
const CURL = {                                          // the back curves away from the viewer, head and tail tuck in
  hx: -0.05, hy: 0.62, hz: -0.55, cx: 0.05, cy: 0.6, cz: 0.5, bend: 0.5, fat: 1.12,
  nx: -0.6, ny: 0.16, nz: 0.12, hY: -0.95, hP: -0.1, hR: 0.12,
  ax: -0.2, az: 0.95, bx: -0.55, bz: 0.75, dx: -0.1, dz: -0.3, ex: -0.5, ez: -0.4,
  tp: -0.5, tc: 0.2, ts: -0.95, tw: -1.5, open: 0, joy: 0, eo: 0.12, eb: 0.1,
}

/** One foot of a gait: on the floor for `duty` of the cycle, then lifted back to the front. */
function foot(ph, len, lift, duty) {
  ph = ((ph % 1) + 1) % 1
  if (ph < duty) return [len * (1 - 2 * ph / duty), 0]
  const s = (ph - duty) / (1 - duty)
  return [-len + 2 * len * ease(s), lift * sin(s * PI)]
}
function gait(t, T, len, lift, duty, phases) {
  const o = {}
  'abde'.split('').forEach((k, i) => {
    const [z, y] = foot(t / T + phases[i], len, lift, duty)
    o[k + 'z'] = STAND[k + 'z'] + z; o[k + 'y'] = STAND[k + 'y'] + y
  })
  return o
}

/** Three marks drifting up one after another. */
const rise = (kind, t, T, x, y, s) => [0, 1, 2].map(i => {
  const u = ((t / T + i / 3) % 1)
  return [kind, x + (kind === 'z' ? u * 0.55 : sin(u * 5 + i * 2.1) * 0.12 + (i - 1) * 0.42), y + u * 0.95, s * (0.55 + 0.6 * u), min(1, u * 6) * min(1, (1 - u) * 3)]
})

export const CLIPS = {
  idle(t) {
    const b = sin(t * TAU / 2.8), look = kf(t % 9, 1.2, 0, 1.7, 0.55, 3.6, 0.55, 4.2, -0.5, 6.2, -0.5, 6.8, 0)
    return {
      cy: 1.02 + b * 0.014, ny: 0.86 + b * 0.012, fat: 1 + b * 0.012, hY: look, hR: look * 0.14, hP: 0.12 + sin(t * 0.9) * 0.03, gx: look * 0.7,
      ts: sin(t * 1.5) * 0.28, tw: 0.3 + sin(t * 1.5 - 0.9) * 0.7, tc: 0.9 + sin(t * 1.1) * 0.2, open: blink(t), el: twitch(t, 1.9), er: twitch(t, 4.4),
    }
  },
  walk(t) {
    const T = 0.72, u = t / T * TAU
    return {
      ...gait(t, T, 0.3, 0.24, 0.6, [0.25, 0.75, 0, 0.5]),
      hy: 0.98 + sin(u * 2) * 0.025, cy: 1.02 - sin(u * 2 - 0.6) * 0.025, bend: sin(u) * 0.045, hx: sin(u) * 0.035, cx: -sin(u) * 0.03,
      hR: sin(u) * 0.05, hP: 0.1 + sin(u * 2 - 1.2) * 0.035, ny: 0.86 + sin(u * 2 - 1) * 0.02,
      tp: 1.15, tc: 0.7 + sin(u * 2) * 0.1, ts: sin(u - 0.5) * 0.12, tw: sin(u - 1.4) * 0.5, open: blink(t),
    }
  },
  run(t) {
    const T = 0.42, u = t / T * TAU, s = sin(u)
    return {
      ...gait(t, T, 0.5, 0.34, 0.42, [0.5, 0.6, 0, 0.1]), y: max(0, sin(u + 0.6)) * 0.22, pitch: s * 0.1,
      arch: 0.1 + s * 0.12, hz: -0.72 + s * 0.08, cz: 0.5 - s * 0.08, nz: 0.6, ny: 0.72, hP: 0.12 - s * 0.1,
      tp: 0.35 + s * 0.15, tc: 0.5 - s * 0.3, tw: 0.2, eb: 0.28, eo: 0.12,
    }
  },
  sit(t) {
    const b = sin(t * TAU / 3), look = kf(t % 8, 2, 0, 2.5, -0.45, 4.4, -0.45, 5, 0.25, 6.4, 0.25, 7, 0)
    return { ...SIT, cy: 1.2 + b * 0.014, fat: 1.04 + b * 0.012, hY: look, hR: look * 0.2, gx: look * 0.6, tw: -1.9 + sin(t * 1.7) * 0.35, tc: 1.2 + max(0, sin(t * 1.7 - 1)) * 0.6, open: blink(t + 1), el: twitch(t, 3) }
  },
  lie(t) {
    const b = sin(t * TAU / 3.2)
    return { ...LIE, cy: 0.66 + b * 0.012, fat: 1.08 + b * 0.014, hP: 0.02 + b * 0.015, open: 0.9 * blink(t), hR: sin(t * 0.7) * 0.06, tw: -1.7 + sin(t * 1.3) * 0.4 }
  },
  sleep(t) {
    const b = sin(t * TAU / 4.2)
    return { ...CURL, yaw: 0.4, fat: 1.12 + b * 0.03, arch: b * 0.02, ny: 0.16 + b * 0.012, er: twitch(t, 3.1), marks: rise('z', t, 3.6, 1.2, 1.9, 0.2) }
  },
  stretch(t) {                                          // wake up: long play-bow, big yawn, a shake of the head
    const k = kf(t, 0.1, 0, 0.8, 1, 2.1, 1, 2.7, 0), y = kf(t, 0.7, 0, 1.15, 1, 1.9, 1, 2.2, 0), s = t > 2.7 && t < 3.3 ? sin((t - 2.7) * 32) * sin((t - 2.7) / 0.6 * PI) : 0
    return {
      hy: 0.98 + 0.2 * k, hz: -0.72 - 0.1 * k, cy: 1.02 - 0.5 * k, cz: 0.5 + 0.1 * k, arch: -0.12 * k, ny: 0.86 - 0.12 * k, nz: 0.5 + 0.1 * k,
      az: 0.55 + 1.0 * k, bz: 0.55 + 1.0 * k, ax: 0.33 - 0.05 * k, bx: -0.33 + 0.05 * k, dz: -0.78 - 0.12 * k, ez: -0.78 - 0.12 * k,
      hP: 0.12 + 0.3 * y, mouth: y * 1.1, open: y > 0.35 || abs(s) > 0.05 ? 0 : 1, eb: 0.35 * k, eo: 0.2 * k, hR: s * 0.35, el: s * 0.3, er: -s * 0.3,
      tp: 1 + 0.25 * k, tc: 0.9 + 0.8 * k, tw: 0.3 + sin(t * 9) * 0.25 * k,
    }
  },
  groom(t) {                                            // lick the paw, then wipe the cheek three times
    const c = t % 3.2, up = kf(c, 0, 0, 0.35, 1, 2.8, 1, 3.15, 0), w = c > 1.2 && c < 2.8 ? sin((c - 1.2) / 1.6 * PI * 6 - PI / 2) * 0.5 + 0.5 : 0
    const lick = c > 0.4 && c < 1.2 ? 0.5 + 0.5 * sin((c - 0.4) / 0.8 * TAU * 2 - PI / 2) : 0, wipe = kf(c, 1.1, 0, 1.3, 1, 2.75, 1, 2.95, 0)
    return {
      ...SIT, bx: -0.21 - up * (0.02 + wipe * 0.4), by: 0.19 + up * (1.05 + wipe * (0.2 + w * 0.42)), bz: 0.42 + up * (0.66 + wipe * (0.1 - w * 0.08)),
      hR: up * (0.06 + wipe * 0.2 + w * 0.08), hP: 0.1 - up * 0.3 + lick * 0.08, hY: -up * (0.05 + wipe * 0.12), open: up > 0.6 ? 0 : 1, joy: up, mouth: lick * 0.35, er: wipe * w * 0.3,
      tw: -1.9 + sin(t * 2) * 0.3,
    }
  },
  play(t) {                                             // sit low and bat a ball of yarn with one paw, then the other
    const T = 1.1, s = sin(t / T * TAU), l = max(0, sin(t / T * TAU + 0.7)), r = max(0, sin(t / T * TAU + 0.7 + PI))
    const bx = -sin(t / T * TAU - 0.35) * 0.42
    return {
      ...SIT, cy: 1.06, cz: 0.3, ny: 0.8, nz: 0.42, ball: 1, bax: bx, baz: 1.45, bs: t * 0.4 + bx * 2.6,
      ax: 0.28 + l * 0.02 - l * l * 0.1, ay: 0.19 + l * 0.72, az: 0.5 + l * 0.6, bx: -0.28 + r * r * 0.1, by: 0.19 + r * 0.72, bz: 0.5 + r * 0.6,
      hY: bx * 0.75, hR: -s * 0.07, hP: -0.12, gx: bx * 0.9, gy: -0.6, pupil: 1.18, cx: -s * 0.05, open: 1, tp: -0.7, tc: 1.1, tw: -1.2 + s * 0.6, eb: -0.12,
    }
  },
  pounce(t) {                                           // crouch and wiggle, leap, land, settle
    const c = kf(t, 0, 0, 0.3, 1, 0.95, 1, 1.05, 0), a = t > 1.0 && t < 1.5 ? (t - 1.0) / 0.5 : 0, j = 4 * a * (1 - a), l = kf(t, 1.48, 0, 1.56, 1, 1.9, 0)
    const w = t > 0.3 && t < 1 ? sin(t * 28) : 0, f = a > 0 ? 1 - 2 * a : 0
    return {
      y: j * 0.95, pitch: f * 0.5 * (a > 0 ? 1 : 0), hy: 0.98 - 0.22 * c - 0.3 * l, cy: 1.02 - 0.5 * c - 0.36 * l, hx: w * 0.08, cz: 0.5 + 0.12 * j, hz: -0.72 - 0.12 * j,
      ny: 0.86 - 0.14 * c, nz: 0.5 + 0.12 * c, hP: 0.12 + 0.12 * c - f * 0.2, az: 0.55 + 0.35 * c + 0.7 * j + 0.2 * l, bz: 0.55 + 0.35 * c + 0.7 * j + 0.2 * l,
      ay: 0.19 + j * 0.5, by: 0.19 + j * 0.5, dz: -0.78 - 0.6 * j + 0.2 * c, ez: -0.78 - 0.6 * j + 0.2 * c, dy: 0.19 + 0.2 * j, ey: 0.19 + 0.2 * j,
      pupil: 1 + 0.22 * max(c, j), gy: -0.3 * c, eb: 0.25 * j, tp: 1 - 0.9 * c - 0.5 * j, tc: 0.9 - 0.4 * c, ts: w * 0.15, tw: 0.3 + w * 0.6, fat: 1 + 0.08 * l,
    }
  },
  roll(t) {                                             // flop over, wriggle on the back, roll on round
    const k = kf(t, 0, 0, 0.35, 1, 3.5, 1, 3.95, 0), r = kf(t, 0.3, 0, 1.05, PI, 2.7, PI, 3.5, TAU), up = (1 - cos(r)) / 2, w = sin(t * 9) * up
    return {
      ...mix(STAND, LIE, k), roll: r + sin(t * 4.5) * 0.12 * up, cy: 1.02 - 0.3 * k, hy: 0.98 - 0.24 * k,
      ax: 0.33 - 0.05 * k, bx: -0.33 + 0.05 * k, az: 0.55 + 0.4 * k - 0.3 * up + w * 0.12, bz: 0.55 + 0.4 * k - 0.3 * up - w * 0.12, ay: 0.19 - 0.42 * up + w * 0.08, by: 0.19 - 0.42 * up - w * 0.08,
      dx: 0.36 + 0.08 * k, ex: -0.36 - 0.08 * k, dz: -0.78 + 0.1 * k - w * 0.1, ez: -0.78 + 0.1 * k + w * 0.1, dy: 0.19 - 0.3 * up, ey: 0.19 - 0.3 * up,
      ny: 0.86 - 0.3 * k - 0.72 * up, nz: 0.5 + 0.3 * k + 0.12 * up, hP: 0.12 - 0.62 * up, eo: 0.35 * up, hR: -sin(r) * 0.3 + sin(t * 4.5 - 0.6) * 0.14 * up,
      open: up > 0.7 ? 0 : 1, joy: 1, mouth: up > 0.9 ? 0.3 : 0, tp: 0.4, tc: 0.4, tw: sin(t * 5) * 0.9, bend: sin(t * 4.5) * 0.12 * up,
    }
  },
  spin(t) {                                             // chase the tail: two turns, a dizzy stop
    const k = kf(t, 0, 0, 0.3, 1, 2.2, 1, 2.6, 0), d = kf(t, 2.4, 0, 2.7, 1, 3.6, 0)
    return {
      ...gait(t, 0.4, 0.26 * k, 0.26 * k, 0.5, [0.5, 0, 0, 0.5]), yaw: kf(t, 0.1, 0, 0.5, -0.9, 2, -TAU * 2 + 0.6, 2.5, -TAU * 2), bend: 0.5 * k, y: abs(sin(t * 15.7)) * 0.06 * k,
      cx: -0.2 * k, hx: -0.14 * k, nx: -0.24 * k, hY: -0.95 * k, hR: 0.16 * k + sin(t * 9) * 0.12 * d, hP: 0.02, gx: -0.7 * k, tp: 0.9 - 0.6 * k, tc: 0.7 - 0.4 * k, ts: -0.8 * k, tw: 0.3 - 1.5 * k,
      open: d > 0.3 ? 0 : 1, joy: 1, pupil: 1.12,
    }
  },
  love(t) {                                             // stroked: eyes shut, kneading, leaning into the hand
    const s = sin(t * TAU / 1.3), l = max(0, sin(t * TAU / 0.65)), r = max(0, -sin(t * TAU / 0.65))
    return { ay: 0.19 + l * 0.14, by: 0.19 + r * 0.14, hR: s * 0.2, hY: s * 0.16, nx: s * 0.06, cx: s * 0.03, hP: 0.2, open: 0, joy: 1, eb: 0.12, eo: 0.1, tp: 1.35, tc: 0.25, tw: sin(t * 26) * 0.07 + s * 0.3, arch: 0.05, marks: rise('heart', t, 2.4, 0.1, 3.0, 0.15) }
  },
  meow(t) {
    const m = kf(t, 0.15, 0, 0.35, 1, 0.8, 0.85, 1.05, 0)
    return { ...SIT, mouth: m * 0.85, hP: 0.1 + m * 0.24, ny: 0.84 + m * 0.05, cy: 1.2 + m * 0.03, open: 1 - m * 0.99, joy: 1, eb: m * 0.1, tw: -1.9 + sin(t * 3) * 0.3 }
  },
}

/** Seconds of the clips that play once; the others loop. */
export const ONCE = { groom: 3.2, meow: 1.05, love: 2.6, play: 4.4, pounce: 1.95, spin: 3.6, roll: 3.95, stretch: 3.35 }
/** Cat units per second at which the feet don't slide. */
export const SPEED = { walk: 1.24, run: 5.1 }

/** Blend two poses; anything missing comes from STAND. Marks belong to the second pose. */
export function mix(a, b, k) {
  const o = {}
  for (const n in STAND) {
    const to = b[n] ?? STAND[n]
    let from = a[n] ?? STAND[n]
    if (n === 'yaw' || n === 'roll') from += TAU * Math.round((to - from) / TAU)   // turn the short way round
    o[n] = from * (1 - k) + to * k
  }
  o.ball = b.ball || a.ball ? 1 : 0
  o.marks = k > 0.6 ? b.marks : undefined
  return o
}
/** The same pose seen in a mirror: left and right trade places (for a cat facing the other way). */
function mirror(p) {
  const o = { ...p }
  for (const n of ['hx', 'cx', 'nx', 'bend', 'hY', 'hR', 'ts', 'tw', 'gx', 'roll', 'yaw', 'bax']) o[n] = -p[n]
  for (const [m, n] of ['ab', 'de']) for (const c of 'xyz') { const q = c === 'x' ? -1 : 1; o[m + c] = q * p[n + c]; o[n + c] = q * p[m + c] }
  o.el = p.er; o.er = p.el
  o.marks = p.marks?.map(([kind, x, ...rest]) => [kind, -x, ...rest])
  return o
}
/** A clip as seen on the page: three-quarter view, heading right (dir 1) or left (-1). */
export function poseAt(clip, t, dir = 1) {
  const p = { ...STAND, ...CLIPS[clip](t) }, o = dir < 0 ? mirror(p) : p
  o.yaw += dir * (SPEED[clip] ? 1.12 : 0.8)
  return o
}
