import { ONCE, SPEED } from './catClips.js'

/**
 * What a member's cat does around the shell, as numbers only (components/PetCompanion.jsx draws it).
 * There is one cat: it naps on the navigation bar, wakes up, runs off its right end, comes into the
 * top bar from the left, sits down halfway, runs on across and goes back to its nap.
 *
 * `x` is the place along the lane, 0 to 1. A step runs `to` a place or lasts `s` seconds.
 * Reaching 0 or 1 means running all the way out of sight.
 */
const NAP_S = 60
const FIRST_NAP_S = 12
export const PERCH = 0.74
const OUT = 2.6                       // cat units past the edge at which nothing of it shows

const ROUNDS = {
  nav: [{ clip: 'run', to: PERCH }, { clip: 'sleep', s: NAP_S }, { clip: 'stretch', s: ONCE.stretch }, { clip: 'run', to: 1 }],
  topbar: [{ clip: 'run', to: 0.5 }, { clip: 'sit', s: 4 }, { clip: 'run', to: 1 }],
}
const NAP = 1                         // the nap's place in the nav round
const DOOR = { nav: 2, topbar: -1 }   // the end it comes in from; `advance` brings it to just out of sight
const other = (spot) => (spot === 'nav' ? 'topbar' : 'nav')

/** Put the cat somewhere: asleep on the navigation bar, or coming into the top bar. */
export const place = (cat, spot) => Object.assign(cat, spot === 'nav'
  ? { spot, i: NAP, x: PERCH, dir: 1, age: 0 }
  : { spot, i: 0, x: DOOR[spot], dir: 1, age: 0 })

export const newCat = () => ({ ...place({}, 'nav'), age: NAP_S - FIRST_NAP_S })

/** The step it is on. With no navigation bar to go back to, it naps in the top bar instead of sitting down. */
export function stepOf(cat, alone) {
  const step = ROUNDS[cat.spot][cat.i]
  return alone && step.clip === 'sit' ? ROUNDS.nav[NAP] : step
}

/**
 * Move on by `dt` seconds. `width` = the lane in cat units, `pace` = the length of its steps,
 * `alone` = there is no other lane to go to, so it stays in this one.
 */
export function advance(cat, dt, { width, pace = 1, alone = false }) {
  const step = stepOf(cat, alone)
  cat.age += dt
  cat.x = Math.min(1 + OUT / width, Math.max(-OUT / width, cat.x))
  if (step.to === undefined) {
    if (cat.age < step.s || (alone && cat.spot === 'nav')) return
  } else {
    const goal = step.to === 0 ? -OUT / width : step.to === 1 ? 1 + OUT / width : step.to
    const way = SPEED[step.clip] * pace * dt / width
    cat.dir = goal < cat.x ? -1 : 1
    if (Math.abs(goal - cat.x) > way) { cat.x += cat.dir * way; return }
    cat.x = goal
  }
  cat.age = 0
  if (++cat.i < ROUNDS[cat.spot].length) return
  cat.i = 0
  if (!alone) cat.spot = other(cat.spot)
  cat.x = DOOR[cat.spot]
}
