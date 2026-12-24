/* How big the sleigh team is drawn. Numbers only, so `node --test` runs it. */

// The drawing is 62 units tall; the sleigh with one reindeer is 164 wide,
// with two 244. The team is sized to the free space it is given.
const ART_H = 62
const ONE_W = 164
const TWO_W = 244
const MAX_H_WIDE = 44
const MAX_H_PHONE = 30
const MIN_H = 18             // below this it is a smudge: show nothing
const TWO_DEER_MIN_H = 30
const SIDE_ROOM = 8

/** How to draw the team in a track `width` px wide. */
export function fitTeam(width, phone) {
  const maxH = phone ? MAX_H_PHONE : MAX_H_WIDE
  const room = width - SIDE_ROOM
  const two = Math.min(maxH, (room * ART_H) / TWO_W)
  if (!phone && two >= TWO_DEER_MIN_H) return { deer: 2, height: Math.floor(two) }
  const one = Math.min(maxH, (room * ART_H) / ONE_W)
  if (one >= MIN_H) return { deer: 1, height: Math.floor(one) }
  return { deer: 0, height: 0 }
}
