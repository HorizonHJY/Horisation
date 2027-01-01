/* Who's the Cat King — the parts of the page that are arithmetic.
   No React, no DOM: unit-tested in __tests__/catKing.test.js. */

/** The order the settings are shown in (the API sends them as an object). */
export const SETTING_KEYS = ['turn', 'goal']

/** Six coats and a seat number tell ten players apart; seat 1 is the site's own cat. */
const BREEDS = ['tuxedo', 'calico', 'blue', 'golden', 'black', 'siamese']
export const breedOf = (seat) => BREEDS[((seat || 1) - 1) % BREEDS.length]

/** The waiting room and the final score change on other people's time. */
export const pollMs = (phaseName) => (['lobby', 'over', 'playing'].includes(phaseName) ? 3000 : 1000)

/** Cat heads on a card, as cat_king.heads() counts them. */
export function heads(card) {
  if (card === 55) return 7
  if (card % 11 === 0) return 5
  if (card % 10 === 0) return 3
  return card % 5 === 0 ? 2 : 1
}
export const headsIn = (cards) => cards.reduce((n, c) => n + heads(c), 0)

const HOLD = 0.9      // seconds the taken cards stay on the table under the one that takes them

/** The table as it is at `now` (server seconds). Every step says when it
 *  happens, so a phone that was asleep draws the same table as the rest.
 *    rows     the cards of each row, a taken row still whole while it is held
 *    taking   the rows being taken right now
 *    placed   the cards of this turn that have reached a row
 *    pending  {user: heads} already in `seats` but not yet shown to happen */
export function tableAt(match, now) {
  const rows = match.rows.map(r => [...r])
  const taking = [], placed = [], pending = {}
  for (const { user, card, row, took, at } of match.steps) {
    const held = took.length > 0 && now < at + HOLD
    if (held) pending[user] = (pending[user] || 0) + headsIn(took)
    if (now < at) continue
    placed.push(card)
    if (held) taking.push(row)
    const low = card < rows[row].at(-1)      // below every row: it starts this one once the cards are gone
    if (!took.length || (held && !low)) rows[row].push(card)
    else if (!held) rows[row] = [card]
  }
  return { rows, taking, placed, pending }
}

/** Fewest cat heads first; equal scores keep their seats. */
export function ranking(players, seats, pending = {}) {
  return players
    .filter(p => seats[p.username])
    .map(p => ({ ...p, ...seats[p.username], total: seats[p.username].total - (pending[p.username] || 0) }))
    .sort((a, b) => a.total - b.total || a.seat - b.seat)
}
