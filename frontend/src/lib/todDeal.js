/* Truth or Dare: which prompt comes next. No React, no network.

   One game lasts as long as the page is open. A card counts as used from the
   moment it is turned over, and stays used through every round and a change of
   level. When a level has no unused truth (or dare) left, only that pile is
   shuffled back in, minus the half of it the table saw last.

   Some old prompts ask the same thing in other words. They keep their own ids,
   because ratings are stored by id, and carry `same_as`; the whole group
   counts as one prompt. */

export const promptKey = (p) => p.same_as || p.id

export const newGame = () => ({
  used: new Set(),   // keys turned over since their pile was last shuffled
  seen: [],          // every key turned over, in order
})

/* Turn over one card of `kind`. `prompt` is null when the level has none. */
export function turn(game, pool, kind, random = Math.random) {
  const pile = pool.filter(p => p.kind === kind)
  const unused = (used) => pile.filter(p => !used.has(promptKey(p)))
  let { used } = game
  let fresh = unused(used)
  const reshuffled = !fresh.length && pile.length > 0
  if (reshuffled) {
    const keys = new Set(pile.map(promptKey))
    const order = game.seen.filter(k => keys.has(k))
    const latest = order.slice(order.length - Math.floor(keys.size / 2))
    used = new Set([...used].filter(k => !keys.has(k) || latest.includes(k)))
    fresh = unused(used)
  }
  const prompt = fresh[Math.floor(random() * fresh.length)] || null
  if (!prompt) return { game, prompt, reshuffled }
  const key = promptKey(prompt)
  return { game: { used: new Set([...used, key]), seen: [...game.seen, key] }, prompt, reshuffled }
}
