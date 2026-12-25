/* Truth or Dare: which prompt comes next. No React, no network.

   One game lasts as long as the page is open. A prompt counts as used once
   somebody has turned it over, and stays used through a new deal and a change
   of level. When a level has no unused truth (or dare) left, only that pile is
   shuffled back in, minus what the table has just seen.

   Some old prompts ask the same thing in other words. They keep their own ids,
   because ratings are stored by id, and carry `same_as`; the deal treats the
   whole group as one prompt. */

export const promptKey = (p) => p.same_as || p.id

export const newGame = () => ({
  cards: { truth: null, dare: null },
  used: new Set(),   // keys turned over since their pile was last shuffled
  round: [],         // keys turned over since the last deal
})

/* One card. `avoid` is off limits as long as anything else is left;
   `recent` stays out of a fresh shuffle in the same way. */
function draw(pool, kind, used, avoid, recent, random) {
  const pile = pool.filter(p => p.kind === kind)
  const pick = (blocked) => {
    const list = pile.filter(p => !blocked.has(promptKey(p)))
    return list.length ? list[Math.floor(random() * list.length)] : null
  }

  const next = pick(new Set([...used, ...avoid]))
  if (next || !pile.length) return { prompt: next, used, reshuffled: false }

  // The pile is used up. When the recent cards are the whole pile (a table
  // that only swaps), hold back the latest half; the cards on the table go last.
  const keys = new Set(pile.map(promptKey))
  const inPile = recent.filter(k => keys.has(k))
  const latest = inPile.slice(inPile.length - Math.floor(keys.size / 2))
  for (const keep of [[...recent, ...avoid], [...latest, ...avoid], avoid, []]) {
    const prompt = pick(new Set(keep))
    if (prompt) {
      const left = [...used].filter(k => !keys.has(k) || keep.includes(k))
      return { prompt, used: new Set(left), reshuffled: true }
    }
  }
}

/* Two new face-down cards. Returns the next game and the kinds whose pile had
   to be shuffled again. */
export function deal(game, pool, random = Math.random) {
  const truth = draw(pool, 'truth', game.used, [], game.round, random)
  const onTable = truth.prompt ? [promptKey(truth.prompt)] : []
  const dare = draw(pool, 'dare', truth.used, onTable, game.round, random)
  return {
    game: { cards: { truth: truth.prompt, dare: dare.prompt }, used: dare.used, round: [] },
    reshuffled: [truth.reshuffled && 'truth', dare.reshuffled && 'dare'].filter(Boolean),
  }
}

/* Replace one card and leave the other where it is. */
export function swapCard(game, pool, kind, random = Math.random) {
  const onTable = Object.values(game.cards).filter(Boolean).map(promptKey)
  const next = draw(pool, kind, game.used, onTable, game.round, random)
  if (!next.prompt) return { game, reshuffled: [] }
  return {
    game: { ...game, cards: { ...game.cards, [kind]: next.prompt }, used: next.used },
    reshuffled: next.reshuffled ? [kind] : [],
  }
}

/* A card was turned over: from here on it is used. */
export function markSeen(game, prompt) {
  const key = promptKey(prompt)
  return { ...game, used: new Set([...game.used, key]), round: [...game.round, key] }
}
