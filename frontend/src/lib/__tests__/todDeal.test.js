import test from 'node:test'
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { deal, markSeen, newGame, promptKey, swapCard } from '../todDeal.js'

const BANK = JSON.parse(readFileSync(
  new URL('../../../../Backend/data/tod_prompts.json', import.meta.url), 'utf8')).prompts
const level = (l) => BANK.filter(p => p.level === l)
const size = (pool, kind) => new Set(pool.filter(p => p.kind === kind).map(promptKey)).size
const make = (kind, n, prefix = kind) =>
  Array.from({ length: n }, (_, i) => ({ id: `${prefix}-${i}`, kind, level: 'ice', text: `${prefix} ${i}` }))

// A repeatable random source, so a failure can be replayed.
const seeded = (seed) => () => {
  seed = (seed * 1664525 + 1013904223) % 4294967296
  return seed / 4294967296
}
const flipBoth = (g) => markSeen(markSeen(g, g.cards.truth), g.cards.dare)

test('dealing again never repeats a card until the pile is used up', () => {
  for (const l of ['ice', 'normal', 'adult']) {
    const pool = level(l)
    const random = seeded(7)
    const rounds = Math.min(size(pool, 'truth'), size(pool, 'dare'))
    const seen = new Set()
    let game = newGame()
    for (let i = 0; i < rounds; i++) {
      const next = deal(game, pool, random)
      assert.deepEqual(next.reshuffled, [], `${l}: shuffled early in round ${i}`)
      for (const card of Object.values(next.game.cards)) {
        assert.ok(!seen.has(promptKey(card)), `${l}: ${card.id} came back in round ${i}`)
        seen.add(promptKey(card))
      }
      game = flipBoth(next.game)
    }
  }
})

test('swapping uses the same record as dealing', () => {
  const pool = level('ice')
  const random = seeded(11)
  let game = deal(newGame(), pool, random).game
  const seen = new Set()
  for (let i = 0; i < size(pool, 'truth'); i++) {
    assert.ok(!seen.has(promptKey(game.cards.truth)))
    seen.add(promptKey(game.cards.truth))
    game = markSeen(game, game.cards.truth)
    if (i % 3 === 0) game = deal(game, pool, random).game
    else game = swapCard(game, pool, 'truth', random).game
  }
  assert.equal(seen.size, size(pool, 'truth'))
})

test('changing level keeps the record, random included', () => {
  const random = seeded(3)
  const seen = new Set()
  let game = newGame()
  // 20 rounds in each of the four modes, back and forth.
  for (let i = 0; i < 80; i++) {
    const pool = [BANK.filter(p => p.level !== 'adult'), level('ice'), level('normal'), level('adult')][i % 4]
    const next = deal(game, pool, random)
    assert.deepEqual(next.reshuffled, [])
    for (const card of Object.values(next.game.cards)) {
      assert.ok(!seen.has(promptKey(card)), `${card.id} repeated in round ${i}`)
      seen.add(promptKey(card))
    }
    game = flipBoth(next.game)
  }
})

test('a card nobody turned over is not used up', () => {
  const pool = [...make('truth', 1), ...make('dare', 2)]
  let game = deal(newGame(), pool).game
  game = markSeen(game, game.cards.dare)
  const next = deal(game, pool)
  assert.equal(next.game.cards.truth.id, 'truth-0')
  assert.deepEqual(next.reshuffled, [])
})

test('only the pile that ran out is shuffled, and the last card does not come straight back', () => {
  const pool = [...make('truth', 3), ...make('dare', 9)]
  for (let seed = 1; seed <= 200; seed++) {
    const random = seeded(seed)
    let game = newGame()
    for (let i = 0; i < 3; i++) game = flipBoth(deal(game, pool, random).game)
    const lastTruth = promptKey(game.cards.truth)
    const usedDares = [...game.used].filter(k => k.startsWith('dare'))

    const next = deal(game, pool, random)
    assert.deepEqual(next.reshuffled, ['truth'])
    assert.notEqual(promptKey(next.game.cards.truth), lastTruth)
    assert.ok(!usedDares.includes(promptKey(next.game.cards.dare)))
    assert.deepEqual([...next.game.used].filter(k => k.startsWith('dare')), usedDares)
  }
})

test('a pile that runs out halfway through a round does not repeat inside that round', () => {
  const pool = [...make('truth', 6), ...make('dare', 6)]
  for (let seed = 1; seed <= 200; seed++) {
    const random = seeded(seed)
    let game = newGame()
    // Four truths go in earlier rounds, so two are left for a round that takes five.
    for (let i = 0; i < 4; i++) game = flipBoth(deal(game, pool, random).game)
    game = deal(game, pool, random).game
    const round = []
    const shuffles = []
    for (let i = 0; i < 5; i++) {
      round.push(promptKey(game.cards.truth))
      game = markSeen(game, game.cards.truth)
      const next = swapCard(game, pool, 'truth', random)
      shuffles.push(next.reshuffled.length)
      game = next.game
    }
    assert.equal(new Set(round).size, 5, round.join())
    assert.deepEqual(shuffles, [0, 1, 0, 0, 0])
  }
})

test('the dare pile is shuffled the same way', () => {
  const pool = [...make('truth', 9), ...make('dare', 3)]
  for (let seed = 1; seed <= 200; seed++) {
    const random = seeded(seed)
    let game = newGame()
    for (let i = 0; i < 3; i++) game = flipBoth(deal(game, pool, random).game)
    const next = deal(game, pool, random)
    assert.deepEqual(next.reshuffled, ['dare'])
    assert.notEqual(promptKey(next.game.cards.dare), promptKey(game.cards.dare))
  }
})

test('a table that only swaps never gets a card back soon after a shuffle', () => {
  for (const n of [2, 3, 20]) {
    const pool = make('truth', n)
    const gap = Math.floor(n / 2)
    for (let seed = 1; seed <= 100; seed++) {
      const random = seeded(seed)
      let game = deal(newGame(), pool, random).game
      const seen = []
      for (let i = 0; i < n * 3; i++) {
        const k = promptKey(game.cards.truth)
        assert.ok(!seen.slice(-gap).includes(k), `pile of ${n}: ${k} after ${seen.slice(-gap)}`)
        seen.push(k)
        game = swapCard(markSeen(game, game.cards.truth), pool, 'truth', random).game
      }
    }
  }
})

test('running out in one level leaves the other levels alone', () => {
  const ice = make('truth', 2, 'ice')
  const normal = make('truth', 4, 'normal')
  let game = newGame()
  const play = (pool) => { game = deal(game, pool).game; game = markSeen(game, game.cards.truth) }
  play(normal); play(ice); play(ice)
  const usedNormal = [...game.used].filter(k => k.startsWith('normal'))
  assert.equal(usedNormal.length, 1)
  const next = deal(game, ice)
  assert.deepEqual(next.reshuffled, ['truth'])
  assert.deepEqual([...next.game.used].filter(k => k.startsWith('normal')), usedNormal)
})

test('prompts that ask the same thing count as one', () => {
  const pool = [
    { id: 'a', kind: 'dare', text: 'x' },
    { id: 'b', kind: 'dare', text: 'x again', same_as: 'a' },
    { id: 'c', kind: 'dare', text: 'y' },
  ]
  for (let seed = 1; seed <= 50; seed++) {
    const random = seeded(seed)
    let game = deal(newGame(), pool, random).game
    const first = promptKey(game.cards.dare)
    game = markSeen(game, game.cards.dare)
    assert.notEqual(promptKey(deal(game, pool, random).game.cards.dare), first)
  }
})

test('the two cards on the table never ask the same thing', () => {
  const pool = [
    { id: 'a', kind: 'truth', text: 'x' },
    { id: 'b', kind: 'dare', text: 'x again', same_as: 'a' },
    { id: 'c', kind: 'dare', text: 'y' },
  ]
  for (let seed = 1; seed <= 50; seed++) {
    assert.equal(deal(newGame(), pool, seeded(seed)).game.cards.dare.id, 'c')
  }
})

test('tiny and empty piles still work', () => {
  assert.deepEqual(deal(newGame(), []).game.cards, { truth: null, dare: null })
  const one = make('truth', 1)
  let game = deal(newGame(), one).game
  game = markSeen(game, game.cards.truth)
  assert.equal(swapCard(game, one, 'truth').game.cards.truth.id, 'truth-0')
  assert.equal(deal(game, one).game.cards.truth.id, 'truth-0')
  assert.equal(deal(game, one).game.cards.dare, null)
})
