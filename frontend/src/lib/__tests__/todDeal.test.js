import test from 'node:test'
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { newGame, promptKey, turn } from '../todDeal.js'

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
/** Turn over `n` cards of `kind`; the last game and every result. */
function play(game, pool, kind, n, random = seeded(7)) {
  const turns = []
  for (let i = 0; i < n; i++) { turns.push(turn(game, pool, kind, random)); game = turns[i].game }
  return { game, turns, keys: turns.map(x => x.prompt && promptKey(x.prompt)) }
}

test('no card comes back until its pile is used up, then only that pile is shuffled', () => {
  for (const l of ['ice', 'normal', 'adult']) {
    const pool = level(l)
    const n = size(pool, 'truth')
    const dares = play(newGame(), pool, 'dare', 5)
    const { game, turns, keys } = play(dares.game, pool, 'truth', n)
    assert.equal(new Set(keys).size, n, `${l}: a truth came back`)
    assert.ok(turns.every(x => !x.reshuffled && x.prompt.kind === 'truth'), `${l}: shuffled early`)
    const again = turn(game, pool, 'truth', seeded(1))
    assert.equal(again.reshuffled, true)
    assert.ok(dares.keys.every(k => again.game.used.has(k)), `${l}: the dares were shuffled too`)
  }
})

test('after a shuffle the half seen last stays out', () => {
  const pool = make('truth', 10)
  for (let seed = 0; seed < 40; seed++) {
    const { game, keys } = play(newGame(), pool, 'truth', 10, seeded(seed))
    const next = play(game, pool, 'truth', 5, seeded(seed + 100))
    assert.deepEqual(next.turns.map(x => x.reshuffled), [true, false, false, false, false])
    assert.deepEqual([...next.keys].sort(), keys.slice(0, 5).sort())
  }
})

test('old prompts that ask the same thing count as one', () => {
  const pool = [...make('truth', 1), { ...make('truth', 1, 'copy')[0], same_as: 'truth-0' }, ...make('truth', 1, 'other')]
  for (let seed = 0; seed < 20; seed++) {
    const { turns, keys } = play(newGame(), pool, 'truth', 2, seeded(seed))
    assert.deepEqual([...keys].sort(), ['other-0', 'truth-0'])
    assert.ok(turns.every(x => !x.reshuffled))
  }
})

test('a change of level keeps the record', () => {
  const ice = level('ice')
  const first = play(newGame(), ice, 'truth', 10)
  const between = play(first.game, level('normal'), 'truth', 10)
  const rest = play(between.game, BANK, 'truth', size(BANK, 'truth') - new Set([...first.keys, ...between.keys]).size)
  assert.ok(rest.turns.every(x => !x.reshuffled))
  assert.ok(!rest.keys.some(k => first.keys.includes(k) || between.keys.includes(k)))
})

test('a pile of one comes back, an empty one gives nothing', () => {
  const one = play(newGame(), make('dare', 1), 'dare', 2)
  assert.deepEqual(one.keys, ['dare-0', 'dare-0'])
  assert.equal(one.turns[1].reshuffled, true)
  assert.deepEqual(turn(newGame(), make('dare', 1), 'truth'), { game: newGame(), prompt: null, reshuffled: false })
})

test('turning a card leaves the game before it as it was', () => {
  const game = newGame()
  turn(game, level('ice'), 'truth')
  assert.deepEqual(game, newGame())
})
