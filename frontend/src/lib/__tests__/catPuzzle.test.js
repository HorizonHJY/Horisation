// The cat puzzle: every shipped puzzle has one answer that reasoning reaches, and no level is a giveaway.
import test from 'node:test'
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { HEARTS, between, catsOn, changes, clash, isLost, isSolved, play, solutions, start } from '../catPuzzle.js'
import { CUES, SOUND_KEY, createCatSound } from '../catSound.js'
import { cueSeconds } from '../sound.js'
import { SIZES, connected, fits, reason } from '../../../../scripts/build-cat-levels.mjs'

const { start: starters, levels, daily } = JSON.parse(readFileSync(new URL('../../../../Backend/data/cat_levels.json', import.meta.url)))
const board = regions => ({ n: Math.sqrt(regions.length), regions })
const all = [...Object.values(starters), ...levels, ...daily]

test('the set: five to learn with, the SIZES, a year of daily puzzles, none twice', () => {
  assert.deepEqual(Object.values(starters).map(r => board(r).n), [5, 5, 5, 5, 5])
  for (const n in SIZES) assert.equal(levels.filter(l => board(l).n === Number(n)).length, SIZES[n].count)
  assert.equal(daily.length, 366)
  assert.ok(daily.every(d => board(d).n === 7))
  assert.equal(new Set(all).size, all.length)
})

test('every puzzle has n joined-up colours, exactly one solution, and needs no guess', () => {
  for (const regions of all) {
    const puzzle = board(regions)
    assert.equal(new Set(regions).size, puzzle.n, regions)
    assert.ok(connected(puzzle.n, regions), regions)
    assert.equal(solutions(puzzle, 2).length, 1, regions)
    assert.ok(reason(puzzle), regions)
  }
})

test('every level after the five is hard enough, and never four of a size in a row', () => {
  levels.forEach((regions, i) => {
    assert.ok(fits(board(regions).n, regions), regions)
    assert.ok(i < 3 || [1, 2, 3].some(k => levels[i - k].length !== regions.length), `level ${i + 1}`)
  })
})

test('the solver agrees with trying every arrangement', () => {
  const perms = list => list.length ? list.flatMap((x, i) => perms(list.toSpliced(i, 1)).map(p => [x, ...p])) : [[]]
  for (const regions of ['AABBBACBBDCCEDDCEEDDEEEDD', ...Object.values(starters)]) {
    const puzzle = board(regions)
    const brute = perms([0, 1, 2, 3, 4]).filter(p => p.every((c, r) => p.every((d, q) => !clash(puzzle, r * 5 + c, q * 5 + d))))
    assert.deepEqual(solutions(puzzle, 99), brute)
  }
})

test('a fast wipe skips no cell', () => {
  assert.deepEqual(between(5, 0, 4), [1, 2, 3, 4])
  assert.deepEqual(between(5, 20, 0), [15, 10, 5, 0])
  assert.deepEqual(between(5, 0, 24), [6, 12, 18, 24])
  assert.deepEqual(between(5, 7, 7), [])
})

test('a game: crosses, cats, hearts', () => {
  let game = start(board(starters[1]))
  const n = game.n, right = game.answer.map((c, r) => r * n + c), wrong = [...Array(n * n).keys()].filter(i => !right.includes(i))
  const move = (...m) => { game = m.reduce(play, game) }

  move({ type: 'toggle', cell: wrong[0] })
  assert.equal(game.marks[wrong[0]], 'cross')
  move({ type: 'toggle', cell: wrong[0] })
  assert.equal(game.marks[wrong[0]], '')

  move({ type: 'cat', cell: right[0] })
  assert.equal(catsOn(game), 1)
  move({ type: 'toggle', cell: right[0] }, { type: 'wipe', cells: [right[0], wrong[1], wrong[1]] }, { type: 'cat', cell: right[0] })
  assert.deepEqual([game.marks[right[0]], game.marks[wrong[1]], game.hearts], ['cat', 'cross', HEARTS])   // a cat stays under a wipe

  move({ type: 'cat', cell: wrong[0] })
  move({ type: 'toggle', cell: wrong[0] }, { type: 'cat', cell: wrong[0] })                                  // a miss stays, and costs once
  assert.deepEqual([game.marks[wrong[0]], game.hearts], ['miss', HEARTS - 1])
  move({ type: 'cat', cell: wrong[2] })
  assert.ok(isLost(game))
  const over = game
  move({ type: 'cat', cell: right[1] }, { type: 'toggle', cell: wrong[3] })
  assert.equal(game, over)

  move({ type: 'restart' }, ...right.map(cell => ({ type: 'cat', cell })))
  assert.ok(isSolved(game) && !isLost(game))
})

test('a wipe from a cross on clears crosses, never a cat or a miss', () => {
  const first = start(board(starters[1])), n = first.n, cat = first.answer[0], miss = (cat + 1) % n, row = [...Array(n).keys()]
  const played = [{ type: 'cat', cell: cat }, { type: 'cat', cell: miss }, { type: 'wipe', cells: row }].reduce(play, first)
  assert.deepEqual(played.marks.slice(0, n), row.map(c => c === cat ? 'cat' : c === miss ? 'miss' : 'cross'))
  const cleared = play(played, { type: 'wipe', cells: row, clear: true })
  assert.deepEqual(cleared.marks.slice(0, n), row.map(c => c === cat ? 'cat' : c === miss ? 'miss' : ''))
  assert.deepEqual(changes(played, cleared), Array(n - 2).fill('clear'))
})

test('a sound for every cell that changes, and for no other', () => {
  let game = start(board(starters[1]))
  const cell = r => r * game.n + game.answer[r], wrong = (game.answer[0] + 1) % game.n
  const hear = (move) => { const was = game; game = play(game, move); return changes(was, game) }
  assert.deepEqual(hear({ type: 'wipe', cells: [20, 21, 22] }), ['cross', 'cross', 'cross'])
  assert.deepEqual(hear({ type: 'wipe', cells: [21, 22, 23] }), ['cross'])
  assert.deepEqual(hear({ type: 'wipe', cells: [20, 21] }), [])
  assert.deepEqual(hear({ type: 'toggle', cell: 20 }), ['clear'])
  assert.deepEqual(hear({ type: 'cat', cell: wrong }), ['miss'])
  assert.deepEqual(hear({ type: 'cat', cell: wrong }), [])
  assert.deepEqual(hear({ type: 'restart' }), [])
  for (let r = 0; r < game.n; r++) assert.deepEqual(hear({ type: 'cat', cell: cell(r) }), [r < game.n - 1 ? 'cat' : 'done'])
  for (const cue of ['cross', 'clear']) assert.ok(cueSeconds(CUES[cue]) < .1, cue)
})

test('the tap that opens the sound is heard, later than that it is dropped', async () => {
  const store = new Map(), played = []
  globalThis.localStorage = { getItem: k => store.get(k) ?? null, setItem: (k, v) => store.set(k, v) }
  const param = { setValueAtTime() {}, exponentialRampToValueAtTime() {} }
  let allow
  class Context {
    state = 'suspended'; currentTime = 0
    resume() { return new Promise((done) => { const before = allow; allow = () => { before?.(); this.state = 'running'; done() } }) }
    createOscillator() { played.push(1); return { frequency: param, connect: node => node, start() {}, stop() {} } }
    createGain() { return { gain: param, connect: node => node } }
    close() {}
  }
  const now = Date.now, settle = () => new Promise(setImmediate)
  for (const [late, heard] of [[0, CUES.cross.length], [500, 0]]) {
    allow = null; played.length = 0
    const sound = createCatSound(Context)
    sound.unlock()
    for (const _ of [1, 2, 3]) assert.equal(sound.play('cross'), false)          // a swipe: one cue when the finger lifts
    Date.now = () => now() + late
    allow(); await settle()
    Date.now = now
    assert.equal(played.length, heard)
  }
  createCatSound(Context).setOn(false)
  assert.equal(store.get(SOUND_KEY), 'off')
})
