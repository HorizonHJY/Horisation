// The cat puzzle: every shipped puzzle has one answer that reasoning reaches, and is as hard as its place asks for.
import test from 'node:test'
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { HEARTS, WAYS, between, catsOn, changes, clash, isLost, isSolved, keep, play, resume, solutions, start, turned, wait } from '../catPuzzle.js'
import { CUES, SOUND_KEY, createCatSound } from '../catSound.js'
import { cueSeconds } from '../sound.js'
import { canonical, connected, plan, reason, smallest, tierOf } from '../../../../scripts/build-cat-levels.mjs'

const { start: starters, levels, daily } = JSON.parse(readFileSync(new URL('../../../../Backend/data/cat_levels.json', import.meta.url)))
const board = regions => ({ n: Math.sqrt(regions.length), regions })
const all = [...Object.values(starters), ...levels, ...daily]

test('the set: five to learn with, a thousand levels, a year of daily puzzles, none twice, turned or recoloured', () => {
  assert.deepEqual(Object.values(starters).map(r => board(r).n), [5, 5, 5, 5, 5])
  assert.ok(levels.length >= 1000)
  assert.equal(daily.length, 366)
  assert.equal(new Set(all.map(r => canonical(board(r)))).size, all.length)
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

test('a level turned or mirrored is another board with the same one solution', () => {
  for (const regions of [...Object.values(starters), ...levels.slice(0, 50)]) {
    const seen = new Set()
    const puzzle = board(regions), { n } = puzzle
    const cats = solutions(puzzle, 1)[0].map((c, r) => r * n + c), cells = { n, regions: String.fromCharCode(...Array(n * n).keys()) }
    for (const way of WAYS) {
      const other = turned(puzzle, way), found = solutions(other, 2)
      seen.add(other.regions)
      assert.equal(found.length, 1, other.regions)
      assert.ok(reason(other), other.regions)
      const from = turned(cells, way).regions                              // where each cell of the turned board came from
      assert.deepEqual(found[0].map((c, r) => from.charCodeAt(r * n + c)).sort((a, b) => a - b), cats)
    }
    assert.equal(seen.size, 8, regions)
  }
})

test('every level and daily puzzle has the tier and size its place asks for, and no colour gives its cat away', () => {
  const old = [296, 297, 298]                                              // 1 to 3 January 2027, when people were already playing them
  for (const [kind, puzzles] of Object.entries({ levels, daily })) {
    plan(kind, puzzles.length).forEach(({ tier, n }, i) => {
      if (kind === 'daily' && old.includes(i)) return
      assert.deepEqual({ tier: tierOf(board(puzzles[i])), n: board(puzzles[i]).n }, { tier, n }, `${kind} ${i + 1}`)
      assert.ok(smallest(puzzles[i]) >= 3, puzzles[i])
    })
  }
})

test('the tiers: 1 to 4 up to level 50, a 5 now and then from 51 on and always after a 2, more of them later; daily only 3 to 5', () => {
  const tiers = plan('levels', 2000).map(p => p.tier), part = (from, to) => tiers.slice(from - 1, to)
  const share = (from, to) => part(from, to).filter(t => t === 5).length / (to - from + 1)
  assert.deepEqual([...new Set(part(1, 50))].sort(), [1, 2, 3, 4])
  assert.deepEqual([share(51, 100), share(101, 300), share(301, 2000)], [.1, .2, .3])
  assert.ok(tiers.every((t, i) => t !== 5 || tiers[i - 1] === 2))
  assert.deepEqual([...new Set(part(601, 2000))].sort(), [2, 3, 5])
  assert.deepEqual(plan('levels', 1000), plan('levels', 2000).slice(0, 1000))             // more levels change none of the old ones
  assert.deepEqual([...new Set(plan('daily', 366).map(p => p.tier))].sort(), [3, 4, 5])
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

test('after a wrong cat: the board turns, Restart waits longer and longer, and a reload changes nothing', () => {
  const store = new Map()
  globalThis.localStorage = { getItem: k => store.get(k) ?? null, setItem: (k, v) => store.set(k, v) }
  const puzzle = board(starters[1]), right = game => game.answer[0], waits = []
  const seen = []
  let game = play(play(start(puzzle), { type: 'cat', cell: right(start(puzzle)) }), { type: 'restart', turn: true })
  assert.deepEqual(game, start(puzzle))                                          // no wrong cat: the same board, nothing counted
  for (let time = 1000; time < 10_000; time += 1000) {
    game = play(game, { type: 'cat', cell: (right(game) + 1) % game.n, time })
    waits.push(wait(game) / 1000)
    assert.equal(game.missed, time)
    keep(game, 'k')
    assert.deepEqual(resume(puzzle, 'k'), game)
    seen.push(game.regions)
    assert.equal(play(game, { type: 'restart' }).regions, game.regions)          // the daily puzzle
    game = play(game, { type: 'restart', turn: true })
    assert.deepEqual([game.hearts, wait(game), catsOn(game)], [HEARTS, 0, 0])
  }
  assert.equal(new Set(seen.slice(0, 8)).size, 8)
  assert.equal(seen[8], seen[0])
  assert.deepEqual(waits, [0, 0, 0, 5, 10, 20, 40, 60, 60])
  assert.ok(!store.get('k').includes('answer'))
  const next = board(levels[0])
  assert.deepEqual(resume(next, 'k'), start(next))   // another level starts clean
  keep({ ...game, missed: Date.now() + 1e9 }, 'k')                               // the clock was ahead
  assert.ok(resume(puzzle, 'k').missed <= Date.now())
  keep({ ...game, marks: [] }, 'k')
  assert.deepEqual(resume(puzzle, 'k'), start(puzzle))
  for (const junk of ['{', 'null', '{}']) { store.set('k', junk); assert.deepEqual(resume(puzzle, 'k'), start(puzzle)) }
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
