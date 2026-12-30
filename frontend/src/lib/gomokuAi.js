// The computer's move in Gomoku: no server, no model, just points.
// Every empty crossing is worth the shapes a stone there would make in the
// four directions, for the computer and (by half) for the opponent whose shape
// it would block. The crossing with the most points is played.
import { SIZE, colorOfMove, rowCol } from './gomoku.js'

export const DIRECTIONS = [[0, 1], [1, 0], [1, 1], [1, -1]]

// Shapes, weakest first. Open: neither end is blocked.
export const SHAPES = ['none', 'two', 'openTwo', 'three', 'openThree', 'four', 'openFour', 'five']
const FIVE = 7, REACH = 4       // a five through a crossing lies within 4 of it
// One step up always beats any sum below it where it has to: my five, their
// five, my open four, their open four. Below that the shapes add up.
const POINTS = [0, 2, 12, 14, 110, 100, 3_000, 100_000]

const known = new Map()
/**
 * The shape through the middle of nine crossings: 'x' the player's stone, '.'
 * empty, '#' anything else. What it is follows from its best next stone: a
 * four needs one stone for five (an open one has two such places), an open
 * three one stone for an open four, and so on down.
 */
export function shapeOf(line) {
  if (known.has(line)) return known.get(line)
  let shape = 0
  if (/x{5}/.test(line)) shape = FIVE
  else {
    const next = [...line].flatMap((c, i) => (c === '.' ? [shapeOf(`${line.slice(0, i)}x${line.slice(i + 1)}`)] : []))
    const best = Math.max(0, ...next)
    if (best === FIVE) shape = next.filter(s => s === FIVE).length > 1 ? 6 : 5
    else shape = Math.max(0, best - 2)
  }
  known.set(line, shape)
  return shape
}

/** Points for `color` playing `index`: its shape in each direction. */
function points(board, index, color) {
  const [row, col] = rowCol(index)
  let sum = 0
  for (const [dr, dc] of DIRECTIONS) {
    let line = ''
    for (let i = -REACH; i <= REACH; i++) {
      const r = row + dr * i, c = col + dc * i
      const stone = r >= 0 && r < SIZE && c >= 0 && c < SIZE ? board[r * SIZE + c] : '#'
      line += i === 0 || stone === color ? 'x' : stone ? '#' : '.'
    }
    sum += POINTS[shapeOf(line)]
  }
  return sum
}

function mostPoints(moves, random) {
  const board = Array(SIZE * SIZE).fill(null)
  moves.forEach(([index], n) => { board[index] = colorOfMove(n) })
  const me = colorOfMove(moves.length), other = colorOfMove(moves.length + 1)
  let most = -1, best = []
  board.forEach((stone, index) => {
    if (stone) return
    const [r, c] = rowCol(index)
    const central = (7 - Math.max(Math.abs(r - 7), Math.abs(c - 7))) / 10   // under one point: only breaks ties
    const sum = points(board, index, me) + Math.min(points(board, index, other), POINTS[FIVE]) / 2 + central   // two fours of theirs never outweigh my five
    if (sum > most) { most = sum; best = [] }
    if (sum === most) best.push(index)
  })
  return best.length ? best[Math.floor(random() * best.length)] : null
}

/** level name -> (moves, random) => crossing. A harder level is one more line. */
export const LEVELS = { easy: mostPoints }

/** Where the player whose turn it is should play, or null on a full board. */
export const chooseMove = (level, moves, random = Math.random) => LEVELS[level](moves, random)
