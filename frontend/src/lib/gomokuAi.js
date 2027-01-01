// The computer's move in Gomoku: no server, no model, just points.
// Every empty crossing is worth the shapes a stone there would make in the
// four directions, for the computer and (by less) for the opponent whose shape
// it would block. Easy plays the crossing with the most points; medium tries
// the best few and looks a few moves ahead first.
import { SIZE, colorOfMove, rowCol } from './gomoku.js'

export const DIRECTIONS = [[0, 1], [1, 0], [1, 1], [1, -1]]

// Shapes, weakest first. Open: neither end is blocked.
export const SHAPES = ['none', 'two', 'openTwo', 'three', 'openThree', 'four', 'openFour', 'five']
const FIVE = 7, REACH = 4       // a five through a crossing lies within 4 of it
// One step up always beats any sum below it where it has to: my five, their
// five, my open four, their open four. Below that the shapes add up.
const POINTS = [0, 2, 12, 14, 110, 100, 3_000, 100_000]
const WIN = POINTS[7], OPEN_FOUR = POINTS[6]
const DOUBLE = 200              // two shapes at once that each need an answer
const LOST = -1_000             // below this a position is as good as lost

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

/** Every free crossing's points for both colours, kept up while stones come
 *  and go. Take stones back last one first. */
function scoreTable(moves) {
  const board = Array(SIZE * SIZE).fill(null)
  const shapes = { black: board.map(() => [0, 0, 0, 0]), white: board.map(() => [0, 0, 0, 0]) }
  const points = { black: board.map(() => 0), white: board.map(() => 0) }
  const at = (row, col) => (row >= 0 && row < SIZE && col >= 0 && col < SIZE ? row * SIZE + col : -1)
  const rate = (index, d) => {
    const [row, col] = rowCol(index), [dr, dc] = DIRECTIONS[d]
    let black = '', white = ''
    for (let i = -REACH; i <= REACH; i++) {
      const cell = i ? at(row + dr * i, col + dc * i) : index, stone = cell < 0 ? 'edge' : board[cell]
      black += !i || stone === 'black' ? 'x' : stone ? '#' : '.'
      white += !i || stone === 'white' ? 'x' : stone ? '#' : '.'
    }
    for (const [color, line] of [['black', black], ['white', white]]) {
      const shape = shapeOf(line), old = shapes[color][index][d]
      shapes[color][index][d] = shape
      points[color][index] += POINTS[shape] - POINTS[old]
    }
  }
  moves.forEach(([index], n) => { board[index] = colorOfMove(n) })
  board.forEach((_, index) => DIRECTIONS.forEach((_d, d) => rate(index, d)))
  const put = (index, stone) => {
    const [row, col] = rowCol(index)
    board[index] = stone
    DIRECTIONS.forEach(([dr, dc], d) => {
      for (let i = -REACH; i <= REACH; i++) {
        const cell = at(row + dr * i, col + dc * i)
        if (i && cell >= 0 && !board[cell]) rate(cell, d)
      }
    })
  }
  return { board, points, put }
}

// Under one point: only breaks ties.
const CENTRAL = Array.from({ length: SIZE * SIZE }, (_, index) => (7 - Math.max(...rowCol(index).map(n => Math.abs(n - 7)))) / 10)
const OTHER = { black: 'white', white: 'black' }

/** level name -> how it plays.
 *  defence: what their points count beside its own, always under 1.
 *  depth: moves it looks ahead; the answer to a four is not counted.
 *  width: crossings it tries at each step.
 *  slack: how many points below the best it may choose, so games differ;
 *  above 0 wherever depth is, or a cut-off line can pass for a tie. */
export const LEVELS = {
  easy: { defence: 0.5, depth: 0, width: SIZE * SIZE, slack: 0 },
  medium: { defence: 0.7, depth: 3, width: 8, slack: 4 },
}

/** Where the player whose turn it is should play, or null on a full board. */
export function chooseMove(level, moves, random = Math.random) {
  const { defence, depth, width, slack } = LEVELS[level]
  const { board, points, put } = scoreTable(moves)

  /** The free crossings worth trying for `color`, best first: [index, points]. */
  const candidates = (color) => {
    const mine = points[color], theirs = points[OTHER[color]], list = []
    board.forEach((stone, index) => {
      // Two fives of theirs never outweigh one of mine.
      if (!stone) list.push([index, mine[index] + Math.min(theirs[index], WIN) * defence + CENTRAL[index]])
    })
    list.sort((a, b) => b[1] - a[1])
    // A five, mine or theirs, leaves one move.
    return list.slice(0, list[0]?.[1] >= WIN * defence ? 1 : width)
  }

  /** What a position is worth to `color`, whose turn it is, without trying a
   *  move; null while the opponent threatens something that needs an answer. */
  const judge = (color, left) => {
    const mine = points[color], theirs = points[OTHER[color]]
    let best = 0, worst = 0, sum = 0
    board.forEach((stone, index) => {
      if (stone) return
      best = Math.max(best, mine[index])
      worst = Math.max(worst, theirs[index])
      sum += Math.min(mine[index], 300) - Math.min(theirs[index], 300)
    })
    if (best >= OPEN_FOUR) return 10_000 + left
    if (best >= DOUBLE && worst < OPEN_FOUR) return 5_000 + left
    return worst >= DOUBLE && left >= 0 ? null : best - worst * defence + sum / 10
  }

  /** What a position is worth to `color`, whose turn it is, looking `left`
   *  moves ahead (negamax with alpha-beta). A quicker win is worth more. */
  const search = (color, left, alpha, beta) => {
    let list = candidates(color)
    if (!list.length) return 0
    if (points[color][list[0][0]] >= WIN) return WIN + left
    const forced = points[OTHER[color]][list[0][0]] >= WIN
    if (left <= 0 && !forced) {
      const worth = judge(color, left)
      if (worth !== null) return worth
      list = list.slice(0, 4)
    }
    let best = -Infinity
    for (const [index] of list) {
      put(index, color)
      best = Math.max(best, -search(OTHER[color], forced ? left : left - 1, -beta, -Math.max(alpha, best)))
      put(index, null)
      if (best >= beta) break
    }
    return best
  }

  const color = colorOfMove(moves.length)
  let most = -Infinity
  const rated = candidates(color).map(([index, sum], _, all) => {
    if (depth && all.length > 1) {
      put(index, color)
      sum = -search(OTHER[color], depth - 1, -Infinity, slack - most)
      put(index, null)
    }
    most = Math.max(most, sum)
    return [index, sum]
  })
  // No slack in a lost position: there every point below is a quicker loss.
  const best = rated.filter(([, sum]) => sum === most || (sum > most - slack && most > LOST))
  return best.length ? best[Math.floor(random() * best.length)][0] : null
}
