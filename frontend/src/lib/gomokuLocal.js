// A game against the computer, kept in this browser. Same rules and the same
// room picture as Backend/Service/gomoku.py sends, so Room.jsx draws both.
// Pure: every function returns the next room, or the same one if the step is
// not allowed. `now` is performance.now().
import { SIZE, colorOfMove, rowCol } from './gomoku.js'
import { DIRECTIONS } from './gomokuAi.js'

export const COMPUTER = '@computer'   // a new username cannot have an @
const CELLS = SIZE * SIZE

export function newGame(me, black, now, gameNo = 1) {
  return turn({
    id: COMPUTER, host: COMPUTER, player2: me, status: 'playing', black, white: black === me ? COMPUTER : me, game_no: gameNo, age_ms: 0,
    used: { black: 0, white: 0 }, undo_used: [], undo_by: null, ready: [], result: null, away: {}, frozen: false, leave: null, watchers: 0, turn_ms: 0,
  }, [], now)
}

function turn(room, moves, now) {
  const color = colorOfMove(moves.length), me = room.player2
  const played = moves.length > (room.black === me ? 0 : 1)
  return { ...room, moves, turn: room[color], at: now, undo_can: played && !room.undo_used.includes(me) ? [me] : [] }
}

/** The running turn's time goes to its player's total. */
const spend = (room, now) => {
  const color = colorOfMove(room.moves.length)
  return { ...room, used: { ...room.used, [color]: room.used[color] + now - room.at } }
}

/** Colours swap for the next game; the result keeps the old ones. */
function finish(room, reason, winner, cells = []) {
  const { black, white, used, moves } = room
  const loser = winner && (winner === black ? white : black)
  return {
    ...room, status: 'finished', turn: null, undo_can: [], ready: [COMPUTER], black: white, white: black,
    result: { reason, winner, loser, black, white, used, cells, moves: moves.length },
  }
}

/** Every stone of a line of five or more through the last one, in order, or []. */
export function winLine(moves) {
  const mine = new Set(moves.filter((_, n) => n % 2 !== moves.length % 2).map(m => m[0]))
  const last = moves[moves.length - 1][0], [row, col] = rowCol(last)
  for (const [dr, dc] of DIRECTIONS) {
    const line = [last]
    for (const sign of [-1, 1]) {
      for (let r = row + dr * sign, c = col + dc * sign; c >= 0 && c < SIZE && mine.has(r * SIZE + c); r += dr * sign, c += dc * sign) line.push(r * SIZE + c)
    }
    if (line.length >= 5) return line.sort((a, b) => a - b)
  }
  return []
}

export function move(room, who, index, now) {
  if (room.turn !== who || !Number.isInteger(index) || index < 0 || index >= CELLS || room.moves.some(m => m[0] === index)) return room
  const moves = [...room.moves, [index, now - room.at]]
  const next = turn(spend(room, now), moves, now)
  const cells = winLine(moves)
  if (cells.length) return finish(next, 'five', who, cells)
  return moves.length === CELLS ? finish(next, 'draw', null) : next
}

/** Takes back my last stone, and the reply to it if there is one. */
export function undo(room, now) {
  const me = room.player2
  if (!room.undo_can.includes(me)) return room
  return turn({ ...spend(room, now), undo_used: [me] }, room.moves.slice(0, room.turn === me ? -2 : -1), now)
}

export const resign = (room, now) => (room.status === 'playing' ? finish(spend(room, now), 'resign', COMPUTER) : room)
