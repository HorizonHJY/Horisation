// Pure helpers for the Online Gomoku page. The rules live on the server
// (Backend/Service/gomoku.py), or in gomokuLocal.js against the computer;
// nothing here decides a move, a win or a time.

export const SIZE = 15
export const CELL = 40           // board drawing units between two lines
export const MARGIN = 30
export const BOARD = MARGIN * 2 + CELL * (SIZE - 1)
export const STARS = [[3, 3], [3, 11], [11, 3], [11, 11], [7, 7]]

export const rowCol = index => [Math.floor(index / SIZE), index % SIZE]
export const at = index => { const [r, c] = rowCol(index); return [MARGIN + c * CELL, MARGIN + r * CELL] }
/** "H8": columns A–O from the left, rows 15–1 from the top, as on a real board. */
export const cellName = index => { const [r, c] = rowCol(index); return `${String.fromCharCode(65 + c)}${SIZE - r}` }
export const colorOfMove = n => (n % 2 ? 'white' : 'black')

/** The crossing nearest to a point in board units, or null when the point is
 *  off the board or the crossing is taken. */
export function nearestCell(x, y, taken) {
  if (x < 0 || y < 0 || x > BOARD || y > BOARD) return null
  // The wooden border belongs to the outer line.
  const line = p => Math.min(SIZE - 1, Math.max(0, Math.round((p - MARGIN) / CELL)))
  const c = line(x), r = line(y)
  const index = r * SIZE + c
  return taken.has(index) ? null : index
}

/** Arrow keys walk the crossings and stop at the edge. */
export function step(index, key) {
  const [r, c] = index == null ? [7, 7] : rowCol(index)
  const d = { ArrowUp: [-1, 0], ArrowDown: [1, 0], ArrowLeft: [0, -1], ArrowRight: [0, 1] }[key]
  if (!d) return index
  if (index == null) return 7 * SIZE + 7
  const clamp = n => Math.min(SIZE - 1, Math.max(0, n))
  return clamp(r + d[0]) * SIZE + clamp(c + d[1])
}

/** m:ss, from an hour on h:mm:ss. */
export function clock(ms) {
  const s = Math.max(0, Math.floor((Number(ms) || 0) / 1000))
  const h = Math.floor(s / 3600), m = Math.floor(s / 60) % 60, sec = String(s % 60).padStart(2, '0')
  return h ? `${h}:${String(m).padStart(2, '0')}:${sec}` : `${m}:${sec}`
}

export const seated = (room, me) => !!me && (room.host === me || room.player2 === me)

/** What the board shows: colours of the last game while its result is up,
 *  otherwise of the current or coming one. */
export function shownColors(room) {
  return room.status === 'finished' && room.result
    ? { black: room.result.black, white: room.result.white }
    : { black: room.black, white: room.white }
}

/**
 * Who sits at the bottom and the top of the screen.
 * A player is always at the bottom. A watcher sees black below, white above.
 * A chair nobody sits on has `username: null` and still has its colour.
 */
export function sides(room, me) {
  const colors = shownColors(room)
  const here = [room.host, room.player2].filter(Boolean)
  const seat = color => ({ color, username: here.includes(colors[color]) ? colors[color] : null })
  let [bottom, top] = [seat('black'), seat('white')]
  if (seated(room, me) && top.username === me) [bottom, top] = [top, bottom]
  // Someone who sat down after the result was made is not in its colours.
  const missing = here.find(u => u !== bottom.username && u !== top.username)
  if (missing) { if (!top.username) top.username = missing; else bottom.username = missing }
  return { bottom, top }
}

/** win | lose | draw | none (nobody won) | watch */
export function outcome(result, me) {
  if (!result) return null
  if (result.reason === 'draw') return 'draw'
  if (!result.winner) return 'none'
  if (result.winner === me) return 'win'
  return result.loser === me ? 'lose' : 'watch'
}

/** A late packet must not bring an older picture back. */
export const isNewer = (current, next) => !current || current.id !== next.id || next.rev >= current.rev

/** Why the page should stop showing this room as mine, or null. */
export function lostSeat(before, after, me) {
  if (!before || !seated(before, me) || seated(after, me)) return null
  if (after.result?.loser === me && after.result.reason === 'timeout') return 'timeout'
  return after.result?.loser === me && before.status === 'playing' ? 'left' : 'removed'
}
