import React, { useCallback, useEffect, useMemo, useState } from 'react'
import { useI18n } from '../../i18n'
import { chooseMove } from '../../lib/gomokuAi'
import { COMPUTER, move, newGame, resign, undo } from '../../lib/gomokuLocal'
import Room from './Room'

const KEY = 'gomoku.computer.v1.'   // + level; a new number when the room's shape changes
const THINK_MS = 700          // so that the reply can be seen landing
const OPENING_MS = 1900       // the computer's first stone waits for the start banner

// Kept for the tab: a refresh, or leaving in the middle, comes back to the game.
function saved(level, me) {
  try {
    const room = JSON.parse(sessionStorage.getItem(KEY + level))
    return room?.player2 === me && room.moves && room.used ? { ...room, at: performance.now(), age_ms: OPENING_MS } : null
  } catch { return null }
}
function save(level, room) {
  try {
    if (room) sessionStorage.setItem(KEY + level, JSON.stringify(room))
    else sessionStorage.removeItem(KEY + level)
  } catch { /* private mode */ }
}

/** Room.jsx with the computer in the other chair: this answers what the
 *  server answers online. */
export default function ComputerGame({ user, level, leaving, onExit, say }) {
  const { t } = useI18n()
  const me = user.username
  const [game, setGame] = useState(() => saved(level, me) || newGame(me, me, performance.now()))
  useEffect(() => save(level, game), [level, game])

  useEffect(() => {
    if (game.turn !== COMPUTER) return undefined
    const timer = setTimeout(() => {
      const index = chooseMove(level, game.moves)   // here, as React may run an updater twice
      setGame(g => move(g, COMPUTER, index, performance.now()))
    }, game.moves.length ? THINK_MS : OPENING_MS)
    return () => clearTimeout(timer)
  }, [game, level])

  const send = useCallback(async (name, { index } = {}) => {
    const now = performance.now()
    if (name === 'game_move') setGame(g => move(g, me, index, now))
    else if (name === 'game_undo_ask') setGame(g => undo(g, now))
    else if (name === 'game_resign') setGame(g => resign(g, now))
    else if (name === 'game_ready') setGame(g => (g.status === 'finished' ? newGame(me, g.black, now, g.game_no + 1) : g))
    else if (name === 'game_leave') {
      if (game.status === 'finished') save(level, null)   // Room itself leaves an idle table
      else onExit(null)
    }
    return { ok: true }
  }, [me, level, game.status, onExit])

  const room = useMemo(() => ({ ...game, name: `${t('games.gomoku.computer.title')} · ${t(`games.gomoku.computer.level.${level}`)}`, people: { [me]: user, [COMPUTER]: { display_name: t('games.gomoku.computer.name') } } }), [game, level, me, user, t])
  return <Room room={room} me={me} connected send={send} leaving={leaving} onExit={onExit} say={say} />
}
