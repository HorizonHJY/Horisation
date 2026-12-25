import { useCallback, useEffect, useRef, useState } from 'react'
import { useSocket } from '../SocketProvider'
import { isNewer } from '../../lib/gomoku'

const ACK_MS = 8000
const RETRY_MS = 1500

/**
 * The page's side of the game_* events. The connection belongs to
 * SocketProvider; this only joins, listens and asks.
 *
 * `roomId` is what the address bar says. While it is set the server counts
 * this tab as "in the room"; when the tab reloads, closes or loses the
 * network the server notices by itself. `room.at` is this tab's own clock at
 * the moment the picture arrived, the base for every running timer.
 */
export default function useGomoku(roomId, onGone) {
  const { socket, connected } = useSocket()
  const [rooms, setRooms] = useState(null)
  const [room, setRoom] = useState(null)
  const gone = useRef(onGone)
  useEffect(() => { gone.current = onGone })

  /** Never queued for later: a move sent on reconnect would be a surprise. */
  const send = useCallback((name, data = {}) => new Promise((resolve) => {
    if (!socket?.connected) { resolve({ ok: false, code: 'GOMOKU_OFFLINE' }); return }
    socket.timeout(ACK_MS).emit(name, data, (err, ack) => resolve(err ? { ok: false, code: 'GOMOKU_OFFLINE' } : ack || { ok: false }))
  }), [socket])

  const take = useCallback((next) => {
    setRoom(current => (isNewer(current, next) ? { ...next, at: performance.now() } : current))
  }, [])

  useEffect(() => {
    if (!socket || !connected || roomId) return undefined
    const onRooms = ({ rooms: list }) => setRooms({ list, at: performance.now() })
    socket.on('rooms_updated', onRooms)
    send('game_join_lobby').then(ack => { if (ack.ok) onRooms(ack) })
    return () => {
      socket.off('rooms_updated', onRooms)
      if (socket.connected) socket.emit('game_leave_lobby')
    }
  }, [socket, connected, roomId, send])

  useEffect(() => {
    if (!roomId) { setRoom(null); return undefined }
    if (!socket || !connected) return undefined
    let live = true
    const onState = (next) => { if (next.id === roomId) take(next) }
    const onRoomGone = ({ room_id: id }) => { if (id === roomId) gone.current('GOMOKU_ROOM_GONE') }
    socket.on('game_state', onState)
    socket.on('game_gone', onRoomGone)
    // Until the server has answered this player counts as away, so keep asking.
    let retry
    const open = () => send('game_open', { room_id: roomId }).then((ack) => {
      if (!live) return
      if (ack.ok) take(ack.room)
      else if (ack.code === 'GOMOKU_ROOM_GONE' || ack.code === 'INVALID_SESSION') gone.current(ack.code)
      else retry = setTimeout(open, RETRY_MS)
    })
    open()
    return () => {
      live = false
      clearTimeout(retry)
      socket.off('game_state', onState)
      socket.off('game_gone', onRoomGone)
      if (socket.connected) socket.emit('game_close')
    }
  }, [socket, connected, roomId, send, take])

  return { connected, rooms, room: room?.id === roomId ? room : null, send }
}
