import React, { useState, useEffect } from 'react'
import { useAuth } from '../../App'
import { useSocket } from '../../components/SocketProvider'
import { useI18n } from '../../i18n'

const SIZE = 15

function Avatar({ display, avatar, size = 44, color }) {
  const bg = color === 'black' ? '#1e2a3a' : '#e8e8e8'
  const fg = color === 'black' ? '#fff' : '#333'
  if (avatar) {
    return (
      <img
        src={avatar}
        alt={display}
        style={{ width: size, height: size, borderRadius: '50%', objectFit: 'cover', flexShrink: 0 }}
      />
    )
  }
  return (
    <div style={{
      width: size, height: size, borderRadius: '50%',
      background: bg, color: fg,
      display: 'flex', alignItems: 'center', justifyContent: 'center',
      fontWeight: 700, fontSize: size * 0.4, flexShrink: 0,
    }}>
      {display?.[0]?.toUpperCase() || '?'}
    </div>
  )
}

function StoneIndicator({ color }) {
  return (
    <div style={{
      width: 18, height: 18, borderRadius: '50%', flexShrink: 0,
      background: color === 'black'
        ? 'radial-gradient(circle at 35% 35%, #666, #000)'
        : 'radial-gradient(circle at 35% 35%, #fff, #ccc)',
      boxShadow: '1px 1px 3px rgba(0,0,0,.4)',
      border: color === 'white' ? '1px solid #bbb' : 'none',
    }} />
  )
}

export default function OnlineGomoku() {
  const { user } = useAuth()
  const { socket } = useSocket()
  const { t } = useI18n()

  const [view, setView]         = useState('lobby')
  const [rooms, setRooms]       = useState([])
  const [room, setRoom]         = useState(null)
  const [creating, setCreating] = useState(false)
  const [roomName, setRoomName] = useState('')
  const [toast, setToast]       = useState(null)

  const flash = (msg, type = 'danger') => {
    setToast({ msg, type })
    setTimeout(() => setToast(null), 3500)
  }

  // ── Socket lifecycle ──────────────────────────────────────────────
  /* The connection belongs to SocketProvider and is shared with the rest of
     the app, so this page joins and leaves the lobby but never disconnects —
     doing so would also kill the notification badge and private chat. */
  useEffect(() => {
    if (!socket) return

    const joinLobby   = () => socket?.emit('game_join_lobby')
    const onRooms     = ({ rooms }) => setRooms(rooms)
    const onState     = (r) => { setRoom(r); setView('game') }
    const onDissolved = () => {
      setRoom(null)
      setView('lobby')
      flash(t('games.gomoku.online.roomClosed'), 'warning')
    }
    const onError = ({ message }) => flash(message)

    if (socket.connected) joinLobby()
    socket.on('connect', joinLobby)
    socket.on('rooms_updated', onRooms)
    socket.on('game_state', onState)
    socket.on('game_dissolved', onDissolved)
    socket.on('game_error', onError)

    return () => {
      socket?.emit('game_leave_lobby')
      socket.off('connect', joinLobby)
      socket.off('rooms_updated', onRooms)
      socket.off('game_state', onState)
      socket.off('game_dissolved', onDissolved)
      socket.off('game_error', onError)
    }
  }, [socket, t])

  useEffect(() => {
    const onUnload = () => {
      if (room) socket?.emit('game_leave', { room_id: room.id })
    }
    window.addEventListener('beforeunload', onUnload)
    return () => window.removeEventListener('beforeunload', onUnload)
  }, [room])

  // ── Derived ───────────────────────────────────────────────────────
  const myRole   = !room ? null
    : user.username === room.host    ? 'host'
    : user.username === room.player2 ? 'player2'
    : 'spectator'
  const isMyTurn = room?.status === 'playing' && room?.current_turn === user.username

  // ── Actions ───────────────────────────────────────────────────────
  const defaultRoomName = () => t('games.gomoku.online.defaultRoomName', { name: user.display_name })

  const createRoom = () => {
    const name = roomName.trim() || defaultRoomName()
    socket?.emit('game_create', { name })
    setCreating(false)
    setRoomName('')
  }
  const joinRoom  = (room_id, role) => socket?.emit('game_join', { room_id, role })
  const makeMove  = (index) => {
    if (!isMyTurn || room.board[index] !== null) return
    socket?.emit('game_move', { room_id: room.id, index })
  }
  const kick      = () => socket?.emit('game_kick',    { room_id: room.id })
  const rematch   = () => socket?.emit('game_rematch', { room_id: room.id })
  const leaveRoom = () => {
    socket?.emit('game_leave', { room_id: room.id })
    setRoom(null)
    setView('lobby')
    socket?.emit('game_join_lobby')
  }

  const Toast = toast && (
    <div className={`alert alert-${toast.type} position-fixed top-0 end-0 m-3`}
      style={{ zIndex: 9999, minWidth: 240 }}>
      {toast.msg}
    </div>
  )

  // ══════════════════════════════════════════════════════════════════
  // LOBBY
  // ══════════════════════════════════════════════════════════════════
  if (view === 'lobby') return (
    <div className="container-fluid py-4" style={{ maxWidth: 700 }}>
      {Toast}

      <div className="d-flex align-items-center justify-content-between mb-4">
        <div className="d-flex align-items-center gap-2">
          <i className="fas fa-chess-board fa-lg text-primary" />
          <h4 className="mb-0 fw-bold">{t('games.gomoku.online.title')}</h4>
        </div>
        <button className="btn btn-primary btn-sm" onClick={() => setCreating(true)}>
          <i className="fas fa-plus me-1" />{t('games.gomoku.online.createRoom')}
        </button>
      </div>

      {creating && (
        <div className="card p-3 mb-3 shadow-sm">
          <div className="d-flex gap-2">
            <input
              className="form-control form-control-sm"
              placeholder={defaultRoomName()}
              value={roomName}
              maxLength={50}
              autoFocus
              onChange={e => setRoomName(e.target.value)}
              onKeyDown={e => e.key === 'Enter' && createRoom()}
            />
            <button className="btn btn-primary btn-sm px-3" onClick={createRoom}>{t('games.gomoku.online.create')}</button>
            <button className="btn btn-outline-secondary btn-sm" onClick={() => setCreating(false)}>{t('common.cancel')}</button>
          </div>
        </div>
      )}

      {rooms.length === 0 ? (
        <div className="text-center text-muted py-5">
          <i className="fas fa-chess-board fa-3x mb-3 d-block" />
          <p>{t('games.gomoku.online.noRooms')}</p>
        </div>
      ) : (
        <div className="d-flex flex-column gap-2">
          {rooms.map(r => (
            <div key={r.id} className="card shadow-sm px-4 py-3">
              <div className="d-flex align-items-center justify-content-between flex-wrap gap-2">
                <div className="d-flex align-items-center gap-3">
                  <Avatar display={r.host_display} avatar={r.host_avatar} size={38} color="black" />
                  <div>
                    <span className="fw-semibold">{r.name}</span>
                    <div className="text-muted small">
                      {r.host_display}{' '}
                      {r.player2_display
                        ? t('games.gomoku.online.versus', { name: r.player2_display })
                        : t('games.gomoku.online.waitingOpponentShort')}
                    </div>
                  </div>
                </div>
                <div className="d-flex align-items-center gap-2">
                  <span className={`badge ${r.status === 'waiting' ? 'bg-success' : 'bg-warning text-dark'}`}>
                    {t(r.status === 'waiting' ? 'games.gomoku.online.statusWaiting' : 'games.gomoku.online.statusPlaying')}
                  </span>
                  {r.status === 'waiting' && r.host !== user.username && (
                    <button className="btn btn-primary btn-sm" onClick={() => joinRoom(r.id, 'player')}>
                      {t('games.gomoku.online.join')}
                    </button>
                  )}
                  {r.host === user.username && (
                    <button className="btn btn-outline-primary btn-sm" onClick={() => joinRoom(r.id, 'spectator')}>
                      {t('games.gomoku.online.reEnter')}
                    </button>
                  )}
                  <button className="btn btn-outline-secondary btn-sm" onClick={() => joinRoom(r.id, 'spectator')}>
                    <i className="fas fa-eye me-1" />{t('games.gomoku.online.watch')}
                  </button>
                </div>
              </div>
            </div>
          ))}
        </div>
      )}
    </div>
  )

  // ══════════════════════════════════════════════════════════════════
  // GAME VIEW
  // ══════════════════════════════════════════════════════════════════
  const board    = room?.board || Array(225).fill(null)
  const winSet   = new Set(room?.win_cells || [])
  const finished = room?.status === 'finished'

  const winnerDisplay = room?.winner === room?.host ? room?.host_display : room?.player2_display

  const players = [
    { key: 'host',    username: room?.host,    display: room?.host_display,    avatar: room?.host_avatar,    color: 'black' },
    { key: 'player2', username: room?.player2, display: room?.player2_display, avatar: room?.player2_avatar, color: 'white' },
  ]

  return (
    <div className="container-fluid py-3">
      {Toast}

      {/* Header */}
      <div className="d-flex align-items-center gap-3 mb-3 flex-wrap">
        <button className="btn btn-outline-secondary btn-sm" onClick={leaveRoom}>
          <i className="fas fa-arrow-left me-1" />
          {t(myRole === 'spectator' ? 'games.gomoku.online.stopWatching' : 'games.gomoku.online.leaveRoom')}
        </button>
        <span className="fw-semibold">{room?.name}</span>
        {myRole === 'spectator' && (
          <span className="badge bg-secondary"><i className="fas fa-eye me-1" />{t('games.gomoku.online.spectating')}</span>
        )}
      </div>

      <div className="d-flex flex-wrap gap-4 align-items-start justify-content-center">

        {/* Board */}
        <div
          style={{
            display: 'inline-grid',
            gridTemplateColumns: `repeat(${SIZE}, 36px)`,
            background: '#d4a256',
            border: '3px solid #8b6914',
            borderRadius: 4,
            padding: 12,
            cursor: isMyTurn ? 'pointer' : 'default',
            userSelect: 'none',
          }}
        >
          {board.map((cell, i) => (
            <div
              key={i}
              className="gomoku-cell"
              role="button"
              tabIndex={isMyTurn && cell === null ? 0 : -1}
              aria-label={cell
                ? t('games.gomoku.cellTaken', { row: Math.floor(i / SIZE) + 1, col: (i % SIZE) + 1, stone: t(`games.gomoku.${cell}`) })
                : t('games.gomoku.cellEmpty', { row: Math.floor(i / SIZE) + 1, col: (i % SIZE) + 1 })}
              aria-disabled={!isMyTurn || cell !== null}
              onClick={() => makeMove(i)}
              onKeyDown={e => {
                if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); makeMove(i) }
              }}
            >
              {cell && (
                <div
                  className={`gomoku-stone ${cell}`}
                  style={winSet.has(i) ? { boxShadow: '0 0 0 3px #f59e0b, 2px 2px 4px rgba(0,0,0,.4)' } : undefined}
                />
              )}
            </div>
          ))}
        </div>

        {/* Info panel */}
        <div style={{ minWidth: 220, maxWidth: 260 }}>

          {/* Player cards */}
          <div className="card shadow-sm mb-3 overflow-hidden">
            {players.map(({ key, username, display, avatar, color }, idx) => {
              const isTurn    = room?.current_turn === username && room?.status === 'playing'
              const isMe      = username === user.username
              const isWinner  = finished && room?.winner === username
              return (
                <div key={key}>
                  {idx > 0 && <hr className="my-0" />}
                  <div
                    className={`d-flex align-items-center gap-2 px-3 py-2 ${isTurn ? 'bg-primary bg-opacity-10' : ''}`}
                  >
                    {username ? (
                      <>
                        <Avatar display={display} avatar={avatar} size={40} color={color} />
                        <div className="flex-grow-1 overflow-hidden">
                          <div className="d-flex align-items-center gap-1">
                            <StoneIndicator color={color} />
                            <span className={`text-truncate ${isMe ? 'fw-bold' : ''}`}>
                              {display}{isMe ? t('games.you') : ''}
                            </span>
                          </div>
                          {isTurn  && <small className="text-primary fw-semibold">{t('games.gomoku.online.yourTurn')}</small>}
                          {isWinner && <small className="text-success fw-semibold">{t('games.gomoku.online.winner')}</small>}
                        </div>
                      </>
                    ) : (
                      <>
                        <div style={{
                          width: 40, height: 40, borderRadius: '50%',
                          background: '#f0f0f0', flexShrink: 0,
                          display: 'flex', alignItems: 'center', justifyContent: 'center',
                        }}>
                          <i className="fas fa-user text-muted" />
                        </div>
                        <div>
                          <StoneIndicator color={color} />
                          <span className="text-muted fst-italic small ms-1">{t('games.gomoku.online.emptySlot')}</span>
                        </div>
                      </>
                    )}
                  </div>
                </div>
              )
            })}
          </div>

          {/* Status / controls */}
          {finished && (
            <div className="alert alert-success py-2 mb-3 text-center">
              <strong>
                {room?.winner === user.username
                  ? t('games.gomoku.online.youWin')
                  : t('games.gomoku.online.winsName', { name: winnerDisplay })}
              </strong>
            </div>
          )}

          {room?.status === 'waiting' && (
            <div className="text-muted small mb-3 text-center">
              <i className="fas fa-clock me-1" />{t('games.gomoku.online.waitingJoin')}
            </div>
          )}

          <div className="d-flex flex-column gap-2">
            {myRole === 'host' && room?.player2 && !finished && (
              <button className="btn btn-outline-warning btn-sm" onClick={kick}>
                <i className="fas fa-user-minus me-1" />{t('games.gomoku.online.kick')}
              </button>
            )}
            {myRole === 'host' && finished && (
              <button className="btn btn-primary btn-sm" onClick={rematch}>
                <i className="fas fa-redo me-1" />{t('games.gomoku.online.rematch')}
              </button>
            )}
          </div>
        </div>
      </div>
    </div>
  )
}
