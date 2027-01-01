import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { Check, Eye, Flag, LogOut, Share2, Undo2, Volume2, VolumeX } from 'lucide-react'
import { useTheme } from '../../App'
import { useI18n } from '../../i18n'
import { cellName, clock, colorOfMove, lostSeat, outcome, seated, sides } from '../../lib/gomoku'
import { brushTexture, tableTexture } from '../../lib/gomokuArt'
import { createGomokuSound } from '../../lib/gomokuSound'
import { ConfirmDialog } from '../Modal'
import InviteFriends from '../InviteFriends'
import ShareButton from '../ShareButton'
import Clock from './Clock'
import { LeaveDialog, ResultDialog } from './Dialogs'
import { Mode } from './Rank'
import GomokuBoard from './GomokuBoard'
import PlayerBar from './PlayerBar'
import { StoneIcon } from './Stone'

const START_MS = 1900        // the "game starts" banner
const RESULT_DELAY = 1500    // time to see the winning five before the result

/** One room: getting ready, the game, the result. The server decides all of
 *  it; this draws the latest `room` and sends what the player asks for. */
export default function Room({ room, me, connected, send, leaving, onExit, say }) {
  const { t } = useI18n()
  const { isDark } = useTheme()
  const [selected, setSelected] = useState(null)
  const [busy, setBusy] = useState(false)
  const [resigning, setResigning] = useState(false)
  const [banner, setBanner] = useState(false)
  const [showResult, setShowResult] = useState(false)
  const [sound] = useState(() => createGomokuSound())
  const [soundOn, setSoundOn] = useState(sound.on)
  useEffect(() => () => sound.close(), [sound])

  const nameOf = useCallback(u => (u && room.people[u]?.display_name) || t('common.member'), [room.people, t])
  const roomName = room.name || t('games.gomoku.online.defaultRoomName', { name: nameOf(room.host) })
  const isSeated = seated(room, me)
  const playing = room.status === 'playing'
  const opponent = isSeated ? (room.host === me ? room.player2 : room.host) : null
  const { bottom, top } = sides(room, me)
  const myColor = isSeated ? bottom.color : null
  const myTurn = playing && room.turn === me
  const canPlay = myTurn && !room.frozen && connected && !busy

  const ask = useCallback(async (name, data = {}) => {
    setBusy(true)
    const ack = await send(name, { room_id: room.id, ...data })
    setBusy(false)
    if (!ack.ok) say(ack)
    return ack
  }, [send, room.id, say])

  // ── What changed since the last picture ───────────────────────────────────
  const previous = useRef(null)
  const resultTimer = useRef(null)
  useEffect(() => {
    const before = previous.current
    previous.current = room
    const lost = lostSeat(before, room, me)
    if (lost === 'left' || lost === 'removed') { onExit(lost); return undefined }

    const started = playing && before?.game_no !== room.game_no && room.age_ms < START_MS
    const ended = room.status === 'finished' && room.result && before?.status !== 'finished'
    if (before && room.moves.length > before.moves.length) sound.play('stone')
    else if (before && playing && before.game_no === room.game_no && room.moves.length < before.moves.length) sound.play('undo')
    if (started) { clearTimeout(resultTimer.current); sound.play('start'); setBanner(true); setShowResult(false); setResigning(false) }
    if (!playing) setResigning(false)
    if (room.status === 'waiting') setShowResult(false)
    const mine = [room.result?.black, room.result?.white].includes(me)
    if (ended && (before || mine)) {
      const kind = outcome(room.result, me)
      const timer = setTimeout(() => {
        setShowResult(true)
        sound.play(kind === 'lose' ? 'lose' : 'win')
      }, before && room.result.reason === 'five' ? RESULT_DELAY : 250)
      resultTimer.current = timer
    }
    return undefined
  }, [room]) // eslint-disable-line react-hooks/exhaustive-deps
  useEffect(() => () => clearTimeout(resultTimer.current), [])
  useEffect(() => {
    if (!banner) return undefined
    const timer = setTimeout(() => setBanner(false), START_MS)
    return () => clearTimeout(timer)
  }, [banner])

  // A picked crossing survives only while it can still be played.
  useEffect(() => { if (!myTurn) setSelected(null) }, [myTurn, room.moves.length])

  const taken = useMemo(() => new Set(room.moves.map(m => m[0])), [room.moves])
  const confirm = async () => {
    if (!canPlay || selected === null || taken.has(selected)) return
    const ack = await ask('game_move', { index: selected, move_no: room.moves.length })
    if (ack.ok) setSelected(null)
  }
  const leave = async () => {
    if (!isSeated) { onExit(null); return }
    leaving.current = !playing
    const ack = await ask('game_leave')
    // The game may have started just as Leave was pressed: then the countdown runs.
    if (!ack.ok || ack.countdown) leaving.current = false
    else if (leaving.current) onExit(null)
  }
  const ready = (value) => { clearTimeout(resultTimer.current); setShowResult(false); return ask('game_ready', { ready: value }) }
  const iAmReady = room.ready.includes(me)

  const log = useMemo(() => room.moves.map(([index, ms], n) => ({ n: n + 1, index, ms, color: colorOfMove(n) })).reverse(), [room.moves])
  const seconds = ms => (ms < 60_000 ? t('games.gomoku.online.seconds', { n: (ms / 1000).toFixed(1) }) : clock(ms))

  // ── The strip under the board: what I can do now ──────────────────────────
  let actions
  if (!isSeated && !playing && !room.player2) {
    // Whoever comes by a shared link lands here, not in the lobby.
    actions = <button type="button" className="gk-btn gk-btn--main gk-btn--wide" data-act="join" disabled={busy || !connected} onClick={() => ask('game_sit')}>{t('games.gomoku.online.join')}</button>
  } else if (!isSeated) {
    actions = <p className="gk-hint"><Eye size={16} aria-hidden="true" /> {t('games.gomoku.online.spectating')}</p>
  } else if (!playing) {
    actions = !opponent ? (
      <>
        <InviteFriends className="gk-btn gk-btn--main gk-btn--wide" game="gomoku" room={room.id} seats={2} people={[me]} />
        <ShareButton path={`/fun/gomoku-online?room=${room.id}`} name={roomName} className="gk-btn" data-act="share"
          icon={<Share2 size={18} aria-hidden="true" />}>{t('games.gomoku.online.shareRoom')}</ShareButton>
      </>
    ) : room.status === 'waiting' ? (
      <p className="gk-hint">{t(iAmReady ? 'games.gomoku.online.waitReady' : 'games.gomoku.online.pressReady', { name: nameOf(opponent) })}</p>
    ) : (
      <>
        <button type="button" className={`gk-btn gk-btn--wide${iAmReady ? '' : ' gk-btn--main'}`} disabled={busy || !connected} onClick={() => ready(!iAmReady)}>
          {t(iAmReady ? 'games.gomoku.online.unready' : 'games.gomoku.online.rematch')}
        </button>
        <button type="button" className="gk-btn" onClick={() => setShowResult(true)}>{t('games.gomoku.online.showResult')}</button>
      </>
    )
  } else if (room.undo_by && room.undo_by !== me) {
    actions = (
      <div className="gk-ask" role="alert">
        <span>{t('games.gomoku.online.undoAsked', { name: nameOf(room.undo_by) })}</span>
        <button type="button" className="gk-btn gk-btn--main" disabled={busy || room.frozen || !connected} onClick={() => ask('game_undo_answer', { accept: true })}>{t('games.gomoku.online.agree')}</button>
        <button type="button" className="gk-btn" disabled={busy || room.frozen || !connected} onClick={() => ask('game_undo_answer', { accept: false })}>{t('games.gomoku.online.refuse')}</button>
      </div>
    )
  } else {
    const pick = selected !== null && !taken.has(selected) ? selected : null
    const label = room.frozen ? 'paused' : room.undo_by === me ? 'undoWaiting' : !myTurn ? 'opponentTurn' : pick === null ? 'pickFirst' : 'confirm'
    const undoLeft = !room.undo_used.includes(me)
    actions = (
      <>
        <button type="button" className={`gk-btn gk-btn--main gk-btn--wide gk-confirm${pick !== null ? ' is-armed' : ''}`} data-act="confirm" disabled={!canPlay || pick === null} onClick={confirm}>
          {label === 'confirm' && <Check size={19} aria-hidden="true" />}
          {t(`games.gomoku.online.${label}`, { cell: pick === null ? '' : cellName(pick) })}
        </button>
        <button type="button" className="gk-btn" data-act="undo" disabled={busy || !connected || !room.undo_can.includes(me)} onClick={() => ask('game_undo_ask')}>
          <Undo2 size={17} aria-hidden="true" /><span>{t('games.gomoku.undo')}</span><b className="tnum" aria-label={t('games.gomoku.online.undoLeft', { n: undoLeft ? 1 : 0 })}>{undoLeft ? 1 : 0}</b>
        </button>
        <button type="button" className="gk-btn gk-btn--danger" data-act="resign" disabled={busy || !connected} onClick={() => setResigning(true)}>
          <Flag size={16} aria-hidden="true" /><span>{t('games.gomoku.online.resign')}</span>
        </button>
      </>
    )
  }

  const awayName = playing && room.frozen ? [opponent, room.host, room.player2].find(u => u && u !== me && u in room.away) : null
  const bar = (side, place) => (
    <PlayerBar room={room} side={side} place={place} isMe={side.username === me} name={nameOf(side.username)}
      onKick={!playing && room.host === me && side.username && side.username !== me ? () => ask('game_kick') : undefined} />
  )

  return (
    <div className="gk-room page-shell" data-status={room.status} style={{ '--gk-table': `url("${tableTexture(isDark)}")` }} onPointerDownCapture={() => sound.unlock()} onPointerUpCapture={() => sound.unlock()}>
      <header className="gk-head">
        <h1 className="gk-head__name">{roomName}</h1>
        <Mode room={room} />
        {room.watchers > 0 && <span className="gk-head__watch tnum" role="img" aria-label={t('games.gomoku.online.watchers', { count: room.watchers })}><Eye size={15} aria-hidden="true" /> {room.watchers}</span>}
        <button type="button" className="gk-btn gk-btn--quiet gk-btn--icon" aria-pressed={soundOn} aria-label={t(soundOn ? 'games.gomoku.online.soundOff' : 'games.gomoku.online.soundOn')}
          onClick={() => { sound.setOn(!soundOn); setSoundOn(!soundOn); sound.unlock() }}>
          {soundOn ? <Volume2 size={19} /> : <VolumeX size={19} />}
        </button>
        <button type="button" className="gk-btn gk-btn--quiet" data-act="leave" disabled={isSeated && (busy || !connected)} onClick={leave}>
          <LogOut size={17} aria-hidden="true" /> {t('games.gomoku.online.leaveRoom')}
        </button>
      </header>

      <div className="gk-table">
        <div className="gk-light" aria-hidden="true" />
        <div className="gk-main">
          {bar(top, 'top')}
          <div className="gk-boardwrap">
            <GomokuBoard moves={room.moves} selected={canPlay ? selected : null} onSelect={setSelected} onConfirm={confirm} myColor={myColor}
              active={canPlay} winCells={room.result?.cells} dim={room.status === 'waiting' || !!awayName || !connected} />

            {room.status === 'waiting' && (
              <div className="gk-plaque" data-testid="prepare">
                <h2>{t(opponent || (!isSeated && room.player2) ? 'games.gomoku.online.prepareTitle' : 'games.gomoku.online.waitingJoin')}</h2>
                <ul>
                  {[bottom, top].map(side => (
                    <li key={side.color} className={room.ready.includes(side.username) ? 'is-ready' : ''}>
                      <StoneIcon color={side.color} size={34} />
                      <span>{side.username ? nameOf(side.username) : t('games.gomoku.online.seatOpenShort')}</span>
                      <em>{room.ready.includes(side.username) ? <><Check size={15} aria-hidden="true" /> {t('games.gomoku.online.ready')}</> : side.username ? t('games.gomoku.online.notReady') : '…'}</em>
                    </li>
                  ))}
                </ul>
                {isSeated && opponent && (
                  <button type="button" data-act="ready" className={`gk-btn gk-btn--wide${iAmReady ? '' : ' gk-btn--main'}`} disabled={busy || !connected} onClick={() => ready(!iAmReady)}>
                    {t(iAmReady ? 'games.gomoku.online.unready' : 'games.gomoku.online.getReady')}
                  </button>
                )}
              </div>
            )}
            {connected && awayName && (
              <div className="gk-notice is-high" role="status" data-testid="away">
                <strong>{t('games.gomoku.online.awayTitle', { name: nameOf(awayName) })}</strong>
                <Clock ms={room.away[awayName]} at={room.at} running down every={500}>
                  {ms => <span className="gk-notice__time tnum">{clock(ms + 999)}</span>}
                </Clock>
                <span>{t('games.gomoku.online.awayText')}</span>
              </div>
            )}
            {!connected && <div className="gk-notice" role="status"><strong>{t('games.gomoku.online.reconnecting')}</strong><span>{t('games.gomoku.online.reconnectText')}</span></div>}
            {banner && (
              <div className="gk-start" role="status" data-testid="start">
                <div className="gk-start__ink" style={{ backgroundImage: `url("${brushTexture()}")` }} aria-hidden="true" />
                <strong>{t('games.gomoku.online.gameStart')}</strong>
                <span>{myColor ? t(`games.gomoku.online.youPlay.${myColor}`) : t('games.gomoku.online.blackFirst')}</span>
              </div>
            )}
          </div>
          {bar(bottom, 'bottom')}
          <div className="gk-actions" data-testid="actions">{actions}</div>
        </div>

        <aside className="gk-side" aria-label={t('games.gomoku.online.moveTimes')}>
          <h2>{t('games.gomoku.online.moveTimes')}</h2>
          {log.length === 0 ? <p className="gk-side__empty">{t('games.gomoku.online.noMoves')}</p> : (
            <ol className="gk-log" reversed>
              {log.map(m => (
                <li key={m.n} data-move={m.n}>
                  <span className="gk-log__n tnum">{m.n}</span><StoneIcon color={m.color} size={18} />
                  <span className="gk-log__cell tnum">{cellName(m.index)}</span><span className="gk-log__ms tnum">{seconds(m.ms)}</span>
                </li>
              ))}
            </ol>
          )}
        </aside>
      </div>

      {playing && room.leave?.by === me && <LeaveDialog room={room} onStay={() => ask('game_leave_cancel')} />}
      {resigning && playing && (
        <ConfirmDialog title={t('games.gomoku.online.resignTitle')} message={t('games.gomoku.online.resignText')} confirmLabel={t('games.gomoku.online.resign')}
          cancelLabel={t('games.gomoku.online.stay')} busy={busy} onClose={() => setResigning(false)} onConfirm={async () => { await ask('game_resign'); setResigning(false) }} />
      )}
      {showResult && room.result && (
        <ResultDialog room={room} me={me} nameOf={nameOf} canRematch={isSeated && !!opponent} nextColor={room.black === me ? 'black' : 'white'} busy={busy}
          onRematch={() => ready(true)} onStay={() => setShowResult(false)} onLobby={leave} />
      )}
    </div>
  )
}
