import React, { useCallback, useRef, useState } from 'react'
import { useSearchParams } from 'react-router-dom'
import { Bot, Eye, Plus } from 'lucide-react'
import { useAuth } from '../../App'
import { errText, useI18n } from '../../i18n'
import { isImeEnter } from '../../lib/enterSubmit'
import { clock, seated } from '../../lib/gomoku'
import { LEVELS } from '../../lib/gomokuAi'
import { PageHead } from '../../components/PageShell'
import { TabBar, Toast, useToast } from '../../components/ModuleShell'
import Clock from '../../components/gomoku/Clock'
import ComputerGame from '../../components/gomoku/ComputerGame'
import Leaderboard from '../../components/gomoku/Leaderboard'
import { Avatar } from '../../components/gomoku/PlayerBar'
import { Mode, Rank } from '../../components/gomoku/Rank'
import Room from '../../components/gomoku/Room'
import { StoneDefs, StoneIcon } from '../../components/gomoku/Stone'
import useGomoku from '../../components/gomoku/useGomoku'
import './OnlineGomoku.css'

/** /fun/gomoku-online: the lobby, and with `?room=<id>` one room. The room id
 *  is in the address so that a refresh comes back to the same game.
 *  `?ai=<level>` is a game against the computer, all in this browser;
 *  `?tab=ranks` is the leaderboard. */
export default function OnlineGomoku() {
  const { user } = useAuth()
  const { t } = useI18n()
  const [params, setParams] = useSearchParams()
  const roomId = params.get('room'), level = params.get('ai')
  const tab = params.get('tab') === 'ranks' ? 'ranks' : 'rooms'
  const [toast, show] = useToast()
  const [creating, setCreating] = useState(null)   // the open form: 'room' | 'computer'
  const [name, setName] = useState('')
  const [mode, setMode] = useState('ranked')
  const [rival, setRival] = useState('easy')
  const [busy, setBusy] = useState(false)

  const go = useCallback(id => setParams(id ? { room: id } : {}, { replace: !id }), [setParams])
  const say = useCallback(ack => show(errText(ack, t), 'danger'), [show, t])
  // True from pressing Leave until the lobby is back: the empty seat, or the
  // room closing behind the last player, is then no news.
  const leaving = useRef(false)
  const { connected, rooms, room, send } = useGomoku(roomId, (code) => {
    go(null)
    if (!leaving.current) say({ code })
    leaving.current = false
  })
  const exit = useCallback((why) => {
    const expected = leaving.current && why !== 'left'
    leaving.current = false
    go(null)
    if (why && !expected) show(t(`games.gomoku.online.exit.${why}`), 'warning')
  }, [go, show, t])

  const me = user.username
  const act = async (event, data) => {
    setBusy(true)
    const ack = await send(event, data)
    setBusy(false)
    if (!ack.ok) { say(ack); return }
    setCreating(null)
    setName('')
    go(ack.room_id)
  }
  const open = (form) => { setParams({}, { replace: true }); setCreating(form) }
  const create = () => {
    if (creating === 'room') { act('game_create', { name: name.trim(), mode }); return }
    setCreating(null)
    setParams({ ai: rival })
  }

  if (roomId || Object.keys(LEVELS).includes(level)) {
    return (
      <>
        <StoneDefs />
        <Toast toast={toast} />
        {!roomId ? <ComputerGame key={level} user={user} level={level} leaving={leaving} onExit={exit} say={say} />
          : room ? <Room room={room} me={me} connected={connected} send={send} leaving={leaving} onExit={exit} say={say} />
          : <div className="page-shell"><p className="gk-loading" role="status">{t('games.gomoku.online.opening')}</p></div>}
      </>
    )
  }

  const nameOf = (r, u) => r.people[u]?.display_name || t('common.member')
  const mine = rooms?.list.find(r => seated(r, me))
  const others = (rooms?.list || []).filter(r => r !== mine)

  return (
    <div className="page-shell gk-lobby">
      <StoneDefs />
      <Toast toast={toast} />
      <PageHead
        title={t('games.gomoku.online.title')}
        actions={!mine && (
          <>
            <button type="button" className="btn btn-primary" disabled={!connected} onClick={() => open('room')}>
              <Plus size={18} className="me-1" aria-hidden="true" />{t('games.gomoku.online.createRoom')}
            </button>
            <button type="button" className="btn btn-outline-secondary" data-act="computer" onClick={() => open('computer')}>
              <Bot size={18} className="me-1" aria-hidden="true" />{t('games.gomoku.computer.title')}
            </button>
          </>
        )}
      />

      <TabBar
        name="gomoku-tab" label={t('games.gomoku.online.title')} value={tab} onChange={key => setParams(key === 'ranks' ? { tab: key } : {}, { replace: true })}
        tabs={['rooms', 'ranks'].map(key => ({ key, label: t(`games.gomoku.online.tabs.${key}`) }))}
      />

      {creating && !mine && tab === 'rooms' && (
        <form className="gk-create" onSubmit={(e) => { e.preventDefault(); create() }}>
          {creating === 'room' ? (
            <>
              <input
                className="form-control" autoFocus maxLength={50} value={name} aria-label={t('games.gomoku.online.roomName')}
                placeholder={t('games.gomoku.online.defaultRoomName', { name: user.display_name || t('common.member') })}
                onChange={e => setName(e.target.value)} onKeyDown={(e) => { if (isImeEnter(e)) e.preventDefault() }}
              />
              <TabBar
                name="gomoku-mode" className="" label={t('games.gomoku.online.mode.label')} value={mode} onChange={setMode}
                tabs={['ranked', 'casual'].map(key => ({ key, label: t(`games.gomoku.online.mode.${key}`) }))}
              />
              <button type="submit" className="btn btn-primary" disabled={busy || !connected}>{t('games.gomoku.online.create')}</button>
            </>
          ) : (
            <>
              <TabBar
                name="gomoku-level" className="" label={t('games.gomoku.computer.level.label')} value={rival} onChange={setRival}
                tabs={Object.keys(LEVELS).map(key => ({ key, label: t(`games.gomoku.computer.level.${key}`) }))}
              />
              <button type="submit" className="btn btn-primary" autoFocus>{t('games.gomoku.computer.start')}</button>
            </>
          )}
          <button type="button" className="btn btn-outline-secondary" onClick={() => setCreating(null)}>{t('common.cancel')}</button>
        </form>
      )}

      {mine && (
        <section className="gk-back" data-testid="mine">
          <div className="gk-back__stones" aria-hidden="true"><StoneIcon color="black" size={44} /><StoneIcon color="white" size={44} /></div>
          <div>
            <h2>{t(mine.status === 'playing' ? 'games.gomoku.online.mineGame' : 'games.gomoku.online.mineRoom')}</h2>
            <p>
              {mine.name || t('games.gomoku.online.defaultRoomName', { name: nameOf(mine, mine.host) })}
              {mine.status === 'playing' && mine.away[me] !== undefined && (
                <Clock ms={mine.away[me]} at={rooms.at} running down every={500}>
                  {ms => <> · {t('games.gomoku.online.backWithin', { time: clock(ms) })}</>}
                </Clock>
              )}
            </p>
          </div>
          <button type="button" className="btn btn-primary" onClick={() => go(mine.id)}>{t(mine.status === 'playing' ? 'games.gomoku.online.backToGame' : 'games.gomoku.online.reEnter')}</button>
        </section>
      )}

      {tab === 'ranks' && <Leaderboard user={user} />}
      {tab === 'rooms' && (rooms === null ? <p className="gk-loading" role="status">{t('common.loading')}</p> : !others.length && !mine ? (
        <div className="gk-empty">
          <div className="gk-empty__board" aria-hidden="true"><StoneIcon color="black" size={58} /><StoneIcon color="white" size={58} /></div>
          <p>{t('games.gomoku.online.noRooms')}</p>
        </div>
      ) : (
        <ul className="gk-rooms">
          {others.map((r) => {
            const open = r.status !== 'playing' && !r.player2
            const state = r.status === 'playing' ? 'playing' : open ? 'waiting' : 'preparing'
            return (
              <li key={r.id} className={`gk-card is-${state}`} data-room={r.id}>
                <div className="gk-card__top">
                  <h2>{r.name || t('games.gomoku.online.defaultRoomName', { name: nameOf(r, r.host) })}</h2>
                  <Mode room={r} />
                  <span className="gk-card__state">{t(`games.gomoku.online.state.${state}`)}</span>
                </div>
                <div className="gk-card__seats">
                  {[r.host, r.player2].map((u, i) => (
                    <React.Fragment key={u || i}>
                      {i > 0 && <span className="gk-card__vs" aria-hidden="true">{t('games.gomoku.online.vs')}</span>}
                      <span className={`gk-card__seat${u ? '' : ' is-empty'}`}>
                        {u ? <Avatar person={r.people[u]} name={nameOf(r, u)} size={34} /> : <span className="gk-avatar gk-avatar--empty" />}
                        <span>{u ? nameOf(r, u) : t('games.gomoku.online.seatOpenShort')}<Rank person={r.people[u]} size={16} /></span>
                      </span>
                    </React.Fragment>
                  ))}
                </div>
                <div className="gk-card__foot">
                  <span>{[r.status === 'playing' && t('games.gomoku.moveNo', { n: r.move_count + 1 }), r.watchers > 0 && t('games.gomoku.online.watchers', { count: r.watchers })].filter(Boolean).join(' · ')}</span>
                  <button type="button" className="btn btn-outline-secondary btn-sm" onClick={() => go(r.id)}><Eye size={15} className="me-1" aria-hidden="true" />{t('games.gomoku.online.watch')}</button>
                  {open && <button type="button" className="btn btn-primary btn-sm" disabled={busy || !connected || mine?.status === 'playing'} onClick={() => act('game_sit', { room_id: r.id })}>{t('games.gomoku.online.join')}</button>}
                </div>
              </li>
            )
          })}
        </ul>
      ))}
    </div>
  )
}
