import React from 'react'
import { Copy, Crown, LogOut, Minus, Plus, Share2 } from 'lucide-react'
import { useI18n } from '../../i18n'
import { cleanCode, sharePath, stepValue } from '../../lib/partyRoom'
import AddFriendButton from '../AddFriendButton'
import InviteFriends from '../InviteFriends'
import { ConfirmDialog } from '../Modal'
import { PageHead } from '../PageShell'
import { TabBar } from '../ModuleShell'
import ShareButton from '../ShareButton'
import './PartyRoom.css'

/* What every party game's page looks like around the game itself. `p` is what
   usePartyRoom() returns. Text a game does not write itself is games.party.*. */

/** The page: title and exit, the stage with a scene, the panel beside it and
 *  an aside under the scene, the send-out question and the toast. */
export function PartyPage({ p, className, scene, panel, aside, ...stage }) {
  const { room, tx } = p
  const mode = !room ? 'entry' : room.status !== 'playing' || !room.in_room ? 'lobby' : p.phaseName
  // During a round the phone's bottom bar steps aside (DOCK_OBSTACLES in
  // GlassDock.jsx looks for is-round).
  return (
    <div className={`pt ${className} page-shell`}>
      <PageHead
        title={tx('title')}
        actions={room && (
          <div className="pt-headactions">
            <button type="button" className="pt-iconbtn" onClick={p.leave}>
              <LogOut size={16} strokeWidth={1.75} /> {tx(room.status === 'lobby' ? 'leaveRoom' : 'exit')}
            </button>
          </div>
        )}
      />
      <div className={`pt-stage pt-stage--${mode}${p.live && room.in_room ? ' is-round' : ''}`} {...stage}>
        {scene && <div className="pt-stage__scene">{scene}</div>}
        <div className="pt-stage__panel">{panel}</div>
        {aside && <div className="pt-stage__aside">{aside}</div>}
      </div>
      {p.kicking && (
        <ConfirmDialog title={tx('kickTitle')} itemName={p.kicking.display_name} confirmLabel={tx('kick')} busy={p.busy}
                       onConfirm={p.kick} onClose={() => p.setKicking(null)} />
      )}
      {p.toast && <div className="pt-toast" role="status">{p.toast}</div>}
    </div>
  )
}

/** Open a table or join one. */
export function PartyEntry({ p, children }) {
  const { tx, code, setCode, busy } = p
  return (
    <div className="pt-entry">
      <div className="pt-entry__cards">
        <section className="pt-card">
          <h2>{tx('createTitle')}</h2>
          <button type="button" className="pt-btn pt-btn--primary" onClick={p.create} disabled={busy}>{tx('createBtn')}</button>
        </section>
        <section className="pt-card">
          <h2>{tx('joinTitle')}</h2>
          <div className="pt-joinrow">
            <input className="pt-input" value={code} maxLength={8} inputMode="text" autoCapitalize="characters"
                   autoComplete="off" spellCheck={false} aria-label={tx('roomCode')}
                   onChange={e => setCode(cleanCode(e.target.value))}
                   onKeyDown={e => { if (e.key === 'Enter' && code) p.join() }}
                   placeholder={tx('joinPlaceholder')} />
            <button type="button" className="pt-btn" onClick={p.join} disabled={busy || !code}>{tx('joinBtn')}</button>
          </div>
        </section>
      </div>
      {children}
    </div>
  )
}

/** The waiting room: the code, the seats, the host's settings, start.
 *  `face(player)` draws a player; `settings` is [key, text of its value,
 *  the values to pick from when it is a choice and not a number];
 *  `foot`, `settingsNote` and `startNote` are the game's own extras. */
export function PartyLobby({ p, face, settings, foot, settingsNote, startNote, onStart, children }) {
  const { t } = useI18n()
  const { room, players, isHost, me, busy, send, tx } = p
  const n = players.length
  const lack = room.min_players - n
  const limits = room.limits || {}
  const copyCode = () => navigator.clipboard?.writeText(room.code).then(() => p.setToast(tx('codeCopied')), () => p.setToast(tx('copyFailed')))
  return (
    <div className="pt-lobby">
      <div className="pt-code">
        <span className="pt-code__label">{tx('roomCode')}</span>
        <strong className="pt-code__value">{room.code}</strong>
        <div className="pt-code__actions">
          {room.in_room && <InviteFriends className="pt-chip" game={p.game} room={room.code} seats={room.max_players} people={players.map(x => x.username)} />}
          <ShareButton className="pt-chip" path={sharePath(p.route, room.code)} name={tx('title')}
            icon={<Share2 size={15} strokeWidth={1.75} />} />
          <button type="button" className="pt-chip" onClick={copyCode}>
            <Copy size={15} strokeWidth={1.75} /> {tx('copyCode')}
          </button>
        </div>
      </div>
      <ul className="pt-roster">
        {Array.from({ length: room.max_players }, (_, i) => i + 1).map(seat => {
          const x = players.find(y => y.seat === seat)
          return x ? (
            <li className="pt-seat" key={x.username}>
              {face(x)}
              <span className="pt-seat__name">{x.display_name}{x.username === me ? t('games.you') : ''}</span>
              <span className="pt-seat__row">
                {x.is_host && <span className="pt-tag"><Crown size={12} strokeWidth={2} /> {tx('hostTag')}</span>}
                <AddFriendButton quiet className="pt-add" username={x.username} name={x.display_name} compact={isHost || x.is_host} showToast={p.setToast} />
                {isHost && !x.is_host && (
                  <button type="button" className="pt-seat__kick" disabled={busy} aria-label={tx('kickName', { name: x.display_name })}
                          onClick={() => p.setKicking(x)}>{tx('kick')}</button>
                )}
              </span>
            </li>
          ) : (
            <li key={`empty${seat}`}>
              <button type="button" className="pt-seat pt-seat--empty" disabled={busy || !room.in_room}
                      onClick={() => send('seat', { seat })}>
                <b className="pt-seat__hole tnum">{seat}</b>
                <span className="pt-seat__name">{tx('takeSeat')}</span>
              </button>
            </li>
          )
        })}
      </ul>
      <div className="pt-roster__foot">
        <p className="pt-count">{tx('seated', { n, max: room.max_players })}</p>
        {room.in_room && foot}
      </div>
      <section className="pt-pacebox" aria-label={tx('settings.title')}>
        <h2>{tx('settings.title')}</h2>
        {settings.filter(([k]) => limits[k]).map(([k, show, choices]) => {
          const value = room.settings[k]
          const label = tx(`settings.${k}`)
          const step = (dir, name, Icon) => {
            const next = stepValue(limits[k], value, dir)
            return (
              <button type="button" aria-label={tx(`settings.${name}`, { name: label })} disabled={busy || next == null}
                      onClick={() => send('settings', { [k]: next })}><Icon size={16} strokeWidth={2} /></button>
            )
          }
          return (
            <div className="pt-field" key={k}>
              <span className="pt-field__label">{label}</span>
              {isHost && choices ? (
                <TabBar name={`pt-${k}`} label={label} className="" value={value} onChange={v => busy || send('settings', { [k]: v })}
                  disabled={limits[k].min === limits[k].max} tabs={choices.map(c => ({ key: c, label: show(c) }))} />
              ) : isHost ? (
                <span className="pt-step">
                  {step(-1, 'less', Minus)}
                  <output className="tnum" aria-live="polite">{show(value)}</output>
                  {step(1, 'more', Plus)}
                </span>
              ) : (
                <b className="pt-field__value tnum">{show(value)}</b>
              )}
            </div>
          )
        })}
        {settingsNote && <p className="pt-fine">{settingsNote}</p>}
      </section>
      {isHost ? (
        <div className="pt-hostbox">
          <button type="button" className="pt-btn pt-btn--primary pt-btn--big" disabled={lack > 0 || busy} onClick={onStart}>
            {lack > 0 ? tx('needMore', { n: lack, count: lack }) : tx('start', { n })}
          </button>
          {startNote && <p className="pt-fine">{startNote}</p>}
        </div>
      ) : (
        <p className="pt-wait">{room.status === 'playing' ? tx('err.GAME_STARTED') : tx('waitingHost')}</p>
      )}
      {children}
    </div>
  )
}

/** The rules, in `steps` numbered lines: how.title, how.s1 … */
export function HowTo({ p, steps = 5 }) {
  return (
    <section className="pt-how">
      <h2>{p.tx('how.title')}</h2>
      <ol>
        {Array.from({ length: steps }, (_, i) => (
          <li key={i}><span className="pt-how__n">{i + 1}</span><span>{p.tx(`how.s${i + 1}`)}</span></li>
        ))}
      </ol>
    </section>
  )
}

/** What is going on, how long is left, and a line that runs down with it. */
export function PhaseBar({ title, left, progress, live }) {
  return (
    <div className="pt-bar">
      <div className="pt-bar__row">
        <h2 className="pt-bar__title" aria-live={live}>{title}</h2>
        {left != null && <span className="pt-bar__time tnum" aria-live="off">{left}</span>}
      </div>
      <div className="pt-bar__track" aria-hidden="true"><span style={{ transform: `scaleX(${1 - progress})` }} /></div>
    </div>
  )
}

/** The end of a game: the host deals again, the others wait. */
export function AgainButton({ p, open }) {
  return p.isHost || open
    ? <button type="button" className="pt-btn pt-btn--primary pt-btn--big" disabled={p.busy} onClick={() => p.send('again')}>{p.tx('again')}</button>
    : <p className="pt-wait">{p.tx('waitHost')}</p>
}
