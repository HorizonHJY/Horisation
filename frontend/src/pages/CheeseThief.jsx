import React, { useEffect, useMemo, useRef, useState } from 'react'
import { Check, Dices, Eye, Moon, Plus, Volume2, VolumeX } from 'lucide-react'
import { AgainButton, HowTo, PartyEntry, PartyLobby, PartyPage, PhaseBar } from '../components/party/PartyRoom'
import KitchenScene from '../components/cheese/KitchenScene'
import { ACCESSORIES, CheeseMark, Die, MouseHead, RoleMark } from '../components/cheese/MouseArt'
import { api } from '../api'
import { useI18n } from '../i18n'
import { SETTING_KEYS, cueFor, fmtSetting, iWon, lookOf, pollMs, sceneFor, stepAt, tapKey, toggleChoice } from '../lib/cheeseThief'
import { fmtClock, nameOf } from '../lib/partyRoom'
import usePartyRoom from '../lib/usePartyRoom'
import * as sound from '../lib/cheeseSound'
import './CheeseThief.css'

/* Cheese Thief — 4 to 8 people at one table, a phone each.

   The server owns the round: the deal, the clock and what each player may
   know right now (ct_db.state). usePartyRoom asks for that state on a timer
   and sends taps; the frame, the entry and the waiting room are
   components/party. This page draws the round.

   The night is led by a voice: the host's phone calls each hour ("three
   o'clock mice, open your eyes … close your eyes"). People asleep keep their
   eyes shut and touch nothing. The table can still see every screen, so
   asleep or awake the board is the same tiles in the same places on the same
   background; the two differ only in small marks and two small lines of text.

   Copy: games.cheeseThief.* over games.party.*; names and the room code come from the server. */

const EMPTY_TAP = { key: '', targets: [], sent: false, peek: null }
const DEMO_MICE = [0, 1, 2, 3, 4].map(i => ({ key: `demo${i}`, coat: i, accessory: i, no: i + 1, awake: false }))

/** A player's mouse, wearing its seat number. */
function NumberedHead({ player, ...rest }) {
  const { coat, accessory } = lookOf(player?.look)
  return (
    <span className="pt-numbered">
      <MouseHead coat={coat} accessory={ACCESSORIES[accessory]} {...rest} />
      <b className="tnum">{player?.seat}</b>
    </span>
  )
}

/** Press and hold to look; let go and it is covered again. Nothing secret is
 *  in the DOM while the card is face down. */
function HoldCard({ label, hint, compact = false, children }) {
  const [down, setDown] = useState(false)
  useEffect(() => {
    const cover = () => setDown(false)
    document.addEventListener('visibilitychange', cover)
    window.addEventListener('blur', cover)
    return () => { document.removeEventListener('visibilitychange', cover); window.removeEventListener('blur', cover) }
  }, [])
  const key = (on) => (e) => { if (e.key === ' ' || e.key === 'Enter') { e.preventDefault(); setDown(on) } }
  return (
    <button type="button" className={`ct-hold${compact ? ' ct-hold--compact' : ''}${down ? ' is-down' : ''}`}
            aria-pressed={down}
            onPointerDown={(e) => { e.currentTarget.setPointerCapture?.(e.pointerId); setDown(true) }}
            onPointerUp={() => setDown(false)} onPointerCancel={() => setDown(false)}
            onLostPointerCapture={() => setDown(false)}
            onKeyDown={key(true)} onKeyUp={key(false)} onBlur={() => setDown(false)}
            onContextMenu={(e) => e.preventDefault()}>
      <span className="ct-hold__back" aria-hidden={down}>
        <span className="ct-hold__badge"><Eye size={compact ? 18 : 22} strokeWidth={1.75} /></span>
        <span className="ct-hold__label">{label}</span>
        {hint && <span className="ct-hold__hint">{hint}</span>}
      </span>
      {down && <span className="ct-hold__face">{children}</span>}
    </button>
  )
}

export default function CheeseThief() {
  const { t, lang } = useI18n()
  const p = usePartyRoom({ game: 'cheese-thief', copy: 'cheeseThief', done: 'result', pollMs })
  const { me, room, roomCode, phase, phaseName, offset, now, live, awake, left, progress, players, isHost, busy, tx, fail, send, setToast } = p
  const [tap, setTap] = useState(EMPTY_TAP)
  const [ballot, setBallot] = useState(null)
  const [muted, setMuted] = useState(() => sound.isMuted())
  const [soundOn, setSoundOn] = useState(() => sound.isUnlocked())
  const spoken = useRef('')

  const start = () => {
    setSoundOn(sound.unlock())                       // inside the tap, or the browser stays silent
    send('start', {}, 'startFailed')
  }

  // ── the peek and the thief's choice: the only taps of the night ──
  const key = tapKey(room)
  const cur = tap.key === key ? tap : EMPTY_TAP
  const mine = room?.me

  const nightTap = async (target) => {
    if (!mine?.can_peek || cur.targets.length || mine?.peek) return
    setTap({ key, targets: [target], sent: true, peek: null })
    const d = await api.post(`/api/cheese-thief/rooms/${roomCode}/night`, { hour: phase.hour, target })
    if (d.ok && d.peek) setTap(prev => (prev.key === key ? { ...prev, targets: [d.peek.target], peek: d.peek } : prev))
  }
  const taps = mine?.choose || 0
  const pickTap = (target) => {
    if (!mine.candidates.includes(target)) return setToast(tx('pick.onlyMarked'))
    setTap({ ...EMPTY_TAP, key, targets: toggleChoice(cur.targets, target, taps) })
  }
  const pickReady = taps > 0 && cur.targets.length === taps && !cur.sent && !mine?.picked
  const confirmPick = async () => {
    setTap({ ...cur, sent: true })
    const d = await api.post(`/api/cheese-thief/rooms/${roomCode}/pick`, { targets: cur.targets })
    if (d.ok) return
    setTap(cur)
    if (step !== 'close') fail(d, 'tapFailed')
  }
  const castVote = () => ballot && send('vote', { target: ballot }, 'voteFailed')
  useEffect(() => { setBallot(null) }, [room?.round, phaseName])

  // ── the host's phone leads the night ──
  const step = stepAt(phase, offset, now)
  const cue = room?.status === 'playing' ? cueFor(phase, step) : null
  // Time is up with everyone chosen and nothing confirmed: that choice counts.
  const pickOver = phaseName === 'pick' && step === 'close' && cur.targets.length === taps
  useEffect(() => {
    if (!pickOver || !pickReady) return
    const id = setTimeout(confirmPick, 400)          // a send that fails is tried again until the step ends
    return () => clearTimeout(id)
  }, [pickOver, pickReady, cur.targets])
  useEffect(() => {
    if (!isHost || room?.status !== 'playing') return
    const mark = `${roomCode}:${room.round}:${phaseName}:${cue || ''}`
    if (spoken.current === mark) return
    const first = spoken.current === ''
    spoken.current = mark
    if (first && phaseName !== 'prep') return          // a reload mid-round does not replay the call
    if (cue) sound.call(tx(`say.${cue}`), lang, phaseName === 'night' ? phase.hour : 1, step !== 'close')
    else if (phaseName === 'discuss') sound.bell(1)
    else if (phaseName === 'vote') sound.bell(2)
    else if (phaseName === 'result') sound.bell(3)
  }, [isHost, room?.status, room?.round, roomCode, phaseName, phase?.hour, cue, step, lang, tx])
  useEffect(() => { if (room?.status !== 'playing') spoken.current = '' }, [room?.status])
  useEffect(() => () => sound.stopSpeech(), [])

  // ── derived ──
  const others = useMemo(() => players.filter(p => p.username !== me), [players, me])
  const name = (u) => nameOf(players, u)
  const names = (list) => (list || []).map(name).join(tx('sep'))
  const scene = sceneFor(room?.status === 'playing' ? phase : null)
  const result = room?.result
  const mice = room
    ? players.map(x => ({ key: x.username, ...lookOf(x.look), no: x.seat, awake: scene.awake }))
    : DEMO_MICE
  const sceneLabel = scene.time === 'night' && phaseName === 'night' ? tx('scene.hour', { n: phase.hour })
    : phaseName === 'dusk' ? tx('scene.dusk')
    : scene.time === 'night' ? tx('scene.late')
    : scene.time === 'dawn' ? tx('scene.dawn') : tx('scene.evening')

  const toggleMute = () => {
    const next = !muted
    sound.setMuted(next); setMuted(next)
    if (!next) setSoundOn(sound.unlock())
  }

  const head = (u, size = 40, extra = {}) => (
    <NumberedHead player={players.find(p => p.username === u)} size={size} {...extra} />
  )

  // ── what a role card says ──
  const wakeLine = (dice) => {
    const hours = [...new Set(dice || [])].sort((a, b) => a - b)
    return hours.length > 1 ? tx('role.wakeTwo', { a: hours[0], b: hours[1] }) : tx('role.wakeOne', { n: hours[0] })
  }
  const knowLines = (role, know) => {
    if (!know) return []
    if (role === 'thief') return [know.accomplices.length ? tx('know.yourAccomplices', { names: names(know.accomplices) }) : tx('know.noAccomplice')]
    if (role === 'accomplice') {
      const out = [know.thief ? tx('know.thiefIs', { name: name(know.thief) }) : tx('know.thiefUnknown')]
      if (know.accomplices.length) out.push(tx('know.otherAccomplice', { names: names(know.accomplices) }))
      return out
    }
    if (role === 'scapegoat') {                        // picked by the thief or not, it plays for itself
      const out = [tx('role.scapegoatHint')]
      if (know.thief) out.push(tx('know.thiefIs', { name: name(know.thief) }))
      if (know.accomplices.length) out.push(tx('know.otherAccomplice', { names: names(know.accomplices) }))
      return out
    }
    return [tx('know.sleepy')]
  }
  const nightLine = (n) => {
    const cheese = n.cheese === 'here' ? tx('night.cheeseHere')
      : n.cheese === 'gone' ? tx('night.cheeseGone')
      : n.taken_by === me ? tx('night.youTook') : tx('night.tookBy', { name: name(n.taken_by) })
    const company = n.others.length ? tx('night.alsoUp', { names: names(n.others) }) : tx('night.alone')
    return { cheese, company }
  }

  const roleFace = ({ role, dice, know }) => (
    <span className="ct-face">
      <span className="ct-face__art">
        {head(me, 64)}
        <RoleMark role={role} size={22} className="ct-face__loot" />
      </span>
      <span className="ct-face__role">{tx(`role.${role}`)}</span>
      <span className="ct-face__dice">
        {(dice || []).map((d, i) => <Die key={i} value={d} size={30} label={tx('dieLabel', { n: d })} />)}
        <span>{wakeLine(dice)}</span>
      </span>
      {(know ? knowLines(role, know) : [tx(`role.${role}Hint`)]).map((line, i) => <span className="ct-face__line" key={i}>{line}</span>)}
    </span>
  )

  const memoFace = (memo) => (
    <span className="ct-face ct-face--memo">
      <span className="ct-face__role">{head(me, 30)} {tx(`role.${memo.role}`)}</span>
      <span className="ct-face__dice">
        {memo.dice.map((d, i) => <Die key={i} value={d} size={24} label={tx('dieLabel', { n: d })} />)}
        <span>{wakeLine(memo.dice)}</span>
      </span>
      {knowLines(memo.role, memo.know).map((line, i) => <span className="ct-face__line" key={`k${i}`}>{line}</span>)}
      {memo.night.map(n => {
        const l = nightLine(n)
        return (
          <span className="ct-face__line" key={n.hour}>
            <b>{tx('scene.hour', { n: n.hour })}</b> {l.cheese}{tx('stop')}{l.company}
            {n.peek ? `${tx('stop')}${tx('night.peeked', { name: name(n.peek.target), n: n.peek.die })}` : ''}
          </span>
        )
      })}
    </span>
  )

  // ── the board: night hours and the accomplice step ──
  // Same tiles, same places, same look for everyone. Only someone with a
  // choice to make (`onTap`) can press one; nothing shows which phone that is.
  const board = ({ asleep = false, line1, line2, marks = {}, picked = [], locked, onTap, foot, button }) => (
    <div className="ct-board">
      <p className="ct-cue" aria-live="polite">{cue ? tx(`say.${cue}`) : tx('say.quiet')}</p>
      <div className="ct-board__note">
        <span className="ct-board__eye">{asleep ? <Moon size={16} strokeWidth={1.75} /> : <Eye size={16} strokeWidth={1.75} />}</span>
        <p className="ct-board__l1">{line1}</p>
        <p className="ct-board__l2">{line2}</p>
      </div>
      <div className="ct-tiles" data-count={others.length}>
        {others.map(p => {
          const on = picked.includes(p.username)
          const open = Boolean(onTap) && !locked
          return (
            <button type="button" key={p.username} className={`ct-tile ct-tile--night${on ? ' is-picked' : ''}`}
                    aria-disabled={!open} aria-pressed={on} tabIndex={open ? 0 : -1}
                    onClick={() => open && onTap(p.username)}>
              <span className="ct-tile__art">{head(p.username, 44, { mono: true })}</span>
              <span className="ct-tile__name">{p.display_name}</span>
              <span className="ct-tile__mark">{on && !marks[p.username] ? <Check size={13} strokeWidth={2.4} /> : marks[p.username]}</span>
            </button>
          )
        })}
      </div>
      <p className="ct-board__foot">{foot}</p>
      {button}
    </div>
  )

  const nightBoard = () => {
    const m = mine || { awake: false }
    if (!m.awake) {
      return board({ asleep: true, line1: tx('night.asleep'), line2: tx('night.keepShut'), foot: tx('night.noTap') })
    }
    const peek = m.peek || cur.peek
    const picked = peek ? [peek.target] : cur.targets
    const l = nightLine(m)
    const marks = {}
    m.others.forEach(u => { marks[u] = <Eye size={13} strokeWidth={2.2} /> })
    if (m.taken_by && m.taken_by !== me) marks[m.taken_by] = <CheeseMark size={15} />
    if (peek) marks[peek.target] = <Die value={peek.die} size={17} label={tx('dieLabel', { n: peek.die })} />
    const line2 = peek ? tx('night.peeked', { name: name(peek.target), n: peek.die })
      : m.can_peek ? tx('night.peekNow') : l.company
    const foot = !m.can_peek ? tx('night.noTap') : picked.length ? tx('night.done') : tx('night.tapOne')
    return board({ line1: `${tx('night.awake')}${tx('stop')}${l.cheese}`, line2, marks, picked,
                   locked: picked.length > 0, onTap: m.can_peek ? nightTap : null, foot })
  }

  const pickBoard = () => {
    const m = mine || { choose: 0, candidates: [] }
    // On every phone, and it never changes its look: a button only the thief
    // had, or one that lit up when ready, would point at the thief.
    const button = (
      <button type="button" className="pt-btn pt-btn--primary pt-btn--big ct-board__confirm"
              aria-disabled={!pickReady} tabIndex={pickReady ? 0 : -1} onClick={() => pickReady && confirmPick()}>
        {tx('pick.confirm')}
      </button>
    )
    if (!m.choose && !m.witnesses) {
      return board({ asleep: true, line1: tx('pick.eyesShut'), line2: tx('pick.thiefOnly'), foot: tx('night.noTap'), button })
    }
    const picked = m.picked || cur.targets
    const locked = Boolean(m.picked) || cur.sent
    const marks = {}
    if (!m.choose) {
      m.witnesses.forEach(u => { marks[u] = <CheeseMark size={15} /> })
      const line1 = m.witnesses.length ? tx('pick.oneWitness', { name: name(m.witnesses[0]) }) : tx('pick.noWitness')
      return board({ line1, line2: tx('pick.nothingToDo'), marks, foot: tx('night.noTap'), button })
    }
    if (room.config.n === 5) m.candidates.forEach(u => { marks[u] = <CheeseMark size={15} /> })
    const foot = locked ? tx('pick.done') : tx('pick.chosen', { n: picked.length, of: taps })
    return board({ line1: tx('pick.youChoose', { n: m.choose, count: m.choose }),
                   line2: room.config.n === 5 ? tx('pick.amongWitnesses') : tx('pick.anyone'),
                   marks, picked, locked, onTap: pickTap, foot, button })
  }

  // ── panels ──
  let panel = null

  if (!room) {
    panel = (
      <PartyEntry p={p}>
        <section className="ct-pace">
          <h2>{tx('pace.title')}</h2>
          <ol>
            {[1, 2, 3, 4, 5].map(i => (
              <li key={i}><span className="ct-pace__dot" /><span>{tx(`pace.r${i}`)}</span><b>{tx(`pace.t${i}`)}</b></li>
            ))}
          </ol>
        </section>
      </PartyEntry>
    )
  } else if (room.status !== 'playing' || !room.in_room) {
    const showSetting = (k) => (value) => { const s = fmtSetting(k, value); return tx(`settings.${s.unit}`, { n: s.n }) }
    panel = (
      <PartyLobby p={p} face={x => head(x.username, 44)} onStart={start}
                  settings={SETTING_KEYS.map(k => [k, showSetting(k), k === 'advanced' && [0, 1]])}
                  settingsNote={tx(isHost ? 'settings.hostNote' : 'settings.guestNote')}
                  startNote={tx(muted ? 'soundOffNote' : 'soundNote')}
                  foot={(
                    <button type="button" className="pt-chip" disabled={busy} onClick={() => send('look')}>
                      <Dices size={15} strokeWidth={1.75} /> {tx('newLook')}
                    </button>
                  )}>
        {!('wakeLock' in navigator) && <p className="pt-fine">{tx('noWakeLock')}</p>}
      </PartyLobby>
    )
  } else if (phaseName === 'prep') {
    panel = (
      <div className="ct-prep">
        <PhaseBar title={tx('prep.title')} left={left} progress={progress} />
        <p className="ct-prep__n tnum">{left}</p>
        <p className="pt-lead">{tx('prep.body')}</p>
        {awake === false && <p className="pt-fine">{tx('noWakeLock')}</p>}
      </div>
    )
  } else if (phaseName === 'dusk' || phaseName === 'dawn') {
    panel = (
      <div className="ct-prep">
        <PhaseBar title={tx(`${phaseName}.title`)} left={left} progress={progress} />
        <p className="ct-cue ct-cue--big" aria-live="polite">{tx(`say.${phaseName}`)}</p>
        <p className="pt-lead">{tx(`${phaseName}.body`)}</p>
      </div>
    )
  } else if (phaseName === 'role' || phaseName === 'recheck') {
    panel = (
      <div className="ct-look">
        <PhaseBar title={tx(`${phaseName}.title`)} left={left} progress={progress} />
        <HoldCard label={tx('hold.label')} hint={tx('hold.hint')}>
          {mine && roleFace({ role: mine.role, dice: mine.dice, know: phaseName === 'recheck' ? mine.know : null })}
        </HoldCard>
        <p className="pt-lead">{tx(`${phaseName}.body`)}</p>
      </div>
    )
  } else if (phaseName === 'night') {
    panel = (
      <div className="ct-nightpanel">
        <PhaseBar title={tx('scene.hour', { n: phase.hour })} left={left} progress={progress} />
        {nightBoard()}
      </div>
    )
  } else if (phaseName === 'pick') {
    panel = (
      <div className="ct-nightpanel">
        <PhaseBar title={tx('pick.title')} left={left} progress={progress} />
        {pickBoard()}
      </div>
    )
  } else if (phaseName === 'discuss') {
    panel = (
      <div className="ct-talk">
        <PhaseBar title={tx('discuss.title')} left={fmtClock(left)} progress={progress} />
        <p className="pt-lead">{tx('discuss.body')}</p>
        <HoldCard compact label={tx('hold.memo')} hint={tx('hold.hint')}>
          {mine?.memo && memoFace(mine.memo)}
        </HoldCard>
        {isHost ? (
          <div className="ct-talk__host">
            <button type="button" className="pt-btn" disabled={busy || room.extend.used >= room.extend.max}
                    onClick={() => send('extend', { seen: room.extend.used })}>
              <Plus size={16} strokeWidth={2} /> {tx('discuss.addMinute')}
            </button>
            <button type="button" className="pt-btn pt-btn--primary" onClick={() => send('vote-now')}>{tx('discuss.voteNow')}</button>
          </div>
        ) : <p className="pt-wait">{tx('discuss.hostCanVote')}</p>}
      </div>
    )
  } else if (phaseName === 'vote') {
    const voted = mine?.vote
    panel = (
      <div className="ct-votepanel">
        <PhaseBar title={tx('vote.title')} left={left} progress={progress} />
        {voted ? (
          <div className="ct-voted">
            {head(voted, 64)}
            <p className="pt-lead">{tx('vote.youVoted', { name: name(voted) })}</p>
          </div>
        ) : (
          <>
            <div className="ct-tiles ct-tiles--vote" data-count={others.length}>
              {others.map(p => (
                <button type="button" key={p.username} className={`ct-tile${ballot === p.username ? ' is-picked' : ''}`}
                        aria-pressed={ballot === p.username} onClick={() => setBallot(p.username)}>
                  <span className="ct-tile__art">{head(p.username, 44)}</span>
                  <span className="ct-tile__name">{p.display_name}</span>
                  <span className="ct-tile__mark">{ballot === p.username && <Check size={13} strokeWidth={2.4} />}</span>
                </button>
              ))}
            </div>
            <button type="button" className="pt-btn pt-btn--primary pt-btn--big" disabled={!ballot || busy} onClick={castVote}>
              {ballot ? tx('vote.confirm', { name: name(ballot) }) : tx('vote.choose')}
            </button>
          </>
        )}
        <p className="pt-count">{tx('vote.progress', { n: room.votes_in ?? 0, total: players.length })}</p>
      </div>
    )
  } else if (phaseName === 'result' && result) {
    const won = iWon(result, me)
    const headline = result.winner === 'scapegoat' ? tx('result.scapegoatWin')
      : result.winner === 'sleepy' ? tx('result.sleepyWin')
      : result.total_votes === 0 ? tx('result.nobodyVoted') : tx('result.thiefWin')
    const how = result.accomplice_how === 'none'
      ? (room.config.n === 4 ? tx('result.noAccompliceFour') : tx('result.noAccomplice'))
      : tx(`result.how.${result.accomplice_how}`, { names: names(result.accomplices), count: result.accomplices.length })
    panel = (
      <div className="ct-result">
        <div className={`ct-verdict ct-verdict--${result.winner}`}>
          <p className="ct-verdict__you">{won == null ? '' : tx(won ? 'result.youWin' : 'result.youLose')}</p>
          <h2>{headline}</h2>
          <p>{tx('result.thiefWas', { name: name(result.thief), n: result.thief_hour })}</p>
        </div>

        <section className="ct-flips" aria-label={tx('result.flipped')}>
          {result.flipped.length === 0 && <p className="pt-wait">{tx('result.noFlip')}</p>}
          {result.flipped.map((u, i) => {
            const row = result.players.find(p => p.username === u)
            return (
              <div className="ct-flip" key={u} style={{ '--ct-i': i }}>
                <div className="ct-flip__inner">
                  <span className="ct-flip__back"><CheeseMark size={34} /></span>
                  <span className={`ct-flip__face ct-flip__face--${row.role}`}>
                    {head(u, 52)}
                    <b>{name(u)}</b>
                    <span className={`ct-role ct-role--${row.role}`}>{tx(`role.${row.role}Short`)}</span>
                  </span>
                </div>
                <span className="ct-flip__votes">{tx('result.votes', { n: row.votes, count: row.votes })}</span>
              </div>
            )
          })}
        </section>

        <section className="pt-block">
          <h3>{tx('result.everyone')}</h3>
          <ul className="ct-table">
            {result.players.map(row => (
              <li key={row.username}>
                {head(row.username, 36)}
                <span className="ct-table__who">
                  <b>{name(row.username)}{row.username === me ? t('games.you') : ''}</b>
                  <span>{row.vote ? tx('result.votedFor', { name: name(row.vote) }) : tx('result.abstained')}</span>
                </span>
                <span className="ct-table__dice">{row.dice.map((d, i) => <Die key={i} value={d} size={22} label={tx('dieLabel', { n: d })} />)}</span>
                <span className={`ct-role ct-role--${row.role}`}>{tx(`role.${row.role}Short`)}</span>
                <span className="ct-table__votes tnum">{tx('result.votes', { n: row.votes, count: row.votes })}</span>
              </li>
            ))}
          </ul>
          <p className="pt-fine">{how}</p>
        </section>

        <AgainButton p={p} />
      </div>
    )
  } else {
    panel = <p className="pt-wait">{tx('loading')}</p>
  }

  // Under the kitchen: the rules while people gather, who is who during a
  // round, and the night told hour by hour once it is over.
  let aside
  if (!room || room.status !== 'playing' || !room.in_room) {
    aside = <HowTo p={p} steps={room?.settings.advanced ? 6 : 5} />
  } else if (phaseName === 'result' && result) {
    aside = (
      <section className="pt-block">
        <h3>{tx('result.lastNight')}</h3>
        <ol className="ct-nightlog">
          {result.night.map(h => (
            <li key={h.hour} className={h.cheese_taken ? 'is-theft' : ''}>
              <span className="ct-nightlog__hour tnum">{tx('scene.hour', { n: h.hour })}</span>
              <span className="ct-nightlog__who">
                {h.awake.length === 0 ? <i>{tx('result.nobodyUp')}</i>
                  : h.awake.map(u => <span className="ct-nightlog__mouse" key={u}>{head(u, 24)}{name(u)}</span>)}
              </span>
              <span className="ct-nightlog__what">
                {h.cheese_taken && <span><CheeseMark size={15} /> {tx('result.took', { name: name(result.thief) })}</span>}
                {h.peek && <span>{tx('result.peeked', { by: name(h.peek.by), name: name(h.peek.target), n: h.peek.die })}</span>}
              </span>
            </li>
          ))}
        </ol>
      </section>
    )
  } else {
    aside = (
      <section className="ct-legend">
        <h2>{tx('legend')}</h2>
        <ul>
          {players.map(p => <li key={p.username}>{head(p.username, 28)}{p.display_name}{p.username === me ? t('games.you') : ''}</li>)}
        </ul>
      </section>
    )
  }

  return (
    <PartyPage p={p} className="ct" data-time={scene.time} aside={aside}
      scene={(
        <>
          <KitchenScene time={scene.time} hour={scene.hour} cheese={scene.cheese} mice={mice}
                        thiefAt={result ? players.findIndex(x => x.username === result.thief) : -1} />
          <span className="ct-stage__when">{sceneLabel}</span>
          {room && isHost && (
            <button type="button" className="ct-stage__sound" onClick={toggleMute} aria-pressed={!muted}
                    aria-label={tx(muted ? 'soundOn' : 'soundOff')} title={tx(muted ? 'soundOn' : 'soundOff')}>
              {muted ? <VolumeX size={18} strokeWidth={1.75} /> : <Volume2 size={18} strokeWidth={1.75} />}
            </button>
          )}
        </>
      )}
      panel={(
        <>
          {isHost && live && !muted && !soundOn && (
            <button type="button" className="pt-chip pt-chip--warn" onClick={() => setSoundOn(sound.unlock())}>
              <Volume2 size={15} strokeWidth={1.75} /> {tx('soundResume')}
            </button>
          )}
          {panel}
        </>
      )} />
  )
}
