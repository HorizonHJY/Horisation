import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { useSearchParams } from 'react-router-dom'
import { Check, Copy, Crown, Dices, Eye, LogOut, Minus, Moon, Plus, Share2, Volume2, VolumeX } from 'lucide-react'
import { PageHead } from '../components/PageShell'
import { ConfirmDialog } from '../components/Modal'
import KitchenScene from '../components/cheese/KitchenScene'
import { ACCESSORIES, CheeseMark, Die, MouseHead } from '../components/cheese/MouseArt'
import { api } from '../api'
import { useAuth } from '../App'
import AddFriendButton from '../components/AddFriendButton'
import InviteFriends from '../components/InviteFriends'
import ShareButton from '../components/ShareButton'
import { useI18n } from '../i18n'
import {
  SETTING_KEYS, betterSample, cleanCode, clockSample, cueFor, fmtClock, fmtSetting, iWon, lookOf, nameOf, phaseProgress,
  pollMs, sceneFor, secondsLeft, sharePath, stepAt, stepValue, tapKey,
} from '../lib/cheeseThief'
import * as sound from '../lib/cheeseSound'
import './CheeseThief.css'

/* Cheese Thief — 4 to 8 people at one table, a phone each.

   The server owns the round: the deal, the clock and what each player may
   know right now (ct_db.state). This page asks for that state on a timer,
   draws it, and sends taps. It never works out a role, a die or a phase.

   The night is led by a voice: the host's phone calls each hour ("three
   o'clock mice, open your eyes … close your eyes"). People asleep keep their
   eyes shut and touch nothing. The table can still see every screen, so
   asleep or awake the board is the same tiles in the same places on the same
   background; the two differ only in small marks and two small lines of text.

   Copy: games.cheeseThief.*; names and the room code come from the server. */

const K = 'games.cheeseThief.'
const EMPTY_TAP = { key: '', targets: [], sent: false, peek: null }
const DEMO_MICE = [0, 1, 2, 3, 4].map(i => ({ key: `demo${i}`, coat: i, accessory: i, no: i + 1, awake: false }))

/** A player's mouse, wearing its seat number. */
function NumberedHead({ player, ...rest }) {
  const { coat, accessory } = lookOf(player?.look)
  return (
    <span className="ct-numbered">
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

function PhaseBar({ title, left, progress, quiet = false }) {
  return (
    <div className={`ct-bar${quiet ? ' ct-bar--quiet' : ''}`}>
      <div className="ct-bar__row">
        <h2 className="ct-bar__title">{title}</h2>
        {left != null && <span className="ct-bar__time tnum" aria-live="off">{left}</span>}
      </div>
      <div className="ct-bar__track" aria-hidden="true"><span style={{ transform: `scaleX(${1 - progress})` }} /></div>
    </div>
  )
}

export default function CheeseThief() {
  const { user } = useAuth()
  const { t, lang } = useI18n()
  const me = user?.username
  const [params, setParams] = useSearchParams()
  const [room, setRoom] = useState(null)
  const [code, setCode] = useState('')
  const [busy, setBusy] = useState(false)
  const [toast, setToast] = useState(null)
  const [now, setNow] = useState(() => Date.now())
  const [tap, setTap] = useState(EMPTY_TAP)
  const [ballot, setBallot] = useState(null)
  const [muted, setMuted] = useState(() => sound.isMuted())
  const [soundOn, setSoundOn] = useState(() => sound.isUnlocked())
  const [awake, setAwake] = useState(null)          // screen wake lock: true / false / null (not asked)
  const sample = useRef(null)
  const asked = useRef('')
  const spoken = useRef('')
  const inside = useRef(null)                       // the room on screen, for answers that come back late
  const [kicking, setKicking] = useState(null)

  const tx = useCallback((key, vars) => t(K + key, vars), [t])
  const fail = useCallback((d, fallback) => {
    const key = d?.code ? `${K}err.${d.code}` : null
    const text = key ? t(key) : null
    setToast(text && text !== key ? text : (d?.error || tx(fallback)))
  }, [t, tx])

  useEffect(() => {
    if (!toast) return
    const id = setTimeout(() => setToast(null), 2800)
    return () => clearTimeout(id)
  }, [toast])

  const accept = useCallback((next, sentAt) => {
    if (next?.now && sentAt) {
      sample.current = betterSample(sample.current, clockSample(next.now, sentAt, Date.now()), Date.now())
    }
    setRoom(next)
  }, [])

  const sync = useCallback(async (roomCode) => {
    const sentAt = Date.now()
    const d = await api.get(`/api/cheese-thief/rooms/${roomCode}`)
    if (inside.current !== roomCode) return
    if (d.ok && d.room.in_room) return accept(d.room, sentAt)
    if (d.ok) setToast(tx('notInRoom'))                // the host sent this player out
    if (d.ok || d.status === 404) { setRoom(null); setParams({}, { replace: true }) }
  }, [accept, setParams, tx])

  const roomCode = room?.code
  inside.current = roomCode
  const phase = room?.phase
  const phaseName = phase?.name || 'lobby'
  const offset = sample.current?.offset || 0

  // Ask on a timer; faster while the clock is doing the talking.
  useEffect(() => {
    if (!roomCode) return
    const id = setInterval(() => sync(roomCode), pollMs(phaseName))
    return () => clearInterval(id)
  }, [roomCode, phaseName, sync])

  // A local tick for the countdown, and one extra fetch the moment a phase ends.
  useEffect(() => {
    if (!roomCode || room?.status !== 'playing') return
    const id = setInterval(() => setNow(Date.now()), 250)
    return () => clearInterval(id)
  }, [roomCode, room?.status])
  useEffect(() => {
    if (!roomCode || phase?.ends_at == null) return
    const mark = `${roomCode}:${room.round}:${phase.ends_at}`
    if ((now + offset) / 1000 >= phase.ends_at && asked.current !== mark) {
      asked.current = mark
      sync(roomCode)
    }
  }, [now, offset, roomCode, room?.round, phase?.ends_at, sync])

  // A link with ?room= seats you (or brings you back to your seat).
  const wanted = cleanCode(params.get('room'))
  useEffect(() => {
    if (!wanted || roomCode === wanted) return
    let dead = false
    ;(async () => {
      const sentAt = Date.now()
      const d = await api.post(`/api/cheese-thief/rooms/${wanted}/join`, {})
      if (dead) return
      if (d.ok) accept(d.room, sentAt)
      else { fail(d, 'joinFailed'); setParams({}, { replace: true }) }
    })()
    return () => { dead = true }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [wanted])

  const enter = (next, sentAt) => {
    accept(next, sentAt)
    setParams({ room: next.code }, { replace: true })
  }

  const post = async (path, body, fallback) => {
    const sentAt = Date.now()
    const d = await api.post(`/api/cheese-thief/rooms/${roomCode}/${path}`, body || {})
    if (!d.ok) { fail(d, fallback); return null }
    if (d.room && inside.current === roomCode) accept(d.room, sentAt)
    return d
  }

  const create = async () => {
    setBusy(true)
    const sentAt = Date.now()
    const d = await api.post('/api/cheese-thief/rooms', {})
    setBusy(false)
    if (!d.ok) return fail(d, 'createFailed')
    enter(d.room, sentAt)
  }
  const join = async () => {
    const c = cleanCode(code)
    if (!c) return setToast(tx('needCode'))
    setBusy(true)
    const sentAt = Date.now()
    const d = await api.post(`/api/cheese-thief/rooms/${c}/join`, {})
    setBusy(false)
    if (!d.ok) return fail(d, 'joinFailed')
    enter(d.room, sentAt)
  }
  const leave = async () => {
    setRoom(null); setCode(''); setParams({}, { replace: true })
    if (room?.status === 'lobby') await api.post(`/api/cheese-thief/rooms/${roomCode}/leave`, {})
  }
  const start = async () => {
    setSoundOn(sound.unlock())                       // inside the tap, or the browser stays silent
    setBusy(true)
    await post('start', {}, 'startFailed')
    setBusy(false)
  }
  const send = async (path, body) => {
    setBusy(true)
    await post(path, body, 'tapFailed')
    setBusy(false)
  }
  const kick = async () => {
    await send('kick', { target: kicking.username })
    setKicking(null)
  }
  const copyCode = () => navigator.clipboard?.writeText(room.code).then(() => setToast(tx('codeCopied')), () => setToast(tx('copyFailed')))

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
  const pickTap = async (target) => {
    if (!taps || cur.sent || cur.targets.includes(target) || mine?.picked) return
    if (!mine.candidates.includes(target)) return setToast(tx('pick.onlyMarked'))
    const targets = [...cur.targets, target]
    const full = targets.length >= taps
    setTap({ key, targets, sent: full, peek: null })
    if (!full) return
    const d = await api.post(`/api/cheese-thief/rooms/${roomCode}/pick`, { targets })
    if (!d.ok) { setTap(EMPTY_TAP); fail(d, 'tapFailed') }
  }
  const castVote = async () => {
    if (!ballot) return
    setBusy(true)
    await post('vote', { target: ballot }, 'voteFailed')
    setBusy(false)
  }
  useEffect(() => { setBallot(null) }, [room?.round, phaseName])

  // ── the host's phone leads the night ──
  const isHost = room?.host === me
  const step = stepAt(phase, offset, now)
  const cue = room?.status === 'playing' ? cueFor(phase, step) : null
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

  // ── keep the screen on while a round runs ──
  const live = room?.status === 'playing' && phaseName !== 'result'
  useEffect(() => {
    if (!live) return
    if (!('wakeLock' in navigator)) { setAwake(false); return }
    let lock = null, dead = false
    const hold = async () => {
      try {
        lock = await navigator.wakeLock.request('screen')
        if (dead) lock.release().catch(() => {})
        else setAwake(true)
      } catch { if (!dead) setAwake(false) }
    }
    const again = () => { if (document.visibilityState === 'visible') hold() }
    hold()
    document.addEventListener('visibilitychange', again)
    return () => { dead = true; document.removeEventListener('visibilitychange', again); lock?.release().catch(() => {}) }
  }, [live])

  // ── derived ──
  const players = room?.players || []
  const others = useMemo(() => players.filter(p => p.username !== me), [players, me])
  const name = (u) => nameOf(players, u)
  const names = (list) => (list || []).map(name).join(tx('sep'))
  const scene = sceneFor(room?.status === 'playing' ? phase : null)
  const left = secondsLeft(phase?.ends_at, offset, now)
  const progress = phaseProgress(phase, offset, now)
  const result = room?.result
  const mice = room
    ? players.map(p => ({ key: p.username, ...lookOf(p.look), no: p.seat, awake: scene.awake }))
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
        {role !== 'sleepy' && <CheeseMark size={22} className="ct-face__loot" />}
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
  const board = ({ asleep = false, line1, line2, marks = {}, picked = [], locked, onTap, foot }) => (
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
    if (!m.choose && !m.witnesses) {
      return board({ asleep: true, line1: tx('pick.eyesShut'), line2: tx('pick.thiefOnly'), foot: tx('night.noTap') })
    }
    const picked = m.picked || cur.targets
    const locked = Boolean(m.picked) || cur.sent
    const marks = {}
    if (!m.choose) {
      m.witnesses.forEach(u => { marks[u] = <CheeseMark size={15} /> })
      const line1 = m.witnesses.length ? tx('pick.oneWitness', { name: name(m.witnesses[0]) }) : tx('pick.noWitness')
      return board({ line1, line2: tx('pick.nothingToDo'), marks, foot: tx('night.noTap') })
    }
    if (room.config.n === 5) m.candidates.forEach(u => { marks[u] = <CheeseMark size={15} /> })
    const foot = locked ? tx('pick.done') : tx('pick.tapN', { n: taps - picked.length, count: taps - picked.length })
    return board({ line1: tx('pick.youChoose', { n: m.choose, count: m.choose }),
                   line2: room.config.n === 5 ? tx('pick.amongWitnesses') : tx('pick.anyone'),
                   marks, picked, locked, onTap: pickTap, foot })
  }

  // ── panels ──
  let panel = null

  if (!room) {
    panel = (
      <div className="ct-entry">
        <div className="ct-entry__cards">
          <section className="ct-card">
            <h2>{tx('createTitle')}</h2>
            <button type="button" className="ct-btn ct-btn--primary" onClick={create} disabled={busy}>{tx('createBtn')}</button>
          </section>
          <section className="ct-card">
            <h2>{tx('joinTitle')}</h2>
            <div className="ct-joinrow">
              <input className="ct-input" value={code} maxLength={8} inputMode="text" autoCapitalize="characters"
                     autoComplete="off" spellCheck={false} aria-label={tx('roomCode')}
                     onChange={e => setCode(cleanCode(e.target.value))}
                     onKeyDown={e => { if (e.key === 'Enter' && code) join() }}
                     placeholder={tx('joinPlaceholder')} />
              <button type="button" className="ct-btn" onClick={join} disabled={busy || !code}>{tx('joinBtn')}</button>
            </div>
          </section>
        </div>
        <section className="ct-pace">
          <h2>{tx('pace.title')}</h2>
          <ol>
            {[1, 2, 3, 4, 5].map(i => (
              <li key={i}><span className="ct-pace__dot" /><span>{tx(`pace.r${i}`)}</span><b>{tx(`pace.t${i}`)}</b></li>
            ))}
          </ol>
        </section>
      </div>
    )
  } else if (room.status !== 'playing' || !room.in_room) {
    const n = players.length
    const enough = n >= room.min_players
    const limits = room.limits || {}
    panel = (
      <div className="ct-lobby">
        <div className="ct-code">
          <span className="ct-code__label">{tx('roomCode')}</span>
          <strong className="ct-code__value">{room.code}</strong>
          <div className="ct-code__actions">
            {room.in_room && <InviteFriends className="ct-chip" game="cheese-thief" room={room.code} seats={room.max_players} people={players.map(p => p.username)} />}
            <ShareButton className="ct-chip" path={sharePath(room.code)} name={t('nav.cheeseThief')}
              icon={<Share2 size={15} strokeWidth={1.75} />} />
            <button type="button" className="ct-chip" onClick={copyCode}>
              <Copy size={15} strokeWidth={1.75} /> {tx('copyCode')}
            </button>
          </div>
        </div>
        <ul className="ct-roster">
          {Array.from({ length: room.max_players }, (_, i) => i + 1).map(seat => {
            const p = players.find(x => x.seat === seat)
            return p ? (
              <li className="ct-seat" key={p.username}>
                {head(p.username, 44)}
                <span className="ct-seat__name">{p.display_name}{p.username === me ? t('games.you') : ''}</span>
                <span className="ct-seat__row">
                  {p.is_host && <span className="ct-tag"><Crown size={12} strokeWidth={2} /> {tx('hostTag')}</span>}
                  <AddFriendButton quiet className="ct-add" username={p.username} name={p.display_name} compact={isHost || p.is_host} showToast={setToast} />
                  {isHost && !p.is_host && (
                    <button type="button" className="ct-seat__kick" disabled={busy} aria-label={tx('kickName', { name: p.display_name })}
                            onClick={() => setKicking(p)}>{tx('kick')}</button>
                  )}
                </span>
              </li>
            ) : (
              <li key={`empty${seat}`}>
                <button type="button" className="ct-seat ct-seat--empty" disabled={busy || !room.in_room}
                        onClick={() => send('seat', { seat })}>
                  <b className="ct-seat__hole tnum">{seat}</b>
                  <span className="ct-seat__name">{tx('takeSeat')}</span>
                </button>
              </li>
            )
          })}
        </ul>
        <div className="ct-roster__foot">
          <p className="ct-count">{tx('seated', { n, max: room.max_players })}</p>
          {room.in_room && (
            <button type="button" className="ct-chip" disabled={busy} onClick={() => send('look')}>
              <Dices size={15} strokeWidth={1.75} /> {tx('newLook')}
            </button>
          )}
        </div>
        <section className="ct-pacebox" aria-label={tx('settings.title')}>
          <h2>{tx('settings.title')}</h2>
          {SETTING_KEYS.filter(k => limits[k]).map(k => {
            const value = room.settings[k]
            const label = tx(`settings.${k}`)
            const shown = fmtSetting(k, value)
            return (
              <div className="ct-field" key={k}>
                <span className="ct-field__label">{label}</span>
                {isHost ? (
                  <span className="ct-step">
                    <button type="button" aria-label={tx('settings.less', { name: label })} disabled={busy || stepValue(limits[k], value, -1) == null}
                            onClick={() => send('settings', { [k]: stepValue(limits[k], value, -1) })}><Minus size={16} strokeWidth={2} /></button>
                    <output className="tnum" aria-live="polite">{tx(`settings.${shown.unit}`, { n: shown.n })}</output>
                    <button type="button" aria-label={tx('settings.more', { name: label })} disabled={busy || stepValue(limits[k], value, 1) == null}
                            onClick={() => send('settings', { [k]: stepValue(limits[k], value, 1) })}><Plus size={16} strokeWidth={2} /></button>
                  </span>
                ) : (
                  <b className="ct-field__value tnum">{tx(`settings.${shown.unit}`, { n: shown.n })}</b>
                )}
              </div>
            )
          })}
          <p className="ct-fine">{tx(isHost ? 'settings.hostNote' : 'settings.guestNote')}</p>
        </section>
        {isHost ? (
          <div className="ct-hostbox">
            <button type="button" className="ct-btn ct-btn--primary ct-btn--big" disabled={!enough || busy}
                    onClick={start}>
              {enough ? tx('start', { n }) : tx('needMore', { n: room.min_players - n, count: room.min_players - n })}
            </button>
            <p className="ct-fine">{muted ? tx('soundOffNote') : tx('soundNote')}</p>
          </div>
        ) : (
          <p className="ct-wait">{room.status === 'playing' ? tx('err.GAME_STARTED') : tx('waitingHost')}</p>
        )}
        {!('wakeLock' in navigator) && <p className="ct-fine">{tx('noWakeLock')}</p>}
      </div>
    )
  } else if (phaseName === 'prep') {
    panel = (
      <div className="ct-prep">
        <PhaseBar title={tx('prep.title')} left={left} progress={progress} />
        <p className="ct-prep__n tnum">{left}</p>
        <p className="ct-lead">{tx('prep.body')}</p>
        {awake === false && <p className="ct-fine">{tx('noWakeLock')}</p>}
      </div>
    )
  } else if (phaseName === 'dusk' || phaseName === 'dawn') {
    panel = (
      <div className="ct-prep">
        <PhaseBar title={tx(`${phaseName}.title`)} left={left} progress={progress} />
        <p className="ct-cue ct-cue--big" aria-live="polite">{tx(`say.${phaseName}`)}</p>
        <p className="ct-lead">{tx(`${phaseName}.body`)}</p>
      </div>
    )
  } else if (phaseName === 'role' || phaseName === 'recheck') {
    panel = (
      <div className="ct-look">
        <PhaseBar title={tx(`${phaseName}.title`)} left={left} progress={progress} />
        <HoldCard label={tx('hold.label')} hint={tx('hold.hint')}>
          {mine && roleFace({ role: mine.role, dice: mine.dice, know: phaseName === 'recheck' ? mine.know : null })}
        </HoldCard>
        <p className="ct-lead">{tx(`${phaseName}.body`)}</p>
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
        <p className="ct-lead">{tx('discuss.body')}</p>
        <HoldCard compact label={tx('hold.memo')} hint={tx('hold.hint')}>
          {mine?.memo && memoFace(mine.memo)}
        </HoldCard>
        {isHost ? (
          <div className="ct-talk__host">
            <button type="button" className="ct-btn" disabled={busy || room.extend.used >= room.extend.max}
                    onClick={async () => { setBusy(true); await post('extend', { seen: room.extend.used }, 'tapFailed'); setBusy(false) }}>
              <Plus size={16} strokeWidth={2} /> {tx('discuss.addMinute')}
            </button>
            <button type="button" className="ct-btn ct-btn--primary" onClick={() => post('vote-now', {}, 'tapFailed')}>{tx('discuss.voteNow')}</button>
          </div>
        ) : <p className="ct-wait">{tx('discuss.hostCanVote')}</p>}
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
            <p className="ct-lead">{tx('vote.youVoted', { name: name(voted) })}</p>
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
            <button type="button" className="ct-btn ct-btn--primary ct-btn--big" disabled={!ballot || busy} onClick={castVote}>
              {ballot ? tx('vote.confirm', { name: name(ballot) }) : tx('vote.choose')}
            </button>
          </>
        )}
        <p className="ct-count">{tx('vote.progress', { n: room.votes_in ?? 0, total: players.length })}</p>
      </div>
    )
  } else if (phaseName === 'result' && result) {
    const won = iWon(result, me)
    const headline = result.winner === 'sleepy' ? tx('result.sleepyWin')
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
          {result.flipped.length === 0 && <p className="ct-wait">{tx('result.noFlip')}</p>}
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

        <section className="ct-block">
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
          <p className="ct-fine">{how}</p>
        </section>

        {isHost
          ? <button type="button" className="ct-btn ct-btn--primary ct-btn--big" onClick={() => post('again', {}, 'tapFailed')}>{tx('result.again')}</button>
          : <p className="ct-wait">{tx('result.waitHost')}</p>}
      </div>
    )
  } else {
    panel = <p className="ct-wait">{tx('loading')}</p>
  }

  // Under the kitchen: the rules while people gather, who is who during a
  // round, and the night told hour by hour once it is over.
  let aside
  if (!room || room.status !== 'playing' || !room.in_room) {
    aside = (
      <section className="ct-how">
        <h2>{tx('how.title')}</h2>
        <ol>
          {[1, 2, 3, 4, 5].map(i => <li key={i}><span className="ct-how__n">{i}</span><span>{tx(`how.s${i}`)}</span></li>)}
        </ol>
      </section>
    )
  } else if (phaseName === 'result' && result) {
    aside = (
      <section className="ct-block">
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

  const stageMode = !room ? 'entry' : room.status !== 'playing' || !room.in_room ? 'lobby' : phaseName
  // From the deal to the last vote the phone's bottom bar steps aside
  // (DOCK_OBSTACLES in GlassDock.jsx looks for this class).
  const inRound = live && room.in_room

  return (
    <div className="ct page-shell">
      <PageHead
        title={tx('title')}
        actions={room && (
          <div className="ct-headactions">
            <button type="button" className="ct-iconbtn ct-iconbtn--text" onClick={leave}>
              <LogOut size={16} strokeWidth={1.75} /> {tx(room.status === 'lobby' ? 'leaveRoom' : 'exit')}
            </button>
          </div>
        )}
      />
      <div className={`ct-stage ct-stage--${stageMode}${inRound ? ' is-round' : ''}`} data-time={scene.time}>
        <div className="ct-stage__scene">
          <KitchenScene time={scene.time} hour={scene.hour} cheese={scene.cheese} mice={mice}
                        thiefAt={result ? players.findIndex(p => p.username === result.thief) : -1} />
          <span className="ct-stage__when">{sceneLabel}</span>
          {room && isHost && (
            <button type="button" className="ct-stage__sound" onClick={toggleMute} aria-pressed={!muted}
                    aria-label={tx(muted ? 'soundOn' : 'soundOff')} title={tx(muted ? 'soundOn' : 'soundOff')}>
              {muted ? <VolumeX size={18} strokeWidth={1.75} /> : <Volume2 size={18} strokeWidth={1.75} />}
            </button>
          )}
        </div>
        <div className="ct-stage__panel">
          {isHost && live && !muted && !soundOn && (
            <button type="button" className="ct-chip ct-chip--warn" onClick={() => setSoundOn(sound.unlock())}>
              <Volume2 size={15} strokeWidth={1.75} /> {tx('soundResume')}
            </button>
          )}
          {panel}
        </div>
        <div className="ct-stage__aside">{aside}</div>
      </div>
      {kicking && (
        <ConfirmDialog title={tx('kickTitle')} itemName={kicking.display_name} confirmLabel={tx('kick')} busy={busy}
                       onConfirm={kick} onClose={() => setKicking(null)} />
      )}
      {toast && <div className="ct-toast" role="status">{toast}</div>}
    </div>
  )
}
