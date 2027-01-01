import { useCallback, useEffect, useRef, useState } from 'react'
import { useSearchParams } from 'react-router-dom'
import { api } from '../api'
import { useAuth } from '../App'
import { useI18n } from '../i18n'
import { betterSample, cleanCode, clockSample, phaseProgress, secondsLeft } from './partyRoom'

/**
 * One phone at a party game's table: asks the server for the room on a timer,
 * keeps to the server's clock, and sends taps. It never works out a card, a
 * role or a phase.
 *
 *   usePartyRoom({ game, copy, done, pollMs })
 *     game    the card key in nav.js, also the address: /fun/<game>, /api/<game>
 *     copy    the game's text under games.*; what it does not say itself is
 *             looked up in games.party
 *     done    the phase that shows the final result
 *     pollMs  phase name -> how often to ask
 */
export default function usePartyRoom({ game, copy, done, pollMs }) {
  const { user } = useAuth()
  const { t } = useI18n()
  const me = user?.username
  const [params, setParams] = useSearchParams()
  const [room, setRoom] = useState(null)
  const [code, setCode] = useState('')
  const [busy, setBusy] = useState(false)
  const [toast, setToast] = useState(null)
  const [now, setNow] = useState(() => Date.now())
  const [awake, setAwake] = useState(null)          // screen wake lock: true / false / null (not asked)
  const [kicking, setKicking] = useState(null)
  const sample = useRef(null)
  const asked = useRef('')
  const inside = useRef(null)                       // the room on screen, for answers that come back late
  const asks = useRef(0)                            // every question and every answered tap takes the next number
  const shown = useRef(0)                           // the number on screen: an answer with a lower one is old news
  const rooms = `/api/${game}/rooms`

  const tx = useCallback((key, vars) => {
    const own = `games.${copy}.${key}`
    const text = t(own, vars)
    return text === own ? t(`games.party.${key}`, vars) : text
  }, [t, copy])
  const fail = useCallback((d, fallback) => {
    const text = d?.code ? tx(`err.${d.code}`) : null
    setToast(text && !text.startsWith('games.') ? text : (d?.error || tx(fallback)))
  }, [tx])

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
    const sentAt = Date.now(), ask = ++asks.current
    const d = await api.get(`${rooms}/${roomCode}`)
    if (inside.current !== roomCode || ask < shown.current) return
    shown.current = ask
    if (d.ok && d.room.in_room) return accept(d.room, sentAt)
    if (d.ok) setToast(tx('notInRoom'))                // the host sent this player out
    if (d.ok || d.status === 404) { setRoom(null); setParams({}, { replace: true }) }
  }, [rooms, accept, setParams, tx])

  const roomCode = room?.code
  inside.current = roomCode
  const phase = room?.phase
  const phaseName = phase?.name || 'lobby'
  const offset = sample.current?.offset || 0
  const every = pollMs(phaseName)

  // Ask on a timer; faster while the clock is doing the talking.
  useEffect(() => {
    if (!roomCode) return
    const id = setInterval(() => sync(roomCode), every)
    return () => clearInterval(id)
  }, [roomCode, every, sync])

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
      const d = await api.post(`${rooms}/${wanted}/join`, {})
      if (dead) return
      if (d.ok) accept(d.room, sentAt)
      else { fail(d, 'joinFailed'); setParams({}, { replace: true }) }
    })()
    return () => { dead = true }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [wanted])

  const post = async (path, body, fallback = 'tapFailed') => {
    const sentAt = Date.now()
    const d = await api.post(`${rooms}/${roomCode}/${path}`, body || {})
    if (!d.ok) { fail(d, fallback); return null }
    shown.current = ++asks.current
    if (d.room && inside.current === roomCode) accept(d.room, sentAt)
    return d
  }
  const send = async (path, body, fallback) => {
    setBusy(true)
    const d = await post(path, body, fallback)
    setBusy(false)
    return d
  }
  const enter = async (path, fallback) => {
    setBusy(true)
    const sentAt = Date.now()
    const d = await api.post(rooms + path, {})
    setBusy(false)
    if (!d.ok) return fail(d, fallback)
    accept(d.room, sentAt)
    setParams({ room: d.room.code }, { replace: true })
  }
  const create = () => enter('', 'createFailed')
  const join = () => (cleanCode(code) ? enter(`/${cleanCode(code)}/join`, 'joinFailed') : setToast(tx('needCode')))
  const leave = async () => {
    setRoom(null); setCode(''); setParams({}, { replace: true })
    await api.post(`${rooms}/${roomCode}/leave`, {})   // a game that keeps the seat until its round is over says no
  }
  const kick = async () => {
    await send('kick', { target: kicking.username })
    setKicking(null)
  }

  // ── keep the screen on while a round runs ──
  const live = room?.status === 'playing' && phaseName !== done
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

  return {
    game, route: `/fun/${game}`, me, room, roomCode, phase, phaseName, offset, now, live, awake, tx, fail,
    players: room?.players || [],
    isHost: Boolean(room) && room.host === me,
    left: secondsLeft(phase?.ends_at, offset, now),
    progress: phaseProgress(phase, offset, now),
    code, setCode, busy, toast, setToast, kicking, setKicking,
    create, join, leave, post, send, kick,
  }
}
