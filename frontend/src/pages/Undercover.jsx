import React, { useState, useEffect, useCallback, useRef } from 'react'
import { useSearchParams } from 'react-router-dom'
import AddFriendButton from '../components/AddFriendButton'
import InviteFriends from '../components/InviteFriends'
import { PageHead } from '../components/PageShell'
import { api } from '../api'
import { useAuth } from '../App'
import { errText, useI18n } from '../i18n'

/* Who is the Undercover — v1: a room, a deal, a reveal.
   Everyone joins, the host starts, each person flips their own card.
   Voting and elimination are deliberately not here yet.
   Copy lives under games.undercover.*; the room code, player names and the
   secret words come from the server. */

export default function Undercover() {
  const { user } = useAuth()
  const { t } = useI18n()
  const [params, setParams]   = useSearchParams()
  const [room, setRoom]       = useState(null)
  const [code, setCode]       = useState('')
  const [loading, setLoading] = useState(false)
  const [toast, setToast]     = useState(null)
  const [flipped, setFlipped] = useState(false)

  const flash = (text) => setToast(text)

  useEffect(() => {
    if (!toast) return
    const id = setTimeout(() => setToast(null), 2600)
    return () => clearTimeout(id)
  }, [toast])

  // An answer that arrives after leaving the page must not navigate back to it.
  const mounted = useRef(true)
  useEffect(() => { mounted.current = true; return () => { mounted.current = false } }, [])
  const setUrl = useCallback((next) => { if (mounted.current) setParams(next, { replace: true }) }, [setParams])

  const load = useCallback(async (roomCode) => {
    const d = await api.get(`/api/undercover/rooms/${roomCode}`)
    if (d.ok) setRoom(d.room)
    else if (d.status === 404) { setRoom(null); setUrl({}) }
  }, [setUrl])

  const enter = (next) => {
    setRoom(next); setFlipped(false)
    setUrl({ room: next.code })
  }

  // ?room= comes from an invite, or from a refresh: take the seat, or come back to it.
  const wanted = params.get('room')
  useEffect(() => {
    if (!wanted || room?.code === wanted) return
    let live = true
    api.post(`/api/undercover/rooms/${encodeURIComponent(wanted)}/join`, {}).then(d => {
      if (!live) return
      if (d.ok) enter(d.room)
      else {
        flash(errText(d, t, 'games.undercover.joinFailed'))
        if (d.code) setUrl({})                  // refused by the room, not a dropped connection
      }
    })
    return () => { live = false }
  }, [wanted]) // eslint-disable-line react-hooks/exhaustive-deps

  // Poll while in a room; the roster and the phase change on other people's
  // actions, and v1 has no socket channel for this.
  useEffect(() => {
    if (!room?.code) return
    const id = setInterval(() => load(room.code), 3000)
    return () => clearInterval(id)
  }, [room?.code, load])

  const create = async () => {
    setLoading(true)
    const d = await api.post('/api/undercover/rooms', {})
    setLoading(false)
    if (!d.ok) return flash(d.error || t('games.undercover.createFailed'))
    enter(d.room)
  }

  const join = async () => {
    const c = code.trim().toUpperCase()
    if (!c) return flash(t('games.undercover.needCode'))
    setLoading(true)
    const d = await api.post(`/api/undercover/rooms/${c}/join`, {})
    setLoading(false)
    if (!d.ok) return flash(errText(d, t, 'games.undercover.joinFailed'))
    enter(d.room)
  }

  const start = async () => {
    const d = await api.post(`/api/undercover/rooms/${room.code}/start`, {})
    if (!d.ok) return flash(d.error || t('games.undercover.startFailed'))
    setRoom(d.room); setFlipped(false)
  }

  const reveal = async () => {
    const d = await api.post(`/api/undercover/rooms/${room.code}/reveal`, {})
    if (!d.ok) return flash(d.error || t('games.undercover.revealFailed'))
    setRoom(d.room)
  }

  const leave = async () => {
    await api.post(`/api/undercover/rooms/${room.code}/leave`, {})
    setRoom(null); setCode(''); setFlipped(false); setUrl({})
  }

  if (!room) {
    return (
      <div className="uc-page page-shell page-shell--narrow">
        <PageHead title={t('games.undercover.title')} />
        <div className="uc-lobby">
          <div className="uc-lobby__card">
            <h3>{t('games.undercover.createTitle')}</h3>
            <button className="uc-btn uc-btn--primary" onClick={create} disabled={loading}>
              {t('games.undercover.createBtn')}
            </button>
          </div>
          <div className="uc-lobby__card">
            <h3>{t('games.undercover.joinTitle')}</h3>
            <input className="uc-input" value={code} maxLength={8}
                   onChange={e => setCode(e.target.value.toUpperCase())}
                   placeholder={t('games.undercover.joinPlaceholder')} />
            <button className="uc-btn" onClick={join} disabled={loading || !code.trim()}>
              {t('games.undercover.joinBtn')}
            </button>
          </div>
        </div>
        {toast && <div className="uc-toast">{toast}</div>}
      </div>
    )
  }

  const isHost = room.host === user?.username
  const enough = room.players.length >= room.min_players
  const mine = room.me

  return (
    <div className="uc-page page-shell page-shell--narrow">
      <PageHead
        title={t('games.undercover.title')}
        actions={<button className="uc-back" onClick={leave}>{`← ${t('games.undercover.leaveRoom')}`}</button>}
      />
      <div className="uc-code">
          {t('games.undercover.roomCode')} <strong>{room.code}</strong>
          <button className="uc-mini" onClick={() => navigator.clipboard?.writeText(room.code).then(() => flash(t('games.undercover.copied')))}>
            {t('games.undercover.copy')}
          </button>
          {room.status === 'waiting' && <InviteFriends className="uc-mini" game="undercover" room={room.code} seats={room.max_players} people={room.players.map(p => p.username)} />}
      </div>

      {room.status === 'waiting' && (
        <>
          <div className="uc-players">
            {room.players.map(p => (
              <div className="uc-player" key={p.username}>
                <span className="uc-player__dot" />
                <span>{p.display_name}{p.username === user?.username ? t('games.you') : ''}</span>
                {p.is_host && <span className="uc-tag">{t('games.undercover.hostTag')}</span>}
                <AddFriendButton quiet className="uc-mini" username={p.username} name={p.display_name} showToast={flash} />
              </div>
            ))}
          </div>
          <div className="uc-foot">
            {isHost
              ? <button className="uc-btn uc-btn--primary" onClick={start} disabled={!enough}>
                  {enough ? t('games.undercover.start') : t('games.undercover.needMore', { n: room.min_players - room.players.length, count: room.min_players - room.players.length })}
                </button>
              : <p className="uc-wait">{t('games.undercover.waitingHost')}</p>}
          </div>
        </>
      )}

      {room.status !== 'waiting' && (
        <>
          <div className={'uc-card' + (flipped ? ' is-flipped' : '')}>
            <button className="uc-card__inner" onClick={() => setFlipped(true)} disabled={flipped}>
              <span className="uc-card__back">
                <span className="uc-card__mark">{t('games.undercover.wordMark')}</span>
                <span>{t('games.undercover.tapToSee')}</span>
              </span>
              <span className="uc-card__front">
                <span className="uc-card__label">{t('games.undercover.yourWord')}</span>
                <span className="uc-card__word">{mine?.word || '—'}</span>
                <span className="uc-card__hint">{t('games.undercover.dontShow')}</span>
              </span>
            </button>
          </div>

          <div className="uc-players uc-players--compact">
            {room.players.map(p => (
              <span className="uc-chip" key={p.username}>
                {p.display_name}{p.username === user?.username ? t('games.you') : ''}
                <AddFriendButton quiet compact className="uc-chip__add" username={p.username} name={p.display_name} showToast={flash} />
              </span>
            ))}
          </div>

          {room.status === 'playing' && isHost && (
            <div className="uc-foot">
              <button className="uc-btn" onClick={reveal}>{t('games.undercover.reveal')}</button>
            </div>
          )}

          {room.status === 'revealed' && room.reveal && (
            <div className="uc-reveal">
              <div><span>{t('games.undercover.civilianWord')}</span><strong>{room.reveal.civilian_word}</strong></div>
              <div><span>{t('games.undercover.undercoverWord')}</span><strong>{room.reveal.undercover_word}</strong></div>
              <div><span>{t('games.undercover.undercoverPlayer')}</span><strong>{room.reveal.undercover}</strong></div>
            </div>
          )}
        </>
      )}

      {toast && <div className="uc-toast">{toast}</div>}
    </div>
  )
}
