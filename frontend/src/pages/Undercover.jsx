import React, { useState, useEffect, useCallback } from 'react'
import { api } from '../api'
import { useAuth } from '../App'
import { useI18n } from '../i18n'

/* Who is the Undercover — v1: a room, a deal, a reveal.
   Everyone joins, the host starts, each person flips their own card.
   Voting and elimination are deliberately not here yet.
   Copy lives under games.undercover.*; the room code, player names and the
   secret words come from the server. */

export default function Undercover() {
  const { user } = useAuth()
  const { t } = useI18n()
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

  const load = useCallback(async (roomCode) => {
    const d = await api.get(`/api/undercover/rooms/${roomCode}`)
    if (d.ok) setRoom(d.room)
    else setRoom(null)
  }, [])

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
    setRoom(d.room); setFlipped(false)
  }

  const join = async () => {
    const c = code.trim().toUpperCase()
    if (!c) return flash(t('games.undercover.needCode'))
    setLoading(true)
    const d = await api.post(`/api/undercover/rooms/${c}/join`, {})
    setLoading(false)
    if (!d.ok) return flash(d.error || t('games.undercover.joinFailed'))
    setRoom(d.room); setFlipped(false)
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
    setRoom(null); setCode(''); setFlipped(false)
  }

  if (!room) {
    return (
      <div className="uc-page">
        <header className="uc-head">
          <div className="uc-kicker">{t('games.undercover.kicker')}</div>
          <h1 className="uc-title">{t('games.undercover.title')}</h1>
        </header>
        <div className="uc-lobby">
          <div className="uc-lobby__card">
            <h3>{t('games.undercover.createTitle')}</h3>
            <p>{t('games.undercover.createHint')}</p>
            <button className="uc-btn uc-btn--primary" onClick={create} disabled={loading}>
              {t('games.undercover.createBtn')}
            </button>
          </div>
          <div className="uc-lobby__card">
            <h3>{t('games.undercover.joinTitle')}</h3>
            <p>{t('games.undercover.joinHint')}</p>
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
    <div className="uc-page">
      <header className="uc-head">
        <button className="uc-back" onClick={leave}>{`← ${t('games.undercover.leaveRoom')}`}</button>
        <div className="uc-kicker">{t('games.undercover.kicker')}</div>
        <h1 className="uc-title">{t('games.undercover.title')}</h1>
        <div className="uc-code">
          {t('games.undercover.roomCode')} <strong>{room.code}</strong>
          <button className="uc-mini" onClick={() => navigator.clipboard?.writeText(room.code).then(() => flash(t('games.undercover.copied')))}>
            {t('games.undercover.copy')}
          </button>
        </div>
      </header>

      {room.status === 'waiting' && (
        <>
          <div className="uc-players">
            {room.players.map(p => (
              <div className="uc-player" key={p.username}>
                <span className="uc-player__dot" />
                <span>{p.display_name}{p.username === user?.username ? t('games.you') : ''}</span>
                {p.is_host && <span className="uc-tag">{t('games.undercover.hostTag')}</span>}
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
