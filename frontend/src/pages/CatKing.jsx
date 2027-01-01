import React, { useEffect, useRef, useState } from 'react'
import { Check, Moon } from 'lucide-react'
import { AgainButton, HowTo, PartyEntry, PartyLobby, PartyPage, PhaseBar } from '../components/party/PartyRoom'
import { catFace } from '../lib/catFace'
import { SETTING_KEYS, breedOf, heads, headsIn, pollMs, ranking, tableAt } from '../lib/catKing'
import { nameOf } from '../lib/partyRoom'
import usePartyRoom from '../lib/usePartyRoom'
import './CatKing.css'

/* Who's the Cat King — 2 to 10 people at one table, a phone each.

   The server deals, keeps every hand and works out where each card goes
   (Backend/Service/cat_king.py). This page shows the table as it stands on
   the server's clock and sends three taps: a card, a row, "I'm back".
   The frame, the entry and the waiting room are components/party.

   Copy: games.catKing.* over games.party.*; names come from the server. */

const COVER = '/fun/cat-king.webp'
const SLOTS = [0, 1, 2, 3, 4, 5]
const url = (src) => `url("${src}")`

/** A player: their seat's cat, wearing the seat number. */
function Face({ player }) {
  return (
    <span className="pt-numbered">
      <span className="ck-face" style={{ backgroundImage: url(catFace(breedOf(player.seat))) }} />
      <b className="tnum">{player.seat}</b>
    </span>
  )
}

/** Cat heads, as many as `n`. */
const Pips = ({ n }) => <span className="ck-pips" aria-hidden="true">{Array.from({ length: n }, (_, i) => <i key={i} />)}</span>

/** One card. `cat` is who looks over its edge: the site's own cat unless a player played it. */
function Card({ n, cat, className = '', as: Tag = 'span', ...rest }) {
  const k = heads(n)
  return (
    <Tag className={`ck-card ck-card--${k} ${className}`} {...rest}>
      <b className="tnum">{n}</b>
      <Pips n={k} />
      <i className="ck-card__cat" style={cat && { backgroundImage: url(cat) }} />
    </Tag>
  )
}

export default function CatKing() {
  const p = usePartyRoom({ game: 'cat-king', copy: 'catKing', done: 'over', pollMs })
  const { me, room, phaseName, offset, now, left, progress, players, isHost, busy, tx, send } = p
  const match = room?.match
  const [tap, setTap] = useState({ turn: '', value: null })      // the card or row lifted, not yet sent

  // A match starts: on a phone the table goes up under the top bar, so the hand and the button are in view.
  const tableRef = useRef(null)
  useEffect(() => { if (window.innerWidth < 960) tableRef.current?.closest('.pt-stage').scrollIntoView({ block: 'start' }) }, [room?.round, !match])

  const name = (u) => nameOf(players, u)
  const turn = match ? `${room.round}:${match.round}:${match.turn}:${phaseName}` : ''
  const lifted = tap.turn === turn ? tap.value : null
  const lift = (value) => setTap({ turn, value: lifted === value ? null : value })

  let scene = <img className="ck-cover" src={COVER} alt="" />
  let panel = null
  let aside = null

  if (!room) {
    panel = <PartyEntry p={p} />
    aside = <HowTo p={p} />
  } else if (!match) {
    panel = (
      <PartyLobby p={p} face={x => <Face player={x} />} onStart={() => send('start', {}, 'startFailed')}
                  settings={SETTING_KEYS.map(k => [k, n => tx(k === 'turn' ? 'settings.seconds' : 'settings.heads', { n })])} />
    )
    aside = <HowTo p={p} />
  } else {
    const clock = (now + offset) / 1000
    const { rows, taking, placed, pending } = tableAt(match, clock)
    const order = ranking(players, match.seats, pending)
    const mine = room.me
    const iTake = match.taker === me

    const table = (
      <div className="ck-table" ref={tableRef}>
        <ul className={`ck-strip${order.length > 6 ? ' ck-strip--many' : ''}`}>
          {[...order].sort((a, b) => a.seat - b.seat).map(x => (
            <li key={x.username} className={`${x.away ? 'is-away' : ''}${match.taker === x.username ? ' is-up' : ''}${x.username === me ? ' is-me' : ''}`}>
              <Face player={x} />
              {x.away ? <Moon className="ck-strip__mark" role="img" aria-label={tx('away')} size={14} strokeWidth={2.4} />
                : phaseName === 'choose' && x.picked && <Check className="ck-strip__mark" role="img" aria-label={tx('picked')} size={14} strokeWidth={3} />}
              <span className="ck-strip__name">{x.display_name}</span>
              <span className="ck-sum tnum"><i />{x.total}</span>
            </li>
          ))}
        </ul>
        {rows.map((row, r) => {
          const sum = headsIn(row)
          const Row = iTake ? 'button' : 'div'
          return (
            <Row key={r} className={`ck-row${taking.includes(r) ? ' is-taking' : ''}${iTake && lifted === r ? ' is-lifted' : ''}`}
                 {...(iTake ? { type: 'button', 'aria-pressed': lifted === r, disabled: busy, onClick: () => lift(r) } : {})}>
              {SLOTS.map(i => (row[i] != null
                ? <Card key={row[i]} n={row[i]} className={placed.includes(row[i]) ? 'is-new' : ''} />
                : <span key={`s${i}`} className={`ck-slot${i === 5 ? ' ck-slot--sum' : ''}`}>
                    {i === 5 && <span className="ck-sum tnum" aria-label={tx('rowHeads', { n: sum, count: sum })}><i />{sum}</span>}
                  </span>))}
            </Row>
          )
        })}
      </div>
    )

    const scores = (
      <ol className="ck-scores">
        {order.map(x => (
          <li key={x.username} className={x.username === me ? 'is-me' : ''}>
            <Face player={x} />
            <span className="ck-scores__name">{x.display_name}{match.winners.includes(x.username) && <i className="ck-crown" />}</span>
            <span className="ck-scores__add tnum">+{x.round}</span>
            <span className="ck-sum tnum"><i />{x.total}</span>
            <span className="ck-scores__bar" aria-hidden="true"><span style={{ width: `${Math.min(100, x.total / match.goal * 100)}%` }} /></span>
          </li>
        ))}
      </ol>
    )

    scene = table
    if (phaseName === 'choose') {
      const change = lifted != null && lifted !== mine.pick
      panel = (
        <>
          <PhaseBar live="polite" title={tx('choose.title', { turn: match.turn, turns: match.turns })} left={left} progress={progress} />
          {mine.away && <button type="button" className="pt-btn" disabled={busy} onClick={() => send('back')}>{tx('back')}</button>}
          <div className="ck-hand">
            {mine.hand.map(n => (
              <Card key={n} n={n} as="button" type="button" aria-pressed={(lifted ?? mine.pick) === n}
                    aria-label={tx('cardLabel', { n, heads: heads(n), count: heads(n) })}
                    className={`${lifted === n ? 'is-lifted' : ''}${mine.pick === n ? ' is-picked' : ''}`} onClick={() => lift(n)} />
            ))}
          </div>
          <button type="button" className="pt-btn pt-btn--primary pt-btn--big" disabled={!change || busy}
                  onClick={() => send('play', { card: lifted, round: match.round, turn: match.turn })}>
            {change ? tx(mine.pick ? 'choose.swap' : 'choose.play', { n: lifted }) : mine.pick ? tx('choose.done', { n: mine.pick }) : tx('choose.none')}
          </button>
        </>
      )
    } else if (phaseName === 'reveal' || phaseName === 'take') {
      const up = clock >= match.flip_at
      panel = (
        <>
          <PhaseBar live="polite" title={phaseName === 'reveal' ? tx('reveal.title') : iTake ? tx('take.you') : tx('take.wait', { name: name(match.taker) })}
                    left={phaseName === 'take' ? left : null} progress={progress} />
          {iTake && (
            <button type="button" className="pt-btn pt-btn--primary pt-btn--big" disabled={lifted == null || busy}
                    onClick={() => send('take', { row: lifted, round: match.round, turn: match.turn })}>
              {lifted == null ? tx('take.none') : tx('take.row', { row: lifted + 1, n: headsIn(rows[lifted]), count: headsIn(rows[lifted]) })}
            </button>
          )}
          <ul className="ck-plays">
            {match.plays.map(({ user, card }) => {
              const player = players.find(x => x.username === user)
              return (
                <li key={card} className={`${placed.includes(card) ? 'is-placed' : ''}${match.taker === user ? ' is-up' : ''}`}>
                  {up ? <Card n={card} cat={catFace(breedOf(player?.seat))} className="is-turned" /> : <span className="ck-card ck-card--back" />}
                  <span className="ck-plays__name">{name(user)}</span>
                </li>
              )
            })}
          </ul>
        </>
      )
    } else if (phaseName === 'round') {
      panel = (
        <>
          <PhaseBar live="polite" title={tx('round.title', { n: match.round })} left={left} progress={progress} />
          {scores}
          {isHost && <button type="button" className="pt-btn pt-btn--primary pt-btn--big" disabled={busy} onClick={() => send('next')}>{tx('round.next')}</button>}
        </>
      )
    } else {
      const kings = match.winners
      scene = (
        <div className="ck-throne">
          {kings.map(u => (
            <span className="ck-throne__cat" key={u}>
              <i className="ck-crown" />
              <img src={catFace(breedOf(players.find(x => x.username === u)?.seat), 160)} alt={name(u)} />
            </span>
          ))}
        </div>
      )
      panel = (
        <>
          <h2 className="ck-verdict" aria-live="polite">
            {kings.length > 1 ? tx('over.shared', { names: kings.map(name).join(tx('sep')) }) : tx(kings[0] === me ? 'over.you' : 'over.king', { name: name(kings[0]) })}
          </h2>
          {scores}
          <AgainButton p={p} open={clock >= match.again_at} />
        </>
      )
    }
  }

  return (
    <PartyPage p={p} className="ck" scene={scene} panel={panel} aside={aside}
               style={{ '--ck-cat': url(catFace('tuxedo')) }} />
  )
}
