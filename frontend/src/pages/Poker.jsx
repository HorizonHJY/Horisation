import React, { useEffect, useMemo, useState } from 'react'
import { ArrowRight, Plus, Users, X } from 'lucide-react'
import { pageIcon } from '../nav'
import { PageHead } from '../components/PageShell'
import { TabBar, Toast, useToast } from '../components/ModuleShell'
import { ConfirmDialog } from '../components/Modal'
import FriendPickList from '../components/FriendPickList'
import { useI18n } from '../i18n'
import { isImeEnter } from '../lib/enterSubmit'
import {
  MAX_NAME, MAX_PLAYERS, STORAGE_KEY, addFriends, addPlayer, blindSeats, goTo, newGame, nextHand, parseStored,
  prevHand, borrow, borrowed, removeLoan, rematch, removePlayer, results, setBlinds, setBuyIn, setFinal, setStack, startGame,
  toggleOut,
} from '../lib/poker'
import './Poker.css'

/* Texas Hold'em chip scorer, for a game played with real cards at a real
   table. One phone keeps the score: buy-ins, whose blinds it is, and at the
   end who gives whom how many chips. Chips only: no rate, no amount of
   money, no payment. Nothing is dealt and nothing is written to the server:
   the one request is reading the host's friend list when they pick players
   from it (components/FriendPickList). The table lives in this browser's localStorage (lib/poker.js has the rules,
   lib/settle.js the pairing shared with the bill pages' algorithm).
   Copy: games.poker.*. Player names are typed by the host or are a friend's
   display name, and are shown as is. */

function load() {
  try { return parseStored(window.localStorage.getItem(STORAGE_KEY)) } catch { return newGame() }
}

/* A whole-chip field. Text with a numeric keypad rather than type=number: no
   spinner, no "e", no minus, and the scroll wheel cannot change a count. */
function ChipInput({ value, onChange, id, label, className = '', placeholder, onEnter, autoFocus = false }) {
  return (
    <input
      id={id}
      className={`form-control pk-num ${className}`.trim()}
      type="text" inputMode="numeric" pattern="[0-9]*" autoComplete="off"
      aria-label={label}
      placeholder={placeholder}
      value={value ?? ''}
      autoFocus={autoFocus}
      onFocus={e => e.target.select()}
      onKeyDown={onEnter ? (e => { if (e.key === 'Enter' && !isImeEnter(e)) onEnter() }) : undefined}
      onChange={e => onChange(e.target.value
        .replace(/[\uFF10-\uFF19]/g, d => String(d.charCodeAt(0) - 0xFF10))   // full-width digits from a CJK keyboard
        .replace(/[.\u3002\uFF0E].*$/, '')                                          // whole chips: drop a pasted fraction
        .replace(/[^0-9]/g, ''))}
    />
  )
}

export default function Poker() {
  const { t, fmt } = useI18n()
  const [game, setGame] = useState(load)
  const [name, setName] = useState('')
  const [confirm, setConfirm] = useState(null)   // 'rematch' | 'reset'
  const [loan, setLoan] = useState(null)         // { id, amount } while a loan is being entered
  const [picking, setPicking] = useState(false)  // the friend list is open
  const [toast, showToast] = useToast(2600)

  useEffect(() => {
    try { window.localStorage.setItem(STORAGE_KEY, JSON.stringify(game)) } catch { /* private mode: play on without saving */ }
  }, [game])

  const seats = useMemo(() => blindSeats(game), [game])
  const res = useMemo(() => results(game), [game])
  const chips = (n) => fmt.number(n)
  const signed = (n) => (n > 0 ? `+${chips(n)}` : n < 0 ? `−${chips(-n)}` : '0')
  const enough = game.players.length >= 2

  const add = () => {
    const out = addPlayer(game, name)
    if (out.error) {
      if (out.error !== 'EMPTY') showToast(t(`games.poker.error.${out.error}`, { max: MAX_PLAYERS }), 'warning')
      return
    }
    setGame(out.game)
    setName('')
  }

  /* Friends go in as ordinary players under their display name. One whose
     name is already at the table is left out and named, the rest are seated. */
  const seatFriends = (list) => {
    const out = addFriends(game, list)
    setGame(out.game)
    setPicking(false)
    if (out.skipped.length) {
      showToast(t('games.poker.friendsSkipped', { names: out.skipped.map(s => s.name).join(t('common.listSep')) }), 'warning')
    } else if (out.added.length) {
      showToast(t('games.poker.friendsAdded', { n: out.added.length }))
    }
  }

  const open = (phase) => {
    if (phase !== 'setup' && !enough) { showToast(t('games.poker.needTwo'), 'warning'); return }
    setLoan(null)   // a half-entered loan does not follow the host to another tab
    setPicking(false)
    setGame(g => (phase === 'play' ? startGame(g) : goTo(g, phase)))
  }

  const roleOf = (id) => {
    if (!seats) return []
    return ['button', 'sb', 'bb'].filter(k => seats[k] === id)
  }
  const lend = () => {
    if (!loan) return
    if (!Number(loan.amount)) { showToast(t('games.poker.loanZero'), 'warning'); return }
    setGame(g => borrow(g, loan.id, loan.amount))
    setLoan(null)
  }
  const nameOf = (id) => game.players.find(p => p.id === id)?.name ?? ''

  const addRow = game.players.length < MAX_PLAYERS && (
    <div className="pk-add">
      <label className="visually-hidden" htmlFor="pk-name">{t('games.poker.playerName')}</label>
      <input
        id="pk-name" className="form-control" maxLength={MAX_NAME} autoComplete="off"
        placeholder={t('games.poker.playerName')}
        value={name}
        onChange={e => setName(e.target.value)}
        onKeyDown={e => { if (e.key === 'Enter' && !isImeEnter(e)) add() }}
      />
      <button type="button" className="btn btn-outline-primary pk-add__btn" onClick={add}>
        <Plus size={16} strokeWidth={1.75} aria-hidden="true" />{t('games.poker.addPlayer')}
      </button>
      <button type="button" className="btn btn-outline-primary pk-add__btn pk-add__friends"
              aria-expanded={picking} aria-controls="pk-friends" onClick={() => setPicking(o => !o)}>
        <Users size={16} strokeWidth={1.75} aria-hidden="true" />{t('games.poker.fromFriends')}
      </button>
      {picking && (
        <FriendPickList
          id="pk-friends"
          taken={game.players.map(p => p.username).filter(Boolean)}
          max={MAX_PLAYERS - game.players.length}
          emptyText={t('games.poker.friendsEmpty')}
          onAdd={seatFriends} onClose={() => setPicking(false)}
        />
      )}
    </div>
  )

  return (
    <div className="pk-page page-shell page-shell--narrow">
      <PageHead title={t('games.poker.title')} icon={pageIcon('/fun/poker')} sub={t('games.poker.sub')} />

      <TabBar
        name="pk-phase" label={t('games.poker.title')} className="pk-tabs"
        value={game.phase} onChange={open}
        tabs={['setup', 'play', 'settle'].map(key => ({ key, label: t(`games.poker.tab.${key}`) }))}
      />

      {game.phase === 'setup' && (
        <>
          <section className="pk-card" aria-labelledby="pk-h-chips">
            <h2 className="pk-card__title" id="pk-h-chips">{t('games.poker.chipsTitle')}</h2>
            <div className="pk-fields">
              <label className="pk-field">
                <span className="pk-field__label">{t('games.poker.stack')}</span>
                <ChipInput value={game.stack} onChange={v => setGame(g => setStack(g, v))} />
              </label>
              <label className="pk-field">
                <span className="pk-field__label">{t('games.poker.sb')}</span>
                <ChipInput value={game.sb} onChange={v => setGame(g => setBlinds(g, { sb: v }))} />
              </label>
              <label className="pk-field">
                <span className="pk-field__label">{t('games.poker.bb')}</span>
                <ChipInput value={game.bb} onChange={v => setGame(g => setBlinds(g, { bb: v }))} />
              </label>
            </div>
          </section>

          <section className="pk-card" aria-labelledby="pk-h-players">
            <h2 className="pk-card__title" id="pk-h-players">
              {t('games.poker.playersTitle')}
              <span className="pk-card__count">{t('games.poker.playerCount', { n: game.players.length, max: MAX_PLAYERS })}</span>
            </h2>
            {game.players.length === 0
              ? <p className="pk-empty">{t('games.poker.noPlayers')}</p>
              : (
                <ul className="pk-rows">
                  {game.players.map((p, i) => (
                    <li className="pk-row" key={p.id}>
                      <span className="pk-row__seat" aria-hidden="true">{i + 1}</span>
                      <span className="pk-row__name">{p.name}</span>
                      <ChipInput
                        value={p.buyIn} label={t('games.poker.buyInOf', { name: p.name })}
                        onChange={v => setGame(g => setBuyIn(g, p.id, v))}
                      />
                      {/* Once hands have been played a player has chips in the game:
                          they leave the table from the game tab and still settle. */}
                      {game.hand === 0 && (
                        <button type="button" className="pk-icon-btn" aria-label={t('games.poker.removeOf', { name: p.name })}
                                onClick={() => setGame(g => removePlayer(g, p.id))}>
                          <X size={16} strokeWidth={1.75} aria-hidden="true" />
                        </button>
                      )}
                    </li>
                  ))}
                </ul>
              )}
            {addRow}
            <p className="pk-hint">{t('games.poker.seatHint')}</p>
          </section>

          <div className="pk-foot">
            <button type="button" className="btn btn-primary pk-main" disabled={!enough} onClick={() => open('play')}>
              {t(game.hand > 0 ? 'games.poker.backToTable' : 'games.poker.start')}
            </button>
            {!enough && <p className="pk-hint">{t('games.poker.needTwo')}</p>}
          </div>
        </>
      )}

      {game.phase === 'play' && (
        <>
          <section className="pk-card pk-hand" aria-labelledby="pk-h-hand">
            <h2 className="pk-hand__no" id="pk-h-hand">{t('games.poker.handNo', { n: game.hand })}</h2>
            {seats ? (
              <dl className="pk-seats">
                <div className="pk-seat">
                  <dt>{t('games.poker.role.button')}</dt>
                  <dd><span className="pk-seat__name">{nameOf(seats.button)}</span></dd>
                </div>
                <div className="pk-seat">
                  <dt>{t('games.poker.role.sb')}</dt>
                  <dd><span className="pk-seat__name">{nameOf(seats.sb)}</span><span className="pk-seat__amt">{chips(game.sb)}</span></dd>
                </div>
                <div className="pk-seat">
                  <dt>{t('games.poker.role.bb')}</dt>
                  <dd><span className="pk-seat__name">{nameOf(seats.bb)}</span><span className="pk-seat__amt">{chips(game.bb)}</span></dd>
                </div>
              </dl>
            ) : <p className="pk-empty">{t('games.poker.notEnoughSeated')}</p>}
            <div className="pk-hand__actions">
              <button type="button" className="btn btn-outline-secondary" disabled={game.hand <= 1}
                      onClick={() => setGame(prevHand)}>
                {t('games.poker.prevHand')}
              </button>
              <button type="button" className="btn btn-primary pk-main" onClick={() => setGame(nextHand)}>
                {t('games.poker.nextHand')}
              </button>
            </div>
            <div className="pk-fields pk-fields--two">
              <label className="pk-field">
                <span className="pk-field__label">{t('games.poker.sb')}</span>
                <ChipInput value={game.sb} onChange={v => setGame(g => setBlinds(g, { sb: v }))} />
              </label>
              <label className="pk-field">
                <span className="pk-field__label">{t('games.poker.bb')}</span>
                <ChipInput value={game.bb} onChange={v => setGame(g => setBlinds(g, { bb: v }))} />
              </label>
            </div>
          </section>

          <section className="pk-card" aria-labelledby="pk-h-table">
            <h2 className="pk-card__title" id="pk-h-table">
              {t('games.poker.buyInsTitle')}
              <span className="pk-card__count">{t('games.poker.totalBuyIn', { n: chips(res.totalBuyIn) })}</span>
            </h2>
            <ul className="pk-rows">
              {game.players.map(p => {
                const lent = borrowed(game, p.id)
                return (
                  <li className={`pk-row pk-row--play${p.out ? ' is-out' : ''}`} key={p.id}>
                    <span className="pk-row__name">
                      {p.name}
                      {roleOf(p.id).map(k => <span className={`pk-tag pk-tag--${k}`} key={k}>{t(`games.poker.tag.${k}`)}</span>)}
                      {p.out && <span className="pk-tag pk-tag--out">{t('games.poker.tag.out')}</span>}
                      <span className="pk-row__sub">
                        {lent > 0
                          ? t('games.poker.startPlusLoans', { start: chips(p.buyIn), loans: chips(lent) })
                          : t('games.poker.startOnly', { n: chips(p.buyIn) })}
                      </span>
                    </span>
                    <span className="pk-total" aria-label={t('games.poker.totalInOf', { name: p.name, n: chips(p.buyIn + lent) })}>
                      {chips(p.buyIn + lent)}
                    </span>
                    <div className="pk-row__actions">
                      <button type="button" className="btn btn-sm btn-outline-primary"
                              aria-label={t('games.poker.borrowOf', { name: p.name })} aria-expanded={loan?.id === p.id}
                              onClick={() => setLoan(loan?.id === p.id ? null : { id: p.id, amount: String(game.stack) })}>
                        {t('games.poker.borrow')}
                      </button>
                      <button type="button" className="btn btn-sm btn-outline-secondary"
                              aria-label={t(p.out ? 'games.poker.sitInOf' : 'games.poker.sitOutOf', { name: p.name })}
                              onClick={() => setGame(g => toggleOut(g, p.id))}>
                        {t(p.out ? 'games.poker.sitIn' : 'games.poker.sitOut')}
                      </button>
                    </div>
                    {loan?.id === p.id && (
                      <div className="pk-borrow">
                        <ChipInput
                          value={loan.amount} label={t('games.poker.loanAmountOf', { name: p.name })}
                          onChange={v => setLoan({ id: p.id, amount: v })}
                          onEnter={lend} autoFocus
                        />
                        <button type="button" className="btn btn-primary" onClick={lend}>{t('games.poker.loanConfirm')}</button>
                        <button type="button" className="btn btn-outline-secondary" onClick={() => setLoan(null)}>{t('common.cancel')}</button>
                      </div>
                    )}
                  </li>
                )
              })}
            </ul>
            {addRow}
            <p className="pk-hint">{t('games.poker.sitOutHint')}</p>
          </section>

          <section className="pk-card" aria-labelledby="pk-h-loans">
            <h2 className="pk-card__title" id="pk-h-loans">
              {t('games.poker.loansTitle')}
              <span className="pk-card__count">{t('games.poker.loansTotal', { n: chips(res.totalLoans) })}</span>
            </h2>
            {game.loans.length === 0
              ? <p className="pk-empty">{t('games.poker.noLoans')}</p>
              : (
                <ol className="pk-loans">
                  {game.loans.map(l => (
                    <li key={l.id}>
                      <span className="pk-loans__hand">{t('games.poker.handNo', { n: l.hand })}</span>
                      <span className="pk-loans__name">{nameOf(l.player)}</span>
                      <strong>{chips(l.amount)}</strong>
                      <button type="button" className="pk-icon-btn"
                              aria-label={t('games.poker.removeLoanOf', { name: nameOf(l.player), n: chips(l.amount) })}
                              onClick={() => setGame(g => removeLoan(g, l.id))}>
                        <X size={16} strokeWidth={1.75} aria-hidden="true" />
                      </button>
                    </li>
                  ))}
                </ol>
              )}
            <p className="pk-hint">{t('games.poker.loansHint')}</p>
          </section>

          <div className="pk-foot">
            <button type="button" className="btn btn-outline-primary pk-main" onClick={() => open('settle')}>
              {t('games.poker.toSettle')}
            </button>
          </div>
        </>
      )}

      {game.phase === 'settle' && (
        <>
          <section className="pk-card" aria-labelledby="pk-h-count">
            <h2 className="pk-card__title" id="pk-h-count">{t('games.poker.countTitle')}</h2>
            <p className="pk-hint pk-hint--top">{t('games.poker.countHint')}</p>
            <ul className="pk-rows">
              {game.players.map(p => {
                const lent = borrowed(game, p.id)
                const net = p.final === null ? null : p.final - p.buyIn - lent
                return (
                  <li className="pk-row pk-row--settle" key={p.id}>
                    <span className="pk-row__name">
                      {p.name}
                      <span className="pk-row__sub">
                        {lent > 0
                          ? t('games.poker.startWithLoans', { n: chips(p.buyIn + lent), loans: chips(lent) })
                          : t('games.poker.startOnly', { n: chips(p.buyIn) })}
                      </span>
                    </span>
                    <ChipInput
                      value={p.final} placeholder={t('games.poker.finalPlaceholder')}
                      label={t('games.poker.finalOf', { name: p.name })}
                      onChange={v => setGame(g => setFinal(g, p.id, v))}
                    />
                    <span className={`pk-net${net > 0 ? ' is-up' : net < 0 ? ' is-down' : ''}`}>
                      {net === null ? '' : signed(net)}
                    </span>
                  </li>
                )
              })}
            </ul>
            <div className={`pk-check${res.complete ? (res.diff === 0 ? ' is-ok' : ' is-off') : ''}`} role="status">
              <span>{t('games.poker.totalBuyIn', { n: chips(res.totalBuyIn) })}</span>
              <span>{t('games.poker.totalCounted', { n: chips(res.totalFinal) })}</span>
              <strong>
                {!res.complete ? t('games.poker.check.pending')
                  : res.diff === 0 ? t('games.poker.check.ok')
                  : res.diff > 0 ? t('games.poker.check.over', { n: chips(res.diff) })
                  : t('games.poker.check.short', { n: chips(-res.diff) })}
              </strong>
            </div>
          </section>

          {res.complete && (
            <section className="pk-card" aria-labelledby="pk-h-result">
              <h2 className="pk-card__title" id="pk-h-result">{t('games.poker.resultTitle')}</h2>
              <ol className="pk-rank">
                {res.ranked.map(r => (
                  <li key={r.id}>
                    <span className="pk-rank__name">
                      {r.name}
                      <span className="pk-row__sub">{t('games.poker.netHow', { final: chips(r.final), start: chips(r.buyIn) })}</span>
                    </span>
                    <span className={`pk-net${r.net > 0 ? ' is-up' : r.net < 0 ? ' is-down' : ''}`}>{signed(r.net)}</span>
                  </li>
                ))}
              </ol>

              <h3 className="pk-card__title pk-card__title--sub">{t('games.poker.transfersTitle')}</h3>
              {res.diff !== 0 && <p className="pk-warn">{t('games.poker.transfersOff')}</p>}
              {res.transfers.length === 0
                ? <p className="pk-empty">{t('games.poker.noTransfers')}</p>
                : (
                  <ul className="pk-transfers">
                    {res.transfers.map(tx => (
                      <li key={`${tx.from}>${tx.to}`}>
                        <span className="pk-transfers__who">
                          <span>{tx.from}</span>
                          <ArrowRight size={16} strokeWidth={1.75} aria-label={t('games.poker.gives')} />
                          <span>{tx.to}</span>
                        </span>
                        <strong>{t('games.poker.chipsN', { n: chips(tx.amount) })}</strong>
                      </li>
                    ))}
                  </ul>
                )}
              <p className="pk-hint">{t('games.poker.chipsOnly')}</p>
            </section>
          )}

          <div className="pk-foot pk-foot--row">
            <button type="button" className="btn btn-outline-secondary" onClick={() => open('play')}>
              {t('games.poker.backToTable')}
            </button>
            <button type="button" className="btn btn-outline-primary" onClick={() => setConfirm('rematch')}>
              {t('games.poker.rematch')}
            </button>
            <button type="button" className="btn btn-outline-danger" onClick={() => setConfirm('reset')}>
              {t('games.poker.reset')}
            </button>
          </div>
        </>
      )}

      {confirm === 'rematch' && (
        <ConfirmDialog
          title={t('games.poker.rematch')} message={t('games.poker.rematchConfirm')}
          confirmLabel={t('games.poker.rematch')} destructive={false}
          onConfirm={() => { setGame(rematch); setLoan(null); setPicking(false); setConfirm(null) }} onClose={() => setConfirm(null)}
        />
      )}
      {confirm === 'reset' && (
        <ConfirmDialog
          title={t('games.poker.reset')} message={t('games.poker.resetConfirm')}
          confirmLabel={t('games.poker.reset')}
          onConfirm={() => { setGame(newGame()); setLoan(null); setPicking(false); setConfirm(null) }} onClose={() => setConfirm(null)}
        />
      )}
      <Toast toast={toast} />
    </div>
  )
}
