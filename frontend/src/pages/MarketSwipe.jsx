import React, { useEffect, useMemo, useRef, useState, useSyncExternalStore } from 'react'
import { Link, useLocation, useNavigate } from 'react-router-dom'
import { Heart, MessageCircle, Undo2, X } from 'lucide-react'
import { api } from '../api'
import { pageIcon } from '../nav'
import { useAuth } from '../App'
import { useI18n, usePageTitle, errText } from '../i18n'
import PageShell from '../components/PageShell'
import LoadState, { useLoad } from '../components/LoadState'
import { Toast, useToast } from '../components/ModuleShell'
import SwipeDeck from '../components/SwipeDeck'
import { chicagoDay, readRound, writeRound, remaining, dealt, deal, returning, replay, seen } from '../lib/swipe'
import { sellerChatState } from '../lib/sellerChat'

/** /market/swipe: today's picks one card at a time, five to a round. Left
 *  skips (kept in this browser for the day), right saves to favourites, a tap
 *  opens the listing. Another account starts from its own round. */
export default function MarketSwipe() {
  const { user } = useAuth()
  return <Round key={user?.username || ''} />
}

const GONE = [400, 404]   // the listing was sold, paused or removed meanwhile

// Today's round of each account, outside the page: a save can fail after the
// page was left and opened again, and then changes what the open page shows.
const rounds = {}, pages = new Set()
const roundOf = (who) => {
  const day = chicagoDay()
  return rounds[who]?.day === day ? rounds[who] : (rounds[who] = readRound(day, who))
}
const watch = (page) => { pages.add(page); return () => pages.delete(page) }

function Round() {
  const { t } = useI18n()
  const { user, requireAuth } = useAuth()
  const who = user?.username
  const navigate = useNavigate()
  const first = useLocation().state?.top          // the card the home stack showed on top
  usePageTitle('market.rail.title')
  const [toast, showToast] = useToast()
  const deck = useLoad(d => d.items, showToast)
  const deckRef = useRef(null)
  const round = useSyncExternalStore(watch, () => roundOf(who))
  const [last, setLast] = useState(null)          // the one swipe Undo takes back
  const puts = useRef({})                         // id → the save on its way, resolving to whether it held
  const kept = useRef(new Set())                  // ids a replay took out of `saved`: still favourites
  const done = useRef(null)
  const had = useRef(false)
  const update = (change) => {
    writeRound(rounds[who] = change(roundOf(who)), who)
    pages.forEach(page => page())
  }
  const saved = (id) => roundOf(who).saved.some(s => s.id === id)

  // Keyed by the day: past midnight the loader comes back, then the new day's deck.
  useEffect(() => { deck.load(round.day, () => api.get('/api/market/rail/deck')) }, [round.day])   // eslint-disable-line react-hooks/exhaustive-deps
  const left = useMemo(() => remaining(deck.data || [], round, first), [deck.data, round, first])
  const cards = useMemo(() => dealt(deck.data || [], round, first), [deck.data, round, first])
  const top = cards[0]

  const without = (r, id) => {
    const i = r.saved.findIndex(s => s.id === id)   // saved before the latest five: `from` follows
    return { ...r, from: i >= 0 && i < r.from ? r.from - 1 : r.from, skipped: r.skipped.filter(x => x !== id), saved: r.saved.filter(s => s.id !== id) }
  }
  const save = (r, item) => ({ ...without(r, item.id), saved: [...without(r, item.id).saved, { id: item.id, url: item.images?.[0]?.url }] })
  const skip = (r, id) => ({ ...without(r, id), skipped: [...without(r, id).skipped, id] })
  const onSwipe = (item, dir) => {
    setLast({ item, dir })
    if (dir === 'left') return update(r => skip(r, item.id))
    update(r => save(r, item))
    const put = puts.current[item.id] = api.put(`/api/market/listings/${item.id}/favorite`).then(d => {
      if (puts.current[item.id] !== put) return d.ok   // saved again since: that request decides
      delete puts.current[item.id]
      // Undone since: silent. Un-swiped by a replay: no favourite after all.
      if (d.ok || (!saved(item.id) && !kept.current.delete(item.id))) return d.ok
      showToast(errText(d, t, 'market.swipe.saveFailed'), 'danger')
      // Gone for good: it stays out of the deck. Otherwise the card comes back.
      update(r => (GONE.includes(d.status) ? skip(r, item.id) : without(r, item.id)))
      setLast(l => (l?.item.id === item.id ? null : l))
      return false
    })
  }
  const undo = async () => {
    const { item, dir } = last
    setLast(null)
    update(r => without(r, item.id))
    // Saved again while its first request was out: that save stands. So does a
    // favourite from before a replay.
    if (dir === 'left' || kept.current.has(item.id) || !(await (puts.current[item.id] ?? true)) || saved(item.id)) return
    const d = await api.delete(`/api/market/listings/${item.id}/favorite`)
    if (d.ok) return
    showToast(errText(d, t, 'market.swipe.saveFailed'), 'danger')
    update(r => save(r, item))                    // still a favourite on the server
    setLast(l => l || { item, dir })
  }
  const canSwipe = (_item, dir) => dir === 'left' || requireAuth(t('market.swipe.save'))
  const message = () => {
    if (requireAuth(t('market.card.messageSeller'))) navigate('/friends', { state: sellerChatState(top, user.username) })
  }
  const more = () => { setLast(null); update(r => deal(r)) }
  const again = (all) => { setLast(null); roundOf(who).saved.forEach(s => kept.current.add(s.id)); update(r => replay(deck.data, r, all)) }
  // The home stack showed a card that is not in the hand: the next five start with it.
  const beyond = !!left[0] && left[0].id === first && top !== left[0]
  useEffect(() => { if (beyond) update(r => deal(r)) }, [beyond])   // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => {
    const onKey = (e) => {
      if (!top || e.repeat || e.metaKey || e.ctrlKey || e.altKey || e.target.closest?.('input, textarea, select, [contenteditable="true"]') || document.querySelector('[aria-modal="true"]')) return
      if (e.key === 'ArrowLeft') deckRef.current?.swipe('left')
      else if (e.key === 'ArrowRight') deckRef.current?.swipe('right')
      else if (e.key === 'Enter' && !e.target.closest?.('a, button')) navigate(`/market/l/${top.id}?from=rail`)
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  })

  // The last card took the focus with it, and so did the choice that dealt again.
  useEffect(() => {
    if (had.current && !top) done.current?.focus()
    else if (had.current === false && top) deckRef.current.focus()
    had.current = deck.data ? !!top : null
  }, [top, deck.data])

  const savedLink = (
    <Link to="/market?tab=favorites" className="swipe-btn swipe-btn--sm" aria-label={t('market.browse.tabs.favorites')}
      onClick={e => { if (!requireAuth(t('market.swipe.save'))) e.preventDefault() }}>
      <Heart size={20} aria-hidden="true" />
    </Link>
  )
  const fan = top ? [] : seen(deck.data || [], round)
  // New cards left: more, and the five again. None left: the day again.
  const fresh = left.length > 0
  const [onward, second] = top ? [] : [
    fresh && { onClick: more, children: t('market.swipe.more') },
    returning(deck.data || [], round, !fresh).length > 0 && { onClick: () => again(!fresh), children: t('market.swipe.again') },
  ].filter(Boolean)
  const toMarket = (primary) => (
    <Link to="/market" className={`btn ${primary ? 'btn-primary' : 'btn-outline-secondary'}`} ref={primary ? done : undefined}>
      {t('market.swipe.toMarket')}
    </Link>
  )
  const undoButton = (
    <button type="button" className="swipe-btn swipe-btn--sm" onClick={undo} disabled={!last} aria-label={t('market.swipe.undo')}>
      <Undo2 size={20} aria-hidden="true" />
    </button>
  )
  return (
    <PageShell title={t('market.rail.title')} icon={pageIcon('/market')} actions={savedLink} className="swipe-page">
      <Toast toast={toast} assertive />
      {!deck.data ? <LoadState of={deck} /> : (
        <>
          <div className="swipe-page__stage">
            <SwipeDeck ref={deckRef} items={cards} onSwipe={onSwipe} canSwipe={canSwipe} />
            {!top && (
              <div className="swipe-done">
                {fan.length > 0 && (
                  <div className="swipe-done__fan" aria-hidden="true">
                    {fan.map((url, i) => <img key={i} src={url} alt="" style={{ '--i': i - (fan.length - 1) / 2 }} />)}
                  </div>
                )}
                <div className="swipe-done__actions">
                  <div>
                    {last && undoButton}
                    {onward ? <button type="button" className="btn btn-primary" ref={done} {...onward} /> : toMarket(true)}
                  </div>
                  {onward && (
                    <div>
                      {second && <button type="button" className="btn btn-outline-secondary" {...second} />}
                      {toMarket()}
                    </div>
                  )}
                </div>
              </div>
            )}
          </div>
          {top && (
            <div className="swipe-controls">
              {undoButton}
              <button type="button" className="swipe-btn" onClick={() => deckRef.current.swipe('left')} aria-label={t('market.swipe.skip')}>
                <X size={28} aria-hidden="true" />
              </button>
              <button type="button" className="swipe-btn swipe-btn--md" onClick={message} aria-label={t('market.card.messageSeller')}>
                <MessageCircle size={22} aria-hidden="true" />
              </button>
              <button type="button" className="swipe-btn swipe-btn--save" onClick={() => deckRef.current.swipe('right')} aria-label={t('market.swipe.save')}>
                <Heart size={28} fill="currentColor" aria-hidden="true" />
              </button>
            </div>
          )}
        </>
      )}
    </PageShell>
  )
}
