import React, { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react'
import { Link } from 'react-router-dom'
import { api } from '../api'
import { useI18n, pick } from '../i18n'
import LoadState, { useLoad } from '../components/LoadState'
import Modal from '../components/Modal'
import TarotReading from '../components/TarotReading'
import TarotRing from '../components/TarotRing'
import { OPEN } from '../lib/tarotRing'

/**
 * Three-card spread — past, present, future.
 *
 * The draw happens on the server (see tarot_controller): a reading you can
 * re-roll from devtools is not a reading. This file owns the theatre.
 *
 * The theatre is the point. A reading is a small ritual with a fixed order:
 * you hold a question, the reader shuffles, you touch three cards, they turn
 * over. Each of those beats is a phase here, and the deck is the one thing on
 * screen that moves.
 *
 * On which card is "yours": the one you touch. The shuffle happens on the
 * server and its order stays there; the ring (components/TarotRing) stands in
 * the static deck order, so a seat tells you nothing. Touching a card sends its
 * seat to /pick, and the server turns over whatever it shuffled into that seat.
 *
 * Cards: Rider-Waite-Smith scans from metabismuth/tarot-json (MIT); the deck
 * is public domain in the US. Card text is Waite's Pictorial Key (1911).
 */

const POSITION_COUNT = 3

/* Timings. The shuffle is deliberately long — it is the one authored moment
   on this page, and a reader who shuffles in 200ms is not shuffling. */
const FLIGHT_MS = 620
const SETTLE_MS = 320             // a landed card turns over after this beat

/* Tilt range when you hold a card up to the light. Past about 15° the
   foreshortening starts to fight the artwork instead of describing a surface. */
const TILT_MAX_DEG = 14
const OPEN_MS = 460

/**
 * One card, held up and turned over.
 *
 * The scans are 350×600, so the slot on the table shows perhaps a fifth of what
 * is actually there — the small figures at the edges of a Waite card are half
 * of what the card says. This is the place to look at them. It deliberately
 * does not zoom past the source resolution: enlarging a 600px scan to 1200
 * shows JPEG artefacts, not detail, so the card is capped at roughly its own
 * size and the honest answer to "bigger?" is that there is no more to see.
 */
function Inspector({ entry, index, count, fromRect, onClose, onStep, reducedMotion }) {
  const { position, card } = entry
  const { t, lang } = useI18n()
  const cardName = pick(card, lang, 'name')
  const [flipped, setFlipped] = useState(false)
  const cardRef = useRef(null)
  const surfaceRef = useRef(null)
  const hitRef = useRef(null)
  const rectRef = useRef(null)
  const draggingRef = useRef(false)
  const pendingRef = useRef(null)
  const frameRef = useRef(0)

  // Reset the turn when stepping to another card — you asked to see this one.
  useEffect(() => { setFlipped(false) }, [index])

  /* Opens out of the slot it came from rather than fading in from nowhere, so
     there is never a question about which of the three you are looking at. */
  useLayoutEffect(() => {
    const el = cardRef.current
    if (!el || !fromRect || reducedMotion) return
    const to = el.getBoundingClientRect()
    if (!to.width) return
    const dx = (fromRect.left + fromRect.width / 2) - (to.left + to.width / 2)
    const dy = (fromRect.top + fromRect.height / 2) - (to.top + to.height / 2)
    const anim = el.animate([
      { transform: `translate(${dx}px, ${dy}px) scale(${fromRect.width / to.width})`, opacity: .6 },
      { transform: 'none', opacity: 1 },
    ], { duration: OPEN_MS, easing: 'cubic-bezier(0.16, 1, 0.3, 1)' })
    return () => anim.cancel()
  }, [fromRect, reducedMotion])

  /* Tilt follows the pointer: on a mouse just by hovering, on a touch screen
     only while a finger is down, so scrolling the page still works. Written
     as custom properties — no re-render per frame. */
  /* Measure the frame the card sits in, never the card. Two rules, both learned
     from vanilla-tilt.js (micku7zu, MIT), and between them they are the whole
     reason a tilt is steady rather than oscillating:

       - the pointer is measured against something that does not move. Reading
         the rotating card's own getBoundingClientRect gives a box that grows
         and shifts as it tilts, so the measurement drives the tilt which
         changes the measurement — the card wobbles between tilted and upright
         forever;
       - and the measurement is cached on entry rather than taken per frame,
         because a layout read every frame is a flush every frame.

     `.tarot-inspect__hit` is that unmoving frame: same size as the card,
     never transformed, and it owns the pointer handlers so hit-testing cannot
     feed back either. */
  const remember = useCallback(() => {
    const hit = hitRef.current
    if (hit) rectRef.current = hit.getBoundingClientRect()
  }, [])

  const tilt = useCallback((e) => {
    if (reducedMotion) return
    const el = surfaceRef.current
    if (!el) return
    if (e.pointerType !== 'mouse' && !draggingRef.current) return

    if (!rectRef.current) remember()
    const r = rectRef.current
    if (!r || !r.width) return
    pendingRef.current = {
      px: (e.clientX - r.left) / r.width - 0.5,      // -0.5 … 0.5
      py: (e.clientY - r.top) / r.height - 0.5,
      w: r.width, h: r.height,
    }
    if (frameRef.current) return
    frameRef.current = requestAnimationFrame(() => {
      frameRef.current = 0
      const p = pendingRef.current
      const node = surfaceRef.current
      if (!p || !node) return
      // Chasing the pointer must be immediate. A transition here would restart
      // itself on every move and the card would lag behind the hand instead of
      // sitting under it.
      node.classList.remove('is-settling')
      node.style.setProperty('--ry', `${(p.px * 2 * TILT_MAX_DEG).toFixed(2)}deg`)
      node.style.setProperty('--rx', `${(-p.py * 2 * TILT_MAX_DEG).toFixed(2)}deg`)
      // The sheen is a fixed gradient that gets moved, never a gradient that
      // gets redrawn at a new centre — one is a composite, the other repaints
      // the whole card every frame.
      node.style.setProperty('--sx', `${(p.px * p.w).toFixed(1)}px`)
      node.style.setProperty('--sy', `${(p.py * p.h).toFixed(1)}px`)
    })
  }, [reducedMotion])

  const rest = useCallback(() => {
    draggingRef.current = false
    rectRef.current = null
    if (frameRef.current) { cancelAnimationFrame(frameRef.current); frameRef.current = 0 }
    pendingRef.current = null
    const el = surfaceRef.current
    if (!el) return
    // Letting go is the one moment that should ease rather than snap.
    el.classList.add('is-settling')
    el.style.setProperty('--ry', '0deg')
    el.style.setProperty('--rx', '0deg')
    el.style.setProperty('--sx', '0px')
    el.style.setProperty('--sy', '0px')
  }, [])

  // The cached frame is only wrong if the window changes size under it.
  useEffect(() => {
    const drop = () => { rectRef.current = null }
    window.addEventListener('resize', drop)
    return () => {
      window.removeEventListener('resize', drop)
      if (frameRef.current) cancelAnimationFrame(frameRef.current)
    }
  }, [])

  const onKeyDown = useCallback((e) => {
    if (e.key === 'ArrowLeft') { e.preventDefault(); onStep(-1) }
    else if (e.key === 'ArrowRight') { e.preventDefault(); onStep(1) }
  }, [onStep])

  return (
    <Modal
      onClose={onClose}
      title={cardName}
      scrollable={false}
      backdropClassName="tarot-inspect__backdrop"
      className="tarot-inspect__dialog"
      contentStyle={{ background: 'transparent', border: 0, boxShadow: 'none' }}
    >
      {({ titleId }) => (
        <div className="tarot-inspect" onKeyDown={onKeyDown}>
          <div className="tarot-inspect__stage">
            {/* The pointer handlers live on the frame, not on the card. Four
                nested layers, each with one job: the frame never moves so it
                can be measured and hit-tested; then the open animation, the
                turn, and the tilt, which change on three different schedules
                and would otherwise keep interrupting each other's transitions. */}
            <div
              ref={hitRef}
              className="tarot-inspect__hit"
              onPointerEnter={remember}
              onPointerMove={tilt}
              onPointerDown={(e) => { draggingRef.current = true; remember(); tilt(e) }}
              onPointerUp={rest}
              onPointerLeave={rest}
              onPointerCancel={rest}
            >
              <div
                ref={cardRef}
                className={`tarot-inspect__card${flipped ? ' is-flipped' : ''}`}
              >
                <div className="tarot-inspect__turn">
                  <div ref={surfaceRef} className="tarot-inspect__surface is-settling">
                    <div className="tarot-inspect__face tarot-inspect__face--front">
                      <img src={`/tarot/${card.img}`} alt={cardName} draggable="false" />
                      <span className="tarot-inspect__sheen" aria-hidden="true" />
                    </div>
                    <div className="tarot-inspect__face tarot-inspect__face--back" />
                  </div>
                </div>
              </div>
            </div>
          </div>

          <div className="tarot-inspect__panel">
            <p className="tarot-inspect__pos">
              {pick(position, lang)}
            </p>
            <h2 className="tarot-inspect__name" id={titleId}>
              {cardName}
            </h2>
            <p className="tarot-inspect__meta">
              {card.arcana === 'major' ? t('tarot.inspect.majorArcana') : t('tarot.inspect.minorArcana')}
              {' '}{t('tarot.daily.upright')}
            </p>

            {/* The Chinese keywords are the conventional upright reading written
                for this deck; the English is Waite's own 1911 text. They are two
                readings of the card, not one translated, so the page shows the
                one in the reader's language. Waite's long description has no
                Chinese counterpart and is shown either way. */}
            <div className="tarot-inspect__text">
              {lang === 'zh'
                ? card.keywords_zh && <p className="tarot-inspect__keywords-zh">{card.keywords_zh}</p>
                : card.keywords && <p className="tarot-inspect__keywords">{card.keywords}</p>}
              {card.description && <p className="tarot-inspect__desc">{card.description}</p>}
            </div>

            <div className="tarot-inspect__controls">
              <button
                type="button"
                className="tarot-inspect__btn"
                onClick={() => onStep(-1)}
                disabled={count < 2}
              >
                <i className="fas fa-chevron-left" aria-hidden="true" />
                <span className="visually-hidden">{t('tarot.inspect.prevCard')}</span>
              </button>
              <span className="tarot-inspect__count">{index + 1} / {count}</span>
              <button
                type="button"
                className="tarot-inspect__btn"
                onClick={() => onStep(1)}
                disabled={count < 2}
              >
                <i className="fas fa-chevron-right" aria-hidden="true" />
                <span className="visually-hidden">{t('tarot.inspect.nextCard')}</span>
              </button>

              <button
                type="button"
                className="tarot-inspect__btn tarot-inspect__btn--wide"
                onClick={() => setFlipped(f => !f)}
                aria-pressed={flipped}
              >
                <i className="fas fa-sync-alt" aria-hidden="true" />
                {flipped ? t('tarot.inspect.showFace') : t('tarot.inspect.turnOver')}
              </button>
              <button type="button" className="tarot-inspect__btn tarot-inspect__btn--wide" onClick={onClose}>
                <i className="fas fa-xmark" aria-hidden="true" />
                {t('common.close')}
              </button>
            </div>
          </div>
        </div>
      )}
    </Modal>
  )
}

const NONE = []
export default function Tarot() {
  const { t, lang } = useI18n()
  const deckLoad = useLoad(d => d.cards)
  const { load } = deckLoad
  const deck = deckLoad.data || NONE
  const [positions, setPositions] = useState([])
  const [error, setError] = useState('')

  // ready → shuffling → choosing → done
  const [phase, setPhase] = useState('ready')
  const [remaining, setRemaining] = useState([])   // cards still face down in the ring, in deck order
  // Per slot: {} while the card lies face down waiting for its answer, then
  // the pick, then the pick with `revealed`.
  const [slots, setSlots] = useState([])
  const setSlot = (i, v) => setSlots(prev => Object.assign([...prev], { [i]: v }))
  const [flight, setFlight] = useState(null)       // the card currently in the air
  const [inspecting, setInspecting] = useState(null)        // { index, fromRect }

  const picksRef = useRef([])        // per slot: the /pick request for the card flying there
  const [readingId, setReadingId] = useState(null)   // the server's record of this spread
  const slotRefs = useRef([])
  const flyerRef = useRef(null)
  const timers = useRef([])

  const clearTimers = useCallback(() => {
    timers.current.forEach(clearTimeout)
    timers.current = []
  }, [])
  useEffect(() => () => clearTimers(), [clearTimers])

  const reducedMotion = useMemo(
    () => typeof window !== 'undefined'
      && window.matchMedia?.('(prefers-reduced-motion: reduce)').matches,
    [])

  // ── Load the deck ───────────────────────────────────────────
  useEffect(() => {
    load('deck', async () => {
      const d = await api.get('/api/tarot/deck')
      if (d.ok) { setRemaining(d.cards); setPositions(d.positions || []) }
      return d
    })
  }, [load])

  // ── Shuffle ─────────────────────────────────────────────────
  const shuffle = useCallback(async () => {
    if (phase === 'shuffling') return
    clearTimers()
    // Nothing of the round being abandoned may turn up in the new one: a card
    // still in the air is dropped, and land() ignores answers to old picks.
    picksRef.current = []
    setFlight(null)
    setError('')
    setSlots([])
    setRemaining(deck)
    setPhase('shuffling')

    // Fetched while the riffle plays, so the request has nowhere to show.
    const [d] = await Promise.all([
      api.post('/api/tarot/draw'),
      new Promise(done => timers.current.push(setTimeout(done, reducedMotion ? 0 : OPEN * 1000))),
    ])
    if (!d.ok) {
      setError(d.error || t('tarot.page.drawFailed'))
      setPhase('ready')
      return
    }
    setReadingId(d.reading_id || null)
    setPhase('choosing')
  }, [phase, deck, reducedMotion, clearTimers, t])

  // ── Picking a card ──────────────────────────────────────────
  /* Each card turns over the moment it lands — you see what you took before
     you reach for the next one, and its reading appears below as you go.
     The old way held all three face down and turned them together at the
     end, which made the choosing feel like a formality. */
  const land = useCallback(async (slotIndex, round) => {
    // The request went out when the card was touched, or when the pick before
    // it answered; by the end of the flight it has almost always answered
    // too. `round` is the picks array the
    // card was taken in — a restart swaps it, before or during the wait.
    if (picksRef.current !== round) return
    setSlot(slotIndex, {})
    const d = await round[slotIndex]
    if (picksRef.current !== round) return
    if (!d?.ok) {
      // The round is over: answers still on their way are dropped like a
      // restart's, and only the cards already face up stay on the cloth.
      picksRef.current = []
      clearTimers()
      setError(d?.error || t('tarot.page.pickFailed'))
      setFlight(null)
      setSlots(prev => prev.map(s => (s?.revealed ? s : undefined)))
      setPhase('ready')
      return
    }
    setSlot(slotIndex, d.pick)
    const settle = reducedMotion ? 0 : SETTLE_MS
    timers.current.push(setTimeout(() => setSlot(slotIndex, { ...d.pick, revealed: true }), settle))
  }, [reducedMotion, clearTimers, t])

  const faceUp = slots.flatMap((s, i) => (s?.revealed ? [i] : []))   // slot numbers
  const revealedCount = faceUp.length
  useEffect(() => {
    if (revealedCount === POSITION_COUNT) setPhase('done')
  }, [revealedCount])

  // A button that was pressed can leave with its phase; the keyboard goes on from the next one.
  // Only the keyboard: Safari focuses nothing on a tap, and would draw the focus ring then.
  const keyboardRef = useRef(false)
  useEffect(() => {
    const next = { shuffling: '.tarot__grip', done: '.tarot__actions .tarot__btn' }[phase]
    if (next && keyboardRef.current && document.activeElement === document.body) document.querySelector(next)?.focus({ preventScroll: true })
  }, [phase])

  /** True when the card was taken: the ring then closes over its place. */
  const takeCard = (index, el) => {
    // One card in the air at a time, or two fast clicks would both aim at the
    // same slot and the second would overwrite the first.
    if (phase !== 'choosing' || flight) return false
    // Counted from requests sent, not cards landed — a card waiting on the
    // server has not landed yet, but its slot is spoken for.
    const slotIndex = picksRef.current.length
    if (slotIndex >= POSITION_COUNT) return false

    const card = remaining[index]
    const target = slotRefs.current[slotIndex]
    const round = picksRef.current
    // The seat is the card's place in the static deck layout, which is what
    // the server's shuffled order is indexed by.
    const send = () => api.post('/api/tarot/pick', {
      reading_id: readingId,
      seat: deck.findIndex(c => c.id === card.id),
    })
    // The server gives out positions in the order picks reach it, so each
    // waits for the answer to the one before; after a refusal none is sent.
    round[slotIndex] = slotIndex ? round[slotIndex - 1].then(d => d?.ok && send()) : send()

    setRemaining(prev => prev.filter(c => c.id !== card.id))

    if (reducedMotion || !target) {
      land(slotIndex, round)
      return true
    }

    /* FLIP: the card is measured where the hand left it and animated to the
       slot, so the card that lands is visibly the card that was touched. */
    const from = el.getBoundingClientRect()
    const to = target.getBoundingClientRect()
    const w = el.offsetWidth
    const h = el.offsetHeight
    setFlight({
      slotIndex, round, w, h,
      from: { cx: from.left + from.width / 2, cy: from.top + from.height / 2 },
      to: { cx: to.left + to.width / 2, cy: to.top + to.height / 2, scale: to.width / w },
    })
    return true
  }

  useLayoutEffect(() => {
    if (!flight || !flyerRef.current) return
    const { from, to, w, h, slotIndex, round } = flight
    const place = (cx, cy) => `translate(${cx - w / 2}px, ${cy - h / 2}px)`
    const anim = flyerRef.current.animate([
      { transform: `${place(from.cx, from.cy)} scale(1)` },
      // A shallow rise between the two, so the card travels over the cloth
      // rather than sliding along it.
      {
        offset: 0.5,
        transform: `${place((from.cx + to.cx) / 2, (from.cy + to.cy) / 2 - 46)}`
          + ` scale(${(1 + to.scale) / 2 * 1.06})`,
      },
      { transform: `${place(to.cx, to.cy)} scale(${to.scale})` },
    ], { duration: FLIGHT_MS, easing: 'cubic-bezier(0.16, 1, 0.3, 1)', fill: 'forwards' })

    let done = false
    const finish = () => {
      if (done) return
      done = true
      land(slotIndex, round)
      setFlight(null)
    }
    anim.addEventListener('finish', finish)
    // A tab backgrounded mid-flight never fires `finish`; the card must still land.
    const guard = setTimeout(finish, FLIGHT_MS + 400)
    return () => { clearTimeout(guard); anim.cancel() }
  }, [flight, land])

  /** Open one of the three face-up cards, out of the slot it is lying in. */
  const inspect = useCallback((i, el) => {
    setInspecting({ index: i, fromRect: el?.getBoundingClientRect() ?? null })
  }, [])

  /** Step between the face-up cards without going back to the table. Only
   *  those: a slot still waiting for its card has nothing to show, and one
   *  left open on it would pop up by itself when the card turns. */
  const stepInspect = (delta) => {
    const at = faceUp.indexOf(inspecting?.index)
    if (at < 0 || faceUp.length < 2) return
    const next = faceUp[(at + delta + faceUp.length) % faceUp.length]
    setInspecting({ index: next, fromRect: slotRefs.current[next]?.getBoundingClientRect() ?? null })
  }

  if (!deckLoad.data) {
    return (
      <div className="tarot">
        <div className="tarot__inner"><LoadState of={deckLoad} /></div>
      </div>
    )
  }

  const chosen = slots.filter(Boolean).length

  return (
    <div className="tarot" onClickCapture={(e) => { keyboardRef.current = !e.detail }}>
      <div className="tarot__inner">
        <div className="tarot-night tarot-table">
          <div className="tarot__head">
            <div>
              <h1 className="tarot__title">{t('tarot.page.title')}</h1>
              <p className="tarot__subtitle">{t('tarot.page.subtitle')}</p>
            </div>
            <div className="tarot__head-links">
              <Link to="/tarot/deck" className="tarot__head-link">
                <i className="fas fa-layer-group" aria-hidden="true" /> {t('tarot.faces.title')}
              </Link>
              <Link to="/tarot/history" className="tarot__head-link">
                <i className="fas fa-clock-rotate-left" aria-hidden="true" /> {t('tarot.page.history')}
              </Link>
            </div>
          </div>

          {error && <div className="alert alert-danger" role="alert">{error}</div>}

          <p className={`tarot__lead${phase === 'ready' ? '' : ' tarot__lead--gone'}`}>{t('tarot.page.readyLead')}</p>

          <TarotRing
            total={deck.length}
            phase={phase}
            onShuffle={shuffle}
            onTake={takeCard}
            takeLabel={positions[chosen] && t('tarot.page.takeAria', { pos: pick(positions[chosen], lang), n: remaining.length })}
            reducedMotion={reducedMotion}
          />

          <div className="tarot__spread">
            {positions.map((pos, i) => {
              const card = slots[i]
              const revealed = !!card?.revealed
              // Face up, it becomes a control: this is where you go to actually
              // look at the card rather than at a 132px thumbnail of it. One
              // element throughout, disabled until then: swapping the tag
              // would remount the card and it would snap over, not turn.
              return (
                <div
                  key={pos.key}
                  className={[
                    'tarot__slot',
                    card ? 'tarot__slot--dealt' : 'tarot__slot--empty',
                    revealed ? 'tarot__slot--revealed' : '',
                    phase === 'choosing' && i === chosen ? 'tarot__slot--next' : '',
                  ].join(' ')}
                >
                  <button
                    type="button"
                    className="tarot__slot-frame"
                    ref={el => { slotRefs.current[i] = el }}
                    disabled={!revealed}
                    aria-hidden={!revealed || undefined}
                    aria-label={revealed ? t('tarot.page.lookCloserAria', {
                      name: pick(card.card, lang, 'name'),
                      pos: pick(pos, lang),
                    }) : undefined}
                    onClick={(e) => inspect(i, e.currentTarget)}
                  >
                    {/* Before a card lands the slot is an empty place on the
                        cloth, not a card lying face down. Landed, it lies
                        face down until the server says which card it is. */}
                    {card && (
                      <div className="tarot__flipper">
                        <div className="tarot__face tarot__face--back" />
                        <div className="tarot__face tarot__face--front">
                          {card.card && (
                            <img
                              src={`/tarot/${card.card.img}`}
                              alt={revealed ? pick(card.card, lang, 'name') : ''}
                              draggable="false"
                            />
                          )}
                        </div>
                      </div>
                    )}
                  </button>
                  <div className="tarot__slot-label">
                    {pick(pos, lang)}
                  </div>
                  <div className="tarot__card-name">
                    {revealed ? pick(card.card, lang, 'name') : ''}
                  </div>
                </div>
              )
            })}
          </div>

          <div className="tarot__actions">
            {(phase === 'choosing' || phase === 'done') && (
              <button
                type="button"
                className={`tarot__btn${phase === 'done' ? '' : ' tarot__btn--quiet'}`}
                onClick={shuffle}
              >
                {t(phase === 'done' ? 'tarot.page.askAgain' : 'tarot.page.startOver')}
              </button>
            )}
          </div>
        </div>

        {/* Each card's reading arrives as that card turns over, so you read
            Past before you reach for Present. Live, so a screen reader hears
            each one as it lands. */}
        <div className="tarot__reading" role="status" aria-live="polite">
          {slots.filter(s => s?.revealed).map(({ position, card }, i) => (
            <div
              className="tarot__entry"
              key={position.key}
              style={{ '--entry': i }}
            >
              <div className="tarot__entry-head">
                <span className="tarot__entry-pos">
                  {pick(position, lang)}
                </span>
                <span className="tarot__entry-name">
                  {pick(card, lang, 'name')}
                </span>
              </div>
              {/* The Chinese line is the conventional upright keywords, written
                  for this deck; the English is Waite's own 1911 text. They are
                  two readings of the card, not one translated, so each reader
                  gets the one in their language. */}
              {lang === 'zh'
                ? card.keywords_zh && <p className="tarot__entry-keywords-zh mb-0">{card.keywords_zh}</p>
                : card.keywords && <p className="tarot__entry-keywords mb-0">{card.keywords}</p>}
              {card.description && <p className="tarot__entry-desc mb-0">{card.description}</p>}
            </div>
          ))}
        </div>

        {/* Once all three are face up: read them as one thing, on request. */}
        {phase === 'done' && readingId && (
          <TarotReading readingId={readingId} positions={positions} slots={slots} />
        )}

        <p className="tarot__footnote">
          {t('tarot.page.footnote')}{' '}
          <em>{t('tarot.page.footnoteWork')}</em>{' '}(1911)
        </p>
      </div>

      {faceUp.includes(inspecting?.index) && (
        <Inspector
          entry={slots[inspecting.index]}
          index={faceUp.indexOf(inspecting.index)}
          count={faceUp.length}
          fromRect={inspecting.fromRect}
          reducedMotion={reducedMotion}
          onStep={stepInspect}
          onClose={() => setInspecting(null)}
        />
      )}

      {/* The card in the air. Fixed to the viewport so neither the deck's
          clipping nor the slots' stacking order can cut it off. */}
      {flight && (
        <div
          ref={flyerRef}
          className="tarot__flyer"
          aria-hidden="true"
          style={{
            width: flight.w,
            height: flight.h,
            transform: `translate(${flight.from.cx - flight.w / 2}px, ${flight.from.cy - flight.h / 2}px)`,
          }}
        />
      )}
    </div>
  )
}
