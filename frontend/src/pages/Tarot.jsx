import React, { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react'
import { PageIcon } from '../components/PageShell'
import { pageIcon } from '../nav'
import { Link } from 'react-router-dom'
import { api } from '../api'
import { useI18n, pick } from '../i18n'
import LoadState, { useLoad } from '../components/LoadState'
import Modal from '../components/Modal'
import TarotReading from '../components/TarotReading'
import { createRaise, cardAt } from '../lib/tarotFan'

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
 * server and its order stays there; the fan is laid out in the static deck
 * order, so a seat tells you nothing. Touching a card sends its seat to
 * /pick, and the server turns over whatever it shuffled into that seat.
 *
 * Cards: Rider-Waite-Smith scans from metabismuth/tarot-json (MIT); the deck
 * is public domain in the US. Card text is Waite's Pictorial Key (1911).
 */

const POSITION_COUNT = 3

/* Layout. A single arc of 78 cards leaves each one a sliver too thin to aim
   at, so the deck breaks into rows — two on a wide screen, three otherwise. */
const WIDE_QUERY = '(min-width: 900px)'
const ROWS_WIDE = 2
const ROWS_NARROW = 3

/* Arc shape, per row. Rotating every card about one distant origin makes a
   wheel; a real spread is a wide shallow arc, so the three quantities are
   computed separately: position spreads evenly, the curve is a parabola on
   top of it, and the tilt is proportional to distance from the middle. */
const ARC_LIFT_PX = 30      // how far a row's ends rise above its centre
const ARC_TILT_DEG = 13     // tilt of the outermost card in a row
const CARD_RATIO = 600 / 350

/* Timings. The shuffle is deliberately long — it is the one authored moment
   on this page, and a reader who shuffles in 200ms is not shuffling. */
const RIFFLE_MS = 1500
const RIFFLE_STAGGER_MS = 5
const FLIGHT_MS = 620
const SETTLE_MS = 320             // a landed card turns over after this beat
const SLIDE_PX = 8                // a press that travels this far is a slide, not a tap or a click

/** Stable per-card jitter, so the idle pile looks hand-squared and does not
 *  reshuffle itself on every render the way Math.random() would. */
function jitter(i, spread) {
  const n = Math.sin((i + 1) * 12.9898) * 43758.5453
  return ((n - Math.floor(n)) - 0.5) * 2 * spread
}

/** Split 78 cards into `rows` near-equal rows, order preserved. */
function splitRows(items, rows) {
  const out = []
  let start = 0
  for (let r = 0; r < rows; r++) {
    const size = Math.ceil((items.length - start) / (rows - r))
    out.push(items.slice(start, start + size))
    start += size
  }
  return out
}

/** Resting transform of one card, as CSS custom properties. */
function seatStyle(indexInRow, rowLength, rowWidth, cardWidth) {
  const t = rowLength > 1 ? indexInRow / (rowLength - 1) - 0.5 : 0   // -0.5 … +0.5
  const span = Math.max(0, rowWidth - cardWidth)
  return {
    '--seat-x': `${(t * span).toFixed(1)}px`,
    '--seat-y': `${(t * t * 4 * ARC_LIFT_PX).toFixed(1)}px`,
    '--seat-rot': `${(t * 2 * ARC_TILT_DEG).toFixed(2)}deg`,
  }
}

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
  const [remaining, setRemaining] = useState([])   // cards still face down in the fan
  // Per slot: {} while the card lies face down waiting for its answer, then
  // the pick, then the pick with `revealed`.
  const [slots, setSlots] = useState([])
  const setSlot = (i, v) => setSlots(prev => Object.assign([...prev], { [i]: v }))
  const [flight, setFlight] = useState(null)       // the card currently in the air
  const [rowCount, setRowCount] = useState(ROWS_WIDE)
  const [deckWidth, setDeckWidth] = useState(0)

  const [focusSeatIndex, setFocusSeatIndex] = useState(0)   // roving tab stop
  const [inspecting, setInspecting] = useState(null)        // { index, fromRect }

  const picksRef = useRef([])        // per slot: the /pick request for the card flying there
  const [readingId, setReadingId] = useState(null)   // the server's record of this spread
  const deckElRef = useRef(null)
  const slotRefs = useRef([])
  const flyerRef = useRef(null)
  const timers = useRef([])
  const restoreFocusRef = useRef(false)
  const [lift] = useState(createRaise)   // the one card that is up, and its parted neighbours
  const touchRef = useRef(null)          // the press on the fan: { row, x, y, el, slid }; el only for a finger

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

  // ── Row count follows the viewport ──────────────────────────
  useEffect(() => {
    const mq = window.matchMedia(WIDE_QUERY)
    const apply = () => setRowCount(mq.matches ? ROWS_WIDE : ROWS_NARROW)
    apply()
    mq.addEventListener('change', apply)
    return () => mq.removeEventListener('change', apply)
  }, [])

  /* Seats are computed in pixels, so every position lives in `transform` and
     nothing in the fan touches layout. That needs the measured width. */
  useEffect(() => {
    const el = deckElRef.current
    if (!el) return
    const ro = new ResizeObserver(([entry]) => setDeckWidth(entry.contentRect.width))
    ro.observe(el)
    setDeckWidth(el.getBoundingClientRect().width)
    return () => ro.disconnect()
  }, [deck])

  const cardWidth = Math.max(52, Math.min(96, deckWidth / 13))

  /* Rows are dealt once and then only thinned, so a card never changes row.
     Seats are derived from each card's index among the cards *still there* in
     its row: taking one closes the gap from both sides, the base transition
     carries it, and the other rows do not move. */
  const dealt = useMemo(() => splitRows(deck, rowCount), [deck, rowCount])
  const rows = useMemo(() => {
    const left = new Set(remaining.map(c => c.id))
    return dealt.map(row => row.filter(c => left.has(c.id)))
  }, [dealt, remaining])

  const seats = useMemo(() => {
    const map = new Map()
    let flat = 0
    rows.forEach(row => {
      row.forEach((card, i) => {
        map.set(card.id, { ...seatStyle(i, row.length, deckWidth, cardWidth), flat: flat++ })
      })
    })
    return map
  }, [rows, deckWidth, cardWidth])

  // ── Shuffle ─────────────────────────────────────────────────
  const shuffle = useCallback(async () => {
    if (phase === 'shuffling') return
    clearTimers()
    // Nothing of the round being abandoned may turn up in the new one: a card
    // still in the air is dropped, and land() ignores answers to old picks.
    picksRef.current = []
    setFlight(null)
    lift(null)
    setError('')
    setSlots([])
    setRemaining(deck)
    setFocusSeatIndex(0)
    setPhase('shuffling')

    // Fetched while the riffle plays, so the request has nowhere to show.
    const d = await api.post('/api/tarot/draw')
    if (!d.ok) {
      setError(d.error || t('tarot.page.drawFailed'))
      setPhase('ready')
      return
    }
    setReadingId(d.reading_id || null)

    const wait = reducedMotion ? 0 : RIFFLE_MS + deck.length * RIFFLE_STAGGER_MS
    timers.current.push(setTimeout(() => setPhase('choosing'), wait))
  }, [phase, deck, reducedMotion, clearTimers, lift, t])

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

  const takeCard = useCallback((card, el, byKeyboard) => {
    // One card in the air at a time, or two fast clicks would both aim at the
    // same slot and the second would overwrite the first.
    if (phase !== 'choosing' || flight) return
    // Counted from requests sent, not cards landed — a card waiting on the
    // server has not landed yet, but its slot is spoken for.
    const slotIndex = picksRef.current.length
    if (slotIndex >= POSITION_COUNT) return

    const target = slotRefs.current[slotIndex]
    const round = picksRef.current
    lift(null)
    // The seat is the card's place in the static deck layout, which is what
    // the server's shuffled order is indexed by.
    const send = () => api.post('/api/tarot/pick', {
      reading_id: readingId,
      seat: deck.findIndex(c => c.id === card.id),
    })
    // The server gives out positions in the order picks reach it, so each
    // waits for the answer to the one before; after a refusal none is sent.
    round[slotIndex] = slotIndex ? round[slotIndex - 1].then(d => d?.ok && send()) : send()

    /* The card that was taken is about to unmount, and with it the deck's only
       tab stop — leaving a keyboard user on <body> with no way back in. The
       card behind it slides into the vacated seat, so the tab stop stays at
       that seat, and if the pick came from the keyboard the focus follows it.
       Only then: a mouse or a finger did not ask for a focus ring on the next
       card, and after the last pick there is nothing left to move to. */
    restoreFocusRef.current = !!byKeyboard && slotIndex < POSITION_COUNT - 1
    setFocusSeatIndex(i => Math.max(0, Math.min(i, remaining.length - 2)))
    setRemaining(prev => prev.filter(c => c.id !== card.id))

    if (reducedMotion || !el || !target) {
      land(slotIndex, round)
      return
    }

    /* FLIP: the card is measured where the hand left it and animated to the
       slot, so the card that lands is visibly the card that was touched.
       Measured by centre, not by corner — getBoundingClientRect on a tilted
       card returns its bounding box, which is wider than the card itself. */
    const from = el.getBoundingClientRect()
    const to = target.getBoundingClientRect()
    const w = el.offsetWidth
    const h = el.offsetHeight
    setFlight({
      slotIndex, round, w, h,
      rot: parseFloat(getComputedStyle(el).getPropertyValue('--seat-rot')) || 0,
      from: { cx: from.left + from.width / 2, cy: from.top + from.height / 2 },
      to: { cx: to.left + to.width / 2, cy: to.top + to.height / 2, scale: to.width / w },
    })
  }, [phase, flight, reducedMotion, land, lift, readingId, deck, remaining.length])

  useLayoutEffect(() => {
    if (!flight || !flyerRef.current) return
    const { from, to, rot, w, h, slotIndex, round } = flight
    const place = (cx, cy) => `translate(${cx - w / 2}px, ${cy - h / 2}px)`
    const anim = flyerRef.current.animate([
      { transform: `${place(from.cx, from.cy)} rotate(${rot}deg) scale(1)` },
      // A shallow rise between the two, so the card travels over the cloth
      // rather than sliding along it.
      {
        offset: 0.5,
        transform: `${place((from.cx + to.cx) / 2, (from.cy + to.cy) / 2 - 46)}`
          + ` rotate(${rot * 0.35}deg) scale(${(1 + to.scale) / 2 * 1.06})`,
      },
      { transform: `${place(to.cx, to.cy)} rotate(0deg) scale(${to.scale})` },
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

  useEffect(() => {
    if (!restoreFocusRef.current) return
    restoreFocusRef.current = false
    deckElRef.current?.querySelector(`[data-seat="${focusSeatIndex}"]`)?.focus()
  }, [remaining, focusSeatIndex])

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

  // ── Keyboard: one roving stop for the whole deck ────────────
  const focusSeat = useCallback((flatIndex) => {
    const el = deckElRef.current?.querySelector(`[data-seat="${flatIndex}"]`)
    if (el) { setFocusSeatIndex(flatIndex); el.focus() }
  }, [])

  const onDeckKeyDown = useCallback((e) => {
    if (phase !== 'choosing') return
    const total = remaining.length
    if (!total) return
    const perRow = Math.ceil(total / rowCount)
    const cur = focusSeatIndex
    const go = (n) => { e.preventDefault(); focusSeat(Math.max(0, Math.min(total - 1, n))) }

    if (e.key === 'ArrowRight') go(cur + 1)
    else if (e.key === 'ArrowLeft') go(cur - 1)
    else if (e.key === 'ArrowDown') go(cur + perRow)
    else if (e.key === 'ArrowUp') go(cur - perRow)
    else if (e.key === 'Home') go(0)
    else if (e.key === 'End') go(total - 1)
  }, [phase, remaining.length, rowCount, focusSeatIndex, focusSeat])

  // ── Pointer: one raised card, for mouse and finger alike ───
  /* The card under the hand rises and its neighbours part (lib/tarotFan).
     Nothing comes up unless a card can still be taken. Written straight to
     the elements — no re-render per move. */
  const raise = (el) => lift(
    phase === 'choosing' && picksRef.current.length < POSITION_COUNT ? el : null,
    !reducedMotion)

  const cardUnder = (rowEl, x) => {
    const r = rowEl.getBoundingClientRect()
    return rowEl.children[cardAt(x, r.left, r.width, cardWidth, rowEl.children.length)]
  }

  // Pointer events, not mouse events and not :hover: after a tap iOS leaves
  // both on whatever ends up under the finger, and that card would hang.
  const onDeckPointerOver = (e) => {
    if (e.pointerType === 'mouse') raise(e.target.closest('.tarot__card'))
  }

  /* A finger raises the card it presses, carries the raise along as it slides
     sideways (vertical is the page's scroll: touch-action), and lowers it on
     release. Aiming at a 20px sliver is an unfair ask, so a press that misses
     every card counts for the one showing at that x. */
  const onDeckPointerDown = (e) => {
    const rowEl = e.target.closest('.tarot__row')
    const el = rowEl && e.pointerType !== 'mouse' && (e.target.closest('.tarot__card') || cardUnder(rowEl, e.clientX))
    touchRef.current = rowEl && { row: rowEl, x: e.clientX, y: e.clientY, el, slid: false }
    if (el) raise(el)
  }
  const onDeckPointerMove = (e) => {
    const g = touchRef.current
    if (!g || !e.buttons) return
    // Either axis: a mouse dragged up or down a card is no more a click than
    // one dragged along the row.
    if (!g.slid && Math.hypot(e.clientX - g.x, e.clientY - g.y) < SLIDE_PX) return
    g.slid = true
    if (g.el) raise(cardUnder(g.row, e.clientX))    // a mouse's raise follows pointerover
  }
  const onDeckPointerUp = (e) => {
    if (e.pointerType !== 'mouse') raise(null)
  }

  /* Taking is a click, never a press: a press may be the start of a scroll or
     of a slide. A finger takes the card it pressed — by release that card has
     risen and the point under the finger may be a neighbour. A mouse takes
     the card under it, or the one at that x if it misses. Neither takes
     anything after a slide: a drag ends in a click on whatever both ends
     share, here the row. */
  const onDeckClick = (e) => {
    const g = e.detail ? touchRef.current : null      // detail 0: the keyboard
    touchRef.current = null
    if (g?.slid) return
    const rowEl = e.target.closest('.tarot__row')
    const el = g?.el || rowEl && (e.target.closest('.tarot__card') || cardUnder(rowEl, e.clientX))
    const card = el && deck.find(c => String(c.id) === el.dataset.cardId)
    if (card) takeCard(card, el, !e.detail && el === document.activeElement)
  }

  if (!deckLoad.data) {
    return (
      <div className="tarot">
        <div className="tarot__inner"><LoadState of={deckLoad} /></div>
      </div>
    )
  }

  const chosen = slots.filter(Boolean).length
  const nextPosition = positions[chosen]
  /* The deck leads until the cards are chosen, then it has to get out of the
     way: three cards face up are the page now, and 75 face-down ones are the
     brightest thing on it. So it gathers itself back into a pile and dims —
     which also leaves it where the next shuffle starts. */
  const deckState =
    phase === 'ready' ? 'stacked'
      : phase === 'shuffling' ? 'shuffling'
        : phase === 'choosing' ? 'open'
          : 'gathered'

  const instruction = {
    // The whole instruction is here, above the button, so that by the time
    // you reach "Start" you have already done the part that matters.
    ready: {
      lead: t('tarot.page.readyLead'),
      sub: t('tarot.page.readySub'),
    },
    shuffling: { lead: t('tarot.page.shufflingLead'), sub: '' },
    choosing: {
      lead: chosen === 0
        ? t('tarot.page.takeThree')
        : t('tarot.page.toGo', { n: POSITION_COUNT - chosen }),
      sub: nextPosition
        ? t('tarot.page.nextIs', { pos: pick(nextPosition, lang) })
        : '',
    },
    // The cards are worth looking at properly, and nothing else on the page
    // says so — the slot is small enough to read as finished.
    done: { lead: t('tarot.page.doneLead'), sub: t('tarot.page.doneSub') },
    // Three down and the count has nothing left to say, so the line moves on
    // without waiting for the last card to turn.
  }[phase === 'choosing' && chosen === POSITION_COUNT ? 'done' : phase]

  return (
    <div className="tarot">
      <div className="tarot__inner">
        <div className="tarot-night tarot-table">
          <div className="tarot__head">
            <div>
              <h1 className="tarot__title"><PageIcon icon={pageIcon('/tarot')} inline />{t('tarot.page.title')}</h1>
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

          {/* Live, because during the choosing phase this line is the only place
              the count of cards left to take is reported. */}
          <div className="tarot__instruction" aria-live="polite">
            <p className="tarot__instruction-lead">{instruction.lead}</p>
            <p className="tarot__instruction-sub">{instruction.sub}</p>
          </div>

          {/* The deck. Face-down cards carry no information, so the whole thing
              is one labelled group rather than 78 announcements. */}
          <div
            ref={deckElRef}
            className={`tarot__deck tarot__deck--${deckState}`}
            style={{
              '--card-w': `${cardWidth.toFixed(1)}px`,
              '--card-h': `${(cardWidth * CARD_RATIO).toFixed(1)}px`,
              '--rows': rowCount,
              // The rows must not separate before the last staggered card has
              // finished arriving, so they wait out the whole stagger tail.
              '--tail': `${deck.length * RIFFLE_STAGGER_MS}ms`,
            }}
            role={phase === 'choosing' ? 'group' : undefined}
            aria-label={phase === 'choosing'
              ? t('tarot.page.deckAria', { n: remaining.length })
              : undefined}
            onKeyDown={onDeckKeyDown}
            onPointerOver={onDeckPointerOver}
            onPointerLeave={() => raise(null)}
            onPointerDown={onDeckPointerDown}
            onPointerMove={onDeckPointerMove}
            onPointerUp={onDeckPointerUp}
            onPointerCancel={onDeckPointerUp}
            onClick={onDeckClick}
          >
            {rows.map((row, r) => (
              <div
                className="tarot__row"
                key={r}
                style={{ '--r': r }}
              >
                {row.map((card, i) => {
                  const seat = seats.get(card.id)
                  if (!seat) return null
                  return (
                    <button
                      type="button"
                      key={card.id}
                      data-seat={seat.flat}
                      data-card-id={card.id}
                      className="tarot__card"
                      style={{
                        ...seat,
                        '--i': seat.flat,
                        '--jitter': `${jitter(seat.flat, 2.6).toFixed(2)}deg`,
                        '--stack-y': `${(-seat.flat * 0.13).toFixed(2)}px`,
                        '--split-x': `${seat.flat < deck.length / 2 ? -78 : 78}px`,
                      }}
                      tabIndex={phase === 'choosing' && seat.flat === focusSeatIndex ? 0 : -1}
                      disabled={phase !== 'choosing'}
                      aria-label={t('tarot.page.takeCardAria', { i: i + 1, r: r + 1 })}
                      onFocus={() => setFocusSeatIndex(seat.flat)}
                    />
                  )
                })}
              </div>
            ))}
          </div>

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
            {phase === 'choosing' ? (
              /* Quiet, because the instruction above is what you should be
                 reading — but someone who changed their mind after one card
                 should not have to reload the page to start over. */
              <button type="button" className="tarot__btn tarot__btn--quiet" onClick={shuffle}>
                {t('tarot.page.startOver')}
              </button>
            ) : (
              <button
                type="button"
                className="tarot__btn"
                onClick={shuffle}
                disabled={phase === 'shuffling'}
              >
                {phase === 'shuffling' ? t('tarot.page.shufflingBtn')
                  : phase === 'ready' ? t('tarot.page.start')
                    : t('tarot.page.askAgain')}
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
            transform: `translate(${flight.from.cx - flight.w / 2}px, ${flight.from.cy - flight.h / 2}px)`
              + ` rotate(${flight.rot}deg)`,
          }}
        />
      )}
    </div>
  )
}
