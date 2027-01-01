import React, { useEffect, useRef, useState } from 'react'
import { ChevronLeft } from 'lucide-react'
import { usePageBack } from '../../components/BackButton'
import { PageHead } from '../../components/PageShell'
import { useI18n } from '../../i18n'
import { api } from '../../api'
import { throwDecision } from '../../lib/swipe'
import { turn } from '../../lib/todDeal'
import { breakLines, hang } from '../../lib/todLines'
import './table.css'

/* The table: a truth card above a dare card. Picking one turns it over and
   sends the other away; the seal on it turns it back for the next player.
   Dragging it left throws it away and turns up the next one. All sizes are in
   --u, 1/354 of the card's width (table.css). */

const KINDS = ['truth', 'dare']
const SWAPS = 3             // cards an 18+ table may throw away
const TURN = 850            // ms until a card lies face up, as in table.css
const RATE_CHANCE = 1 / 3   // of the finished cards ask for stars
const ART = import.meta.glob('./table/*.webp', { eager: true, import: 'default' })
const Pic = ({ name, className }) => <img className={className} src={ART[`./table/${name}.webp`]} alt="" draggable="false" />

/* The burning rope around a dare. It starts right of the tag and runs
   clockwise; GAP keeps both ends clear of it. */
const ROPE = 'M177 16H326A12 12 0 0 1 338 28V554A12 12 0 0 1 326 566H28A12 12 0 0 1 16 554V28A12 12 0 0 1 28 16Z'
const GAP = 34

function Fuse({ id, seconds, live }) {
  const { t } = useI18n()
  const [left, setLeft] = useState(seconds)
  const rope = useRef(null)
  const spark = useRef(null)

  useEffect(() => {
    if (!live) return
    const length = rope.current.getTotalLength()
    const end = Date.now() + TURN + seconds * 1000
    let n = 0
    const tick = () => {
      const rest = Math.min(seconds, Math.max(0, (end - Date.now()) / 1000))
      const at = GAP + (1 - rest / seconds) * (length - 2 * GAP)
      const { x, y } = rope.current.getPointAtLength(at)
      rope.current.style.strokeDasharray = `${length - at} ${length}`
      rope.current.style.strokeDashoffset = -at
      n += 1
      spark.current.setAttribute('transform', `translate(${x} ${y}) rotate(${n * 47}) scale(${.62 + (n % 3) * .08})`)
      setLeft(Math.ceil(rest))
      if (!rest) clearInterval(timer)
    }
    const timer = setInterval(tick, 80)
    tick()
    return () => clearInterval(timer)
  }, [live, seconds])

  return (
    <>
      <svg className="tod-fuse" viewBox="0 0 354 582" aria-hidden="true">
        <mask id={id} maskUnits="userSpaceOnUse" x="0" y="0" width="354" height="582">
          <path ref={rope} d={ROPE} fill="none" stroke="#fff" strokeWidth="12" />
        </mask>
        <image href={ART['./table/char.webp']} width="354" height="582" />
        <image href={ART['./table/fuse.webp']} width="354" height="582" mask={`url(#${id})`} />
        <g ref={spark} className="tod-spark">
          {left > 0 && <image href={ART['./table/spark.webp']} x="-28" y="-28" width="56" height="56" />}
        </g>
      </svg>
      <span className={'tod-tag' + (left ? '' : ' is-out')} role={left ? 'timer' : 'status'}
            aria-label={left ? t('games.truthOrDare.seconds', { n: left }) : t('games.truthOrDare.timeUp')}>
        <Pic name="tag" /><b>{left}</b>
      </span>
    </>
  )
}

/* One card in the hand. `state`: open, thrown (on its way out) or closed
   (turned back to its place). `canSwap` false: the drag only gives a little. */
function Card({ card, state, cue, canSwap, onSwap, onEmpty, onDone }) {
  const { t, lang } = useI18n()
  const root = useRef(null)
  const drag = useRef(null)
  const { id, kind, prompt, next } = card
  const open = state === 'open'

  useEffect(() => { root.current.focus({ preventScroll: true }) }, [])

  const slide = (dx) => {
    root.current.style.setProperty('--dx', dx)
    root.current.parentElement.style.setProperty('--pull', canSwap ? Math.min(1, Math.max(0, -dx / 150)) : 0)
  }
  const swap = () => { slide(drag.current?.dx || 0); root.current.parentElement.style.setProperty('--pull', 0); onSwap() }
  const down = (e) => {
    if (open && !e.button && !drag.current) drag.current = { finger: e.pointerId, x0: e.clientX, x: e.clientX, t: e.timeStamp, dx: 0, vx: 0 }
  }
  const move = (e) => {
    const d = drag.current
    if (d?.finger !== e.pointerId) return
    if (!e.buttons) { up(e); return }   // let go outside the card
    const dx = e.clientX - d.x0
    if (!d.on) {
      if (Math.abs(dx) < 8) return
      d.on = true
      root.current.setPointerCapture(e.pointerId)
      root.current.classList.add('is-held')
    }
    const dt = e.timeStamp - d.t
    if (dt > 0) d.vx = d.vx * .4 + ((e.clientX - d.x) / dt) * .6
    Object.assign(d, { x: e.clientX, t: e.timeStamp, dx })
    slide(canSwap && dx < 0 ? dx : Math.max(-44, Math.min(44, dx * .3)))
  }
  const up = (e) => {
    const d = drag.current
    if (d?.finger !== e.pointerId) return
    if (d.on) {
      root.current.classList.remove('is-held')
      const vx = e.timeStamp - d.t > 80 ? 0 : d.vx
      const thrown = e.type === 'pointerup' && throwDecision(d.dx, vx, root.current.offsetWidth) === 'left'
      if (thrown && canSwap) swap()
      else slide(0)
      if (thrown && !canSwap) onEmpty()
    }
    drag.current = null
  }

  return (
    <div ref={root} tabIndex={-1} role="group" aria-label={t(`games.truthOrDare.${kind}`)} aria-hidden={!open}
         className={`tod-hand tod-hand--${kind} is-${state}${cue ? ' is-cue' : ''}`}
         onPointerDown={down} onPointerMove={move} onPointerUp={up} onPointerCancel={up}
         onKeyDown={e => { if (open && e.key === 'ArrowLeft' && !e.repeat) { if (canSwap) swap(); else onEmpty() } }}>
      {next && <Pic name={`back-${kind}`} className="tod-rise" />}
      <div className={`tod-face${next ? ' is-next' : ''}`}>
        <Pic name={`front-${kind}`} className="tod-fill" />
        {prompt.timer && <Fuse id={`tod-rope-${id}`} seconds={prompt.timer} live={open} />}
        <Pic name={`mark-${kind}`} className="tod-mark" />
        <p className="tod-q" lang="zh" aria-live="polite">
          {breakLines(prompt.text).map((line, i) => {
            const [body, tail] = hang(line)
            return <span key={i}>{body}<i>{tail}</i></span>
          })}
        </p>
        <button className="tod-seal" disabled={!open} onClick={onDone} aria-label={t('common.done')}><Pic name={`seal-${kind}-${lang}`} /></button>
        <button className="tod-skip" disabled={!open} onClick={canSwap ? swap : onEmpty}>{t('games.truthOrDare.swap')}</button>
      </div>
    </div>
  )
}

/* Five stars on a ribbon across the card just finished. One tap saves them;
   picking the next card does without. */
function Stars({ kind, onRate }) {
  const { t } = useI18n()
  const [stars, setStars] = useState(0)
  return (
    <div className={`tod-ribbon tod-ribbon--${kind}${stars ? ' is-rated' : ''}`} role="group" aria-label={t('games.truthOrDare.rateQ')}>
      <Pic name="ribbon" className="tod-fill" />
      {[1, 2, 3, 4, 5].map(n => (
        <button key={n} className="tod-star" disabled={stars > 0} aria-label={t('games.truthOrDare.starLabel', { count: n, n })}
                onClick={() => { setStars(n); onRate(n) }}>
          <Pic name="star-off" />{n <= stars && <Pic name="star-on" />}
        </button>
      ))}
    </div>
  )
}

/* `game` is a ref that outlives the table: a change of level keeps the record
   of used prompts. `limited`: only SWAPS cards may be thrown away. `rated`
   holds the prompt ids already given stars. */
export default function Table({ pool, limited, rated, game, say, onBack }) {
  const { t, lang } = useI18n()
  const [open, setOpen] = useState(null)      // the kind lying face up
  const [hand, setHand] = useState([])        // the card in play, after the one just thrown
  const [spare, setSpare] = useState(SWAPS)
  const [swiped, setSwiped] = useState(false) // until then a card nudges left by itself
  const [asking, setAsking] = useState(null)  // the finished card that asks for stars
  const [shake, setShake] = useState(false)
  const lands = useRef({})
  const drawn = useRef(new Set())             // prompt ids the server has recorded
  const card = hand[hand.length - 1]
  usePageBack(onBack, 'games.truthOrDare.title')

  // Every picture is ready before the first card turns.
  useEffect(() => {
    for (const [path, url] of Object.entries(ART)) {
      if (!path.endsWith(lang === 'zh' ? '-en.webp' : '-zh.webp')) new Image().src = url
    }
  }, [lang])

  // The open card takes the focus (see Card) and hands it back here.
  useEffect(() => { if (card && !open) lands.current[card.kind].focus({ preventScroll: true }) }, [open])

  const draw = (kind, thrown) => {
    const { game: after, prompt, reshuffled } = turn(game.current, pool, kind)
    if (!prompt) return
    game.current = after
    if (reshuffled) say(t('games.truthOrDare.reshuffled', { kind: t(`games.truthOrDare.${kind}`) }))
    setHand([...(thrown ? [thrown] : []), { id: after.seen.length, kind, prompt, next: !!thrown }])
    setOpen(kind)
    setAsking(null)
    api.post('/api/tod/draw', { prompt_id: prompt.id }).then(d => { if (d.ok) drawn.current.add(prompt.id) })
  }
  const swap = () => { setSwiped(true); setSpare(n => n - 1); draw(open, card) }
  const done = () => {
    setOpen(null)
    const { id } = card.prompt
    if (drawn.current.has(id) && !rated.current.has(id) && Math.random() < RATE_CHANCE) setAsking(card)
  }
  const rate = async (rating) => {
    const id = asking.prompt.id
    lands.current[asking.kind].focus({ preventScroll: true })   // the stars are leaving
    const d = await api.post('/api/tod/rate', { prompt_id: id, rating })
    if (!d.ok) { say(d.error || t('games.truthOrDare.rateFailed')); return }
    rated.current.add(id)
    if (d.xp_awarded) say(t('games.truthOrDare.recorded'))
  }

  return (
    <div className="tod-page tod-table page-shell page-shell--narrow">
      <PageHead title={t('games.truthOrDare.title')} actions={(
        <button className="back-button back-on-desktop" onClick={onBack}
                aria-label={t('shell.backTo', { page: t('games.truthOrDare.title') })}>
          <span className="back-button__disc"><ChevronLeft size={20} aria-hidden="true" /></span>
        </button>
      )} />

      <div className="tod-stack">
        {limited && (
          <div className={`tod-spares${shake ? ' is-empty' : ''}`} role="img" onAnimationEnd={() => setShake(false)}
               aria-label={t('games.truthOrDare.swapsLeft', { count: spare, n: spare })}>
            {Array.from({ length: SWAPS }, (_, i) => (
              <span key={i} className={i >= spare ? 'is-spent' : i === spare - 1 ? 'is-top' : ''}>
                <Pic name="ghost" /><Pic name="ghost-dark" /><Pic name="spare" />
              </span>
            ))}
          </div>
        )}

        {KINDS.map(kind => (
          <button key={kind} ref={el => { lands.current[kind] = el }} aria-hidden={!!open} tabIndex={open ? -1 : 0}
                  className={`tod-land tod-land--${kind}${open === kind ? ' is-turned' : open ? ' is-away' : ''}`}
                  aria-label={t(kind === 'truth' ? 'games.truthOrDare.flipTruth' : 'games.truthOrDare.flipDare')}
                  onClick={() => { if (!open) draw(kind) }}>
            <Pic name={`card-${kind}`} className="tod-fill" />
            <Pic name={`title-${kind}-${lang}`} className="tod-title" />
          </button>
        ))}

        {/* What is left to throw: two backs under the card, fewer once an 18+ table runs out. */}
        {[0, 1].map(i => (
          <Pic key={i} name={`back-${card?.kind || 'truth'}`} className={`tod-pile tod-pile--${i}${open && (!limited || i < spare) ? ' is-out' : ''}`} />
        ))}
        {hand.map(c => (
          <Card key={c.id} card={c} state={c !== card ? 'thrown' : open ? 'open' : 'closed'}
                cue={!swiped} canSwap={!limited || spare > 0}
                onSwap={swap} onEmpty={() => setShake(true)} onDone={done} />
        ))}
        {asking && <Stars key={asking.id} kind={asking.kind} onRate={rate} />}
      </div>
    </div>
  )
}
