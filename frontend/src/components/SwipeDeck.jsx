import React, { forwardRef, useEffect, useImperativeHandle, useRef, useState } from 'react'
import { Link } from 'react-router-dom'
import { Heart, X } from 'lucide-react'
import FramedPhoto from './FramedPhoto'
import SellerAvatar from './SellerAvatar'
import { useI18n } from '../i18n'
import { DELIVERY_CODES, RAIL_SLOT_CODES, enumLabel } from '../lib/marketEnums'
import { DELIVERY_ICON } from '../lib/marketFilters'
import { THROW_RATIO, throwDecision } from '../lib/swipe'
import './SwipeDeck.css'

/** One listing as a card face: the photo, then price, title and who sells it.
 *  The slot tag shows only on the rail's three picks; the description only
 *  where the stack lays the card on its side. */
export function SwipeFace({ item }) {
  const { t, fmt } = useI18n()
  const src = item.images?.[0]?.url
  const name = item.seller_display || t('common.member')
  const [frame, setFrame] = useState()      // the photo box's width / height, once laid out
  const [failed, setFailed] = useState()    // the src that did not load: deleted from storage, or offline
  return (
    <div className="swipe-face">
      <div className="swipe-face__photo" ref={el => el?.offsetHeight && setFrame(el.offsetWidth / el.offsetHeight)}>
        {src && failed !== src
          ? <FramedPhoto src={src} alt="" frame={frame} draggable={false} onError={() => setFailed(src)} />
          : <i className="fas fa-image placeholder-icon" aria-hidden="true" />}
        {RAIL_SLOT_CODES.includes(item.slot) && (
          <span className="swipe-face__slot home-tag">{enumLabel(t, 'railSlot', item.slot)}</span>
        )}
      </div>
      <div className="swipe-face__body">
        <div className="swipe-face__price">
          {fmt.money(item.price)}
          {item.original_price > item.price && <s>{fmt.money(item.original_price)}</s>}
        </div>
        <h3 className="swipe-face__title">{item.title}</h3>
        <p className="swipe-face__desc">{item.description}</p>
        <div className="swipe-face__meta">
          <span className="swipe-face__seller">
            <SellerAvatar username={item.seller_username} displayName={name} avatarUrl={item.seller_avatar} size={24} />
            <span>{name}</span>
          </span>
          <span className="swipe-face__tags">
            <span className="swipe-face__tag home-tag">{enumLabel(t, 'condition', item.condition)}</span>
            {DELIVERY_CODES.filter(code => item[`${code}_available`]).map(code => (
              <span key={code} className="swipe-face__tag home-tag">
                <i className={`fas ${DELIVERY_ICON[code]}`} aria-hidden="true" />{enumLabel(t, 'delivery', code)}
              </span>
            ))}
          </span>
        </div>
      </div>
    </div>
  )
}

const Badges = () => (
  <>
    <span className="swipe-badge swipe-badge--like" aria-hidden="true"><Heart size={28} fill="currentColor" /></span>
    <span className="swipe-badge swipe-badge--nope" aria-hidden="true"><X size={28} strokeWidth={3} /></span>
  </>
)

const pose = ({ dx, dy, rot }) => `translate3d(${dx}px, ${dy}px, 0) rotate(${rot}deg)`
const REST = { dx: 0, dy: 0, rot: 0, vx: 0 }

/**
 * The stack: the top card and the next two under it, each a real listing.
 *
 * Draggable (no `to`): the top card follows the pointer, and past 28% of its
 * width or on a flick it leaves; `onSwipe(item, 'left' | 'right')` then runs
 * at once and the caller drops the item from `items`. `canSwipe(item, dir)`
 * returning false springs it back. The ref's `swipe(dir)` does the same for a
 * button or a key, its `focus()` moves the focus to the top card. A tap opens
 * the listing.
 *
 * Still (`to` given): nothing moves, every card is a link to `to` carrying
 * the top card's id as `state.top`, and two more show so the home page can
 * fan them out.
 *
 * While dragging, the pose is written to CSS variables on the root, so no
 * move renders React.
 */
const SwipeDeck = forwardRef(function SwipeDeck({ items, onSwipe, canSwipe, to, className = '' }, ref) {
  const { t, fmt } = useI18n()
  const root = useRef(null)
  const drag = useRef(null)
  const dragged = useRef(false)
  const thrown = useRef(new Set())    // left the deck, the caller's `items` not yet updated
  const seq = useRef(0)
  const [leaving, setLeaving] = useState([])
  const shown = items.filter(i => !thrown.current.has(i.id))

  useEffect(() => {
    thrown.current.forEach(id => items.some(i => i.id === id) || thrown.current.delete(id))
  }, [items])
  // The two under the top card are in the page; fetch the one after them.
  const upcoming = shown[3]?.images?.[0]?.url
  useEffect(() => { if (upcoming) new Image().src = upcoming }, [upcoming])

  const setPose = ({ dx, dy, rot }) => {
    const p = Math.min(1, Math.abs(dx) / (root.current.offsetWidth * THROW_RATIO))
    const vars = { '--dx': `${dx}px`, '--dy': `${dy}px`, '--rot': `${rot}deg`, '--p': p, '--like': dx > 0 ? p : 0, '--nope': dx < 0 ? p : 0 }
    Object.entries(vars).forEach(([k, v]) => root.current.style.setProperty(k, v))
  }

  // `id`: the card that was dragged. The top card can change under a drag.
  const swipe = (dir, from = REST, id) => {
    const item = items.find(i => !thrown.current.has(i.id))
    if (!item || (id && item.id !== id) || (canSwipe && !canSwipe(item, dir))) return setPose(REST)
    thrown.current.add(item.id)
    const sign = dir === 'right' ? 1 : -1
    const far = root.current.offsetWidth * 1.6
    const ms = Math.round(Math.max(160, Math.min(420, (far - Math.abs(from.dx)) / Math.max(Math.abs(from.vx), 1.2))))
    setLeaving(l => [...l, {
      key: seq.current++, item, dir, ms,
      from: pose(from), to: pose({ dx: sign * far, dy: from.dy * 2, rot: from.rot + sign * 16 }),
    }])
    setPose(REST)
    onSwipe(item, dir)
  }
  useImperativeHandle(ref, () => ({ swipe, focus: () => root.current.querySelector('.swipe-card--0')?.focus() }))

  const onPointerDown = (e) => {
    dragged.current = false
    const card = e.target.closest('.swipe-card--0')
    if (e.button !== 0 || !e.isPrimary || !card) return
    const box = card.getBoundingClientRect()
    drag.current = { id: e.pointerId, card, item: shown[0].id, x0: e.clientX, y0: e.clientY, x: e.clientX, t: e.timeStamp, vx: 0,
                     tilt: e.clientY > box.top + box.height / 2 ? -1 : 1, width: box.width }
  }
  const onPointerMove = (e) => {
    const d = drag.current
    if (!d || d.id !== e.pointerId) return
    const dx = e.clientX - d.x0, dy = e.clientY - d.y0
    if (!d.active) {
      if (!e.buttons) { drag.current = null; return }                    // let go outside the deck
      if (Math.hypot(dx, dy) < 8) return
      dragged.current = true
      if (Math.abs(dy) > Math.abs(dx)) { drag.current = null; return }   // a vertical move is the page's
      d.active = true
      d.card.setPointerCapture(d.id)
      root.current.classList.add('is-dragging')
    }
    const dt = e.timeStamp - d.t
    if (dt > 0) d.vx = d.vx * 0.4 + ((e.clientX - d.x) / dt) * 0.6
    d.x = e.clientX; d.t = e.timeStamp
    d.pose = { dx, dy: dy * 0.3, rot: (dx / d.width) * 14 * d.tilt, vx: d.vx }
    setPose(d.pose)
  }
  const onPointerEnd = (e) => {
    const d = drag.current
    if (!d || d.id !== e.pointerId) return
    drag.current = null
    if (!d.active) return
    root.current.classList.remove('is-dragging')
    const vx = e.timeStamp - d.t > 80 ? 0 : d.vx                         // held still, then let go: no flick
    const dir = e.type === 'pointerup' && throwDecision(d.pose.dx, vx, d.width)
    if (dir) swipe(dir, { ...d.pose, vx }, d.item)
    else setPose(REST)
  }
  // A drag never opens the listing. `detail` is 0 for a keyboard click.
  const onClickCapture = (e) => {
    if (dragged.current && e.detail) { e.preventDefault(); e.stopPropagation() }
    dragged.current = false
  }
  const handlers = to ? {} : { onPointerDown, onPointerMove, onPointerUp: onPointerEnd, onPointerCancel: onPointerEnd, onClickCapture }

  return (
    <div ref={root} className={`swipe-deck${to ? ' swipe-deck--still' : ''} ${className}`.trim()} data-nodrag {...handlers}>
      {shown.slice(0, to ? 5 : 3).map((item, depth) => (
        <Link
          key={item.id}
          to={to || `/market/l/${item.id}?from=rail`}
          state={to && { top: shown[0].id }}
          className={`swipe-card swipe-card--${depth}`}
          draggable={false}
          tabIndex={depth ? -1 : undefined}
          aria-hidden={depth ? 'true' : undefined}
          aria-label={t('market.rail.cardAria', { title: item.title, price: fmt.money(item.price) })}
        >
          <SwipeFace item={item} />
          <Badges />
        </Link>
      ))}
      {leaving.map(l => (
        <div
          key={l.key}
          className={`swipe-card swipe-card--leaving swipe-card--${l.dir}`}
          style={{ '--from': l.from, '--to': l.to, animationDuration: `${l.ms}ms` }}
          onAnimationEnd={() => setLeaving(all => all.filter(x => x !== l))}
          aria-hidden="true"
        >
          <SwipeFace item={l.item} />
          <Badges />
        </div>
      ))}
    </div>
  )
})

export default SwipeDeck
