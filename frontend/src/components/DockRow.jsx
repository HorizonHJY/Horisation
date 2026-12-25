import React, { useEffect, useRef } from 'react'
import DockItem from './DockItem'

export const ROW_FIT = 5   // more pages than this and the row scrolls

const calm = () => window.matchMedia('(prefers-reduced-motion: reduce)').matches

/**
 * Layout B: every page has a fixed place. Up to five share the bar; from six
 * on the row scrolls sideways (native scrolling) and the current page is
 * brought to the middle, as far as the ends of the row allow.
 */
export default function DockRow({ items, activeIndex, counts, away, onPick }) {
  const row = useRef(null)
  const placed = useRef(false)
  const scrolls = items.length > ROW_FIT

  useEffect(() => {
    const el = row.current
    if (!scrolls || !el) return
    const slot = el.querySelectorAll('.glass-dock__item')[activeIndex]
    if (!slot) return
    const bar = el.getBoundingClientRect(), box = slot.getBoundingClientRect()
    const left = el.scrollLeft + (box.left + box.width / 2) - (bar.left + bar.width / 2)
    // In place on the first draw and while out of sight; otherwise glide.
    el.scrollTo({ left, behavior: placed.current && !away && !calm() ? 'smooth' : 'auto' })
    placed.current = true
  }, [activeIndex, away, scrolls, items.length])

  return (
    <div ref={row} className={`glass-dock__track glass-dock__row${scrolls ? ' is-scroll' : ''}`}>
      <div className="glass-dock__line">
        <span className="glass-dock__thumb" aria-hidden="true" style={{ transform: `translateX(${activeIndex * 100}%)` }} />
        {items.map((item, i) => (
          <DockItem
            key={item.to}
            item={item}
            active={i === activeIndex}
            count={counts[item.to] || 0}
            onClick={onPick && ((e) => onPick(i, e))}
          />
        ))}
      </div>
    </div>
  )
}
