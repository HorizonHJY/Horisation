import React, { useEffect, useRef, useState } from 'react'
import SwipeDeck from './SwipeDeck'

const OPEN = 0.6   // how much of the stack is on screen when it opens
const FOLD = 0.5   // and when it folds; the gap keeps a resting finger from flipping it

/** Today's picks on the home page: the swipe stack, still, fanned out like a
 *  hand of cards, as one link to /market/swipe. `items` are the deck's
 *  listings, top first. The fan opens when it scrolls into view and folds when
 *  it leaves at the bottom, back up the page; leaving at the top keeps it open. */
export default function StallStack({ items }) {
  const box = useRef(null)
  const [seen, setSeen] = useState(typeof IntersectionObserver === 'undefined')
  useEffect(() => {
    if (seen) return undefined
    const io = new IntersectionObserver(entries => {
      const { intersectionRatio: shown, boundingClientRect } = entries.pop()
      if (shown >= OPEN) setSeen(true)
      else if (shown < FOLD && boundingClientRect.top > 0) setSeen(false)
    }, { threshold: [FOLD, OPEN] })
    io.observe(box.current)
    return () => io.disconnect()
  }, [])
  return (
    <div ref={box} className={`stall-stack${seen ? ' is-seen' : ''}`}>
      <SwipeDeck items={items} to="/market/swipe" />
    </div>
  )
}
