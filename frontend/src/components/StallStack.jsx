import React, { useEffect, useRef, useState } from 'react'
import SwipeDeck from './SwipeDeck'

/** Today's shelf on the home page: the swipe stack, still, fanned out like a
 *  hand of cards, as one link to /market/swipe. `items` are the deck's
 *  listings, top first. The fan opens once when it first scrolls into view. */
export default function StallStack({ items }) {
  const box = useRef(null)
  const [seen, setSeen] = useState(typeof IntersectionObserver === 'undefined')
  useEffect(() => {
    if (seen) return undefined
    const io = new IntersectionObserver(([entry]) => {
      if (entry.isIntersecting) { setSeen(true); io.disconnect() }
    }, { threshold: 0.6 })
    io.observe(box.current)
    return () => io.disconnect()
  }, [])
  return (
    <div ref={box} className={`stall-stack${seen ? ' is-seen' : ''}`}>
      <SwipeDeck items={items} to="/market/swipe" />
    </div>
  )
}
