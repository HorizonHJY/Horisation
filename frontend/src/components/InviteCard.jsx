import React, { useEffect, useState } from 'react'
import { Link } from 'react-router-dom'
import { api } from '../api'

/** How the invited place is now: asked when the card is shown and when the page
 *  is back in view. `read` turns the answer into a state, '' until there is one.
 *  No `url`: nothing to ask. */
export function useInviteState(url, read, goneCode) {
  const [state, setState] = useState('')
  useEffect(() => {
    if (!url) return undefined
    let live = true
    const ask = async () => {
      if (document.visibilityState !== 'visible') return
      const d = await api.get(url)
      if (!live) return
      if (d.ok) setState(read(d))
      else if (d.code === goneCode) setState('gone')
      else setState(s => s || 'join')           // no answer: let the place itself say
    }
    ask()
    document.addEventListener('visibilitychange', ask)
    return () => { live = false; document.removeEventListener('visibilitychange', ask) }
  }, [url])   // eslint-disable-line react-hooks/exhaustive-deps
  return state
}

/** An invite in a chat: what it is for and the one thing a tap does now. With
 *  `to` the whole card is the link; without it, and with an `act`, it is over. */
export default function InviteCard({ to, art, title, sub, act }) {
  const body = (
    <>
      {art}
      <span className="invite-card__text"><b>{title}</b>{sub}</span>
      <span className="invite-card__act">{act}</span>
    </>
  )
  return to
    ? <Link className="invite-card" to={to}>{body}</Link>
    : <div className={`invite-card${act ? ' is-over' : ''}`}>{body}</div>
}
