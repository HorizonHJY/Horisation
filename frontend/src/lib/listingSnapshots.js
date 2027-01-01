import { useEffect, useState } from 'react'
import { api } from '../api'

// What a listing in the chat is *now* (a card in the history is the moment it
// was sent). One copy per listing, shared by every card and the deal bar, so a
// change made from one of them shows on all.
const FRESH_MS = 3_000           // only so that cards mounting together ask once
const snapshots = new Map()      // id -> { listing, at }
const readers = new Set()

/** The server just answered with this listing. */
export function publishListing(id, listing) {
  snapshots.set(id, { listing, at: Date.now() })
  readers.forEach(fn => fn())
  return snapshots.get(id)
}

/** Ask again; what is shown stays until the answer is in. */
export async function refreshListing(id) {
  const mine = publishListing(id, snapshots.get(id)?.listing || null)
  const d = await api.get(`/api/market/listings/${encodeURIComponent(id)}?track=0`)
  // A newer answer may have landed meanwhile; an old one must not undo it.
  // No answer (offline) is not "gone".
  if (snapshots.get(id) === mine) publishListing(id, d.ok ? d.listing : d.status === 404 ? null : mine.listing)
}

/** ids -> the listings known so far (null while unknown or gone), in the same order. */
export function useListings(ids) {
  const [, bump] = useState(0)
  useEffect(() => {
    const fn = () => bump(n => n + 1)
    readers.add(fn)
    return () => readers.delete(fn)
  }, [])
  const key = ids.join(' ')
  useEffect(() => {
    const load = () => {
      if (document.visibilityState === 'hidden') return
      for (const id of key.split(' ').filter(Boolean)) {
        const known = snapshots.get(id)
        if (!known || Date.now() - known.at > FRESH_MS) refreshListing(id)
      }
    }
    load()
    document.addEventListener('visibilitychange', load)     // back to the app: it may have sold meanwhile
    return () => document.removeEventListener('visibilitychange', load)
  }, [key])
  return ids.map(id => snapshots.get(id)?.listing || null)
}
