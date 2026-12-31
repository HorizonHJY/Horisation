import { useEffect, useSyncExternalStore } from 'react'
import { api } from '../api'

/* The signed-in member's own cat, for the shell. Asked for once per page
   load, and after a failure once more on the next page; the pet page writes every change here. */
let mine = { owner: null, pet: null }
const listeners = new Set()
const subscribe = (fn) => { listeners.add(fn); return () => listeners.delete(fn) }

const read = () => mine

export function setMyPet(owner, pet) {
  mine = { owner, pet }
  listeners.forEach(fn => fn())
}

export function useMyPet(username, pathname) {
  const { owner, pet } = useSyncExternalStore(subscribe, read, read)
  useEffect(() => {
    if (!username || mine.owner === username) return
    setMyPet(username, null)
    const asked = mine
    api.get('/api/pet/me').then(d => { if (mine === asked) setMyPet(d.ok ? username : null, d.pet || null) })
  }, [username, pathname])
  return owner === username ? pet : null
}
