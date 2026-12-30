import { useEffect, useSyncExternalStore } from 'react'
import { api } from '../api'

/* The signed-in member's own cat, for the shell. Asked for once per sign-in;
   the pet page writes every change here, so the shell never asks again. */
let mine = { owner: null, pet: null }
const listeners = new Set()
const subscribe = (fn) => { listeners.add(fn); return () => listeners.delete(fn) }

const read = () => mine

export function setMyPet(owner, pet) {
  mine = { owner, pet }
  listeners.forEach(fn => fn())
}

export function useMyPet(username) {
  const { owner, pet } = useSyncExternalStore(subscribe, read, read)
  useEffect(() => {
    if (!username || mine.owner === username) return
    setMyPet(username, null)
    const asked = mine
    api.get('/api/pet/me').then(d => { if (d.ok && d.pet && mine === asked) setMyPet(username, d.pet) })
  }, [username])
  return owner === username ? pet : null
}
