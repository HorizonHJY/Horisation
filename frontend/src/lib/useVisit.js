import { useEffect, useState } from 'react'
import { useLocation, useNavigate } from 'react-router-dom'
import { api } from '../api'

/** Whose place this page shows, kept in the address (`?u=`) so a refresh and the
 *  back button work. Home to a friend is one step; friend to friend replaces that
 *  step, so back always leads home. `visiting` is null at home. */
export function useVisit(me) {
  const navigate = useNavigate()
  const { pathname, search, state } = useLocation()
  const u = new URLSearchParams(search).get('u')
  const visiting = u && u !== me ? u : null
  return {
    visiting,
    visit: username => navigate(`${pathname}?u=${encodeURIComponent(username)}`, visiting ? { replace: true, state } : { state: { fromHome: true } }),
    // Opened straight from an address there is no home step to go back to.
    goHome: () => (state?.fromHome ? navigate(-1) : navigate(pathname, { replace: true })),
  }
}

/** My private names for my friends, by username. Only `/api/friends/list` carries them. */
export function useFriendRemarks() {
  const [remarks, setRemarks] = useState({})
  useEffect(() => {
    let gone = false
    api.get('/api/friends/list').then(d => {
      if (!gone && d.ok) setRemarks(Object.fromEntries((d.friends || []).map(f => [f.username, f.remark])))
    })
    return () => { gone = true }
  }, [])
  return remarks
}
