import React, { createContext, useCallback, useContext, useEffect, useRef, useState } from 'react'
import { api } from '../api'
import { useAuth } from '../App'
import { useSocketEvent } from './SocketProvider'

const AnnouncementsContext = createContext(null)
export const useAnnouncements = () => useContext(AnnouncementsContext)
export const announcementText = (row, field, lang) => row[`${field}_${lang}`] || row[`${field}_${lang === 'zh' ? 'en' : 'zh'}`] || ''

/** One snapshot shared by the global banner and Home, including unread dots. */
export default function AnnouncementsProvider({ children }) {
  const { user } = useAuth()
  const username = user?.username
  const [rows, setRows] = useState([])
  const [ready, setReady] = useState(false)   // the first answer is in
  const generation = useRef(0)
  const refresh = useCallback(async () => {
    const request = ++generation.current
    const data = await api.get('/api/announcements')
    if (request === generation.current && data.ok) setRows(data.announcements || [])
    setReady(true)
  }, [username])
  const clearUnread = useCallback((seenAt) => {
    ++generation.current // An older in-flight snapshot must not resurrect dismissed rows.
    setRows(current => current.map(row => ({ ...row,
      unread: Boolean(row.unread && seenAt && Date.parse(row.created_at) > Date.parse(seenAt)),
    })))
  }, [])
  const dismiss = async () => {
    clearUnread()
    const data = await api.post('/api/announcements/seen')
    if (data.ok) clearUnread(data.seen_at)
    else refresh()
  }
  useEffect(() => {
    setRows([])
    refresh()
    const visible = () => { if (document.visibilityState === 'visible') refresh() }
    document.addEventListener('visibilitychange', visible)
    return () => {
      ++generation.current
      document.removeEventListener('visibilitychange', visible)
    }
  }, [refresh])
  useSocketEvent('announcement_new', refresh)
  useSocketEvent('announcement_archived', refresh)
  useSocketEvent('connect', refresh)
  useSocketEvent('announcements_seen', payload => clearUnread(payload?.seen_at))
  return <AnnouncementsContext.Provider value={{ rows, ready, dismiss }}>{children}</AnnouncementsContext.Provider>
}
