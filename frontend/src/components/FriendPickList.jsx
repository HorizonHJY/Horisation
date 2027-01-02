import React, { useEffect, useState } from 'react'
import { api } from '../api'
import { useI18n } from '../i18n'
import { SearchBox } from './ModuleShell'

/* Pick several of your friends from a list. It reads `/api/friends/list`,
   shows each friend's name for me (my remark, else their display name) with an
   avatar and hands the chosen ones to the caller as `{ username, name, remark }`,
   where `name` is always the display name, for text others read; what "adding"
   means is the caller's business (the poker scorer seats them as players).
   Styles are the bill friend picker's `.bill-friends__*`, and the loading / error / pick / add copy is the bill's too, so the two
   pickers read the same. `BillMembersPanel` still has its own picker: it
   mixes in share-link accounts and reports per-person refusals from the
   server; moving it onto this list is a follow-up.

   The search box finds a remark or a display name. With several picks, one the
   search hides still counts, and the button says how many. `single` picks one
   friend, and a new search drops the pick, so nobody out of view is chosen; `action`
   replaces the bill's button label.

   Never the username: a username is a login, not a label. A blank display
   name reads as a neutral "member". */
export const friendLabel = (f, fallback) =>
  ((f?.display_name_raw ?? f?.display_name) || '').trim() || fallback

/** The search box and the rows it finds (`children`), out of `total`. */
export function PickRows({ legend, query, onSearch, placeholder, total, children }) {
  const { t } = useI18n()
  return (
    <fieldset className="bill-friends__pick">
      {legend && <legend className="bill-friends__legend">{legend}</legend>}
      <SearchBox value={query} onChange={onSearch} placeholder={placeholder} />
      <ul className="bill-friends__list" style={{ '--rows': total }}>
        {children.length ? children : <li className="bill-friends__none"><span role="status">{t('friends.chats.noMatch')}</span></li>}
      </ul>
    </fieldset>
  )
}

export default function FriendPickList({
  id, taken = [], max = Infinity, single = false, action, busy = false, emptyText, hint, onAdd, onClose,
}) {
  const { t } = useI18n()
  const [friends, setFriends] = useState([])
  const [selected, setSelected] = useState([])          // usernames, in the order picked
  const [query, setQuery] = useState('')
  const [state, setState] = useState('loading')         // loading | ready | error

  /* Mounted only while open, so every open reads the list again. */
  useEffect(() => {
    let cancelled = false
    api.get('/api/friends/list').then(d => {
      if (cancelled) return
      if (d.ok) { setFriends(d.friends || []); setState('ready') }
      else setState('error')
    })
    return () => { cancelled = true }
  }, [])

  const eligible = friends.filter(f => !taken.includes(f.username))
  const nameOf = f => friendLabel(f, t('common.member'))
  const shown = eligible.filter(f => [f.remark, nameOf(f)].some(n => n?.toLowerCase().includes(query.trim().toLowerCase())))
  const chosen = selected.map(u => eligible.find(f => f.username === u)).filter(Boolean)
  const full = chosen.length >= max

  const search = (text) => { setQuery(text); if (single) setSelected([]) }
  const toggle = (username) => setSelected(prev => (single ? [username] : prev.includes(username)
    ? prev.filter(u => u !== username) : [...prev, username]))

  return (
    <div className="bill-friends__panel" id={id}>
      {state === 'loading' && <p className="bill-friends__msg" role="status">{t('bill.members.friendsLoading')}</p>}
      {state === 'error' && <p className="bill-friends__msg" role="alert">{t('bill.members.friendsError')}</p>}
      {state === 'ready' && eligible.length === 0 && <p className="bill-friends__msg" role="status">{emptyText}</p>}
      {state === 'ready' && eligible.length > 0 && (
        <PickRows legend={!single && t('bill.members.pickFriends')} query={query} onSearch={search}
                  placeholder={t('friends.searchFriends')} total={eligible.length}>
          {shown.map(f => {
            const on = selected.includes(f.username)
            return (
              <li key={f.username}>
                <label className="bill-friends__row">
                  <input type={single ? 'radio' : 'checkbox'} name={single ? 'friend' : undefined} checked={on}
                         disabled={!on && full} onChange={() => toggle(f.username)} />
                  <img className="bill-friends__avatar" src={f.avatar_url || '/avatars/fox.svg'} alt="" />
                  <span className="bill-friends__name">{f.remark || nameOf(f)}</span>
                </label>
              </li>
            )
          })}
        </PickRows>
      )}
      {hint && <p className="bill-friends__hint">{hint}</p>}
      <div className="bill-friends__actions">
        <button type="button" className="btn btn-outline-secondary" onClick={onClose}>{t('common.cancel')}</button>
        <button type="button" className="btn btn-primary" disabled={busy || !chosen.length}
                onClick={() => onAdd(chosen.map(f => ({ username: f.username, name: nameOf(f), remark: f.remark })))}>
          {action || (chosen.length ? t('bill.members.addSelected', { n: chosen.length }) : t('bill.members.add'))}
        </button>
      </div>
    </div>
  )
}
