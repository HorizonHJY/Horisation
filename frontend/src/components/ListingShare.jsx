import React, { useEffect, useState } from 'react'
import { createPortal } from 'react-dom'
import { Link } from 'react-router-dom'
import { Tag } from 'lucide-react'
import { api } from '../api'
import { errText, useI18n } from '../i18n'
import { useListings } from '../lib/listingSnapshots'
import { DealItem } from './DealBar'
import { PickRows } from './FriendPickList'
import InviteCard from './InviteCard'
import LoadState, { useLoad } from './LoadState'
import Modal from './Modal'

/** A listing its seller put in the chat, as it is now; until that is known, as it was sent. */
export function ListingCard({ data }) {
  const { t, fmt } = useI18n()
  const [listing] = useListings([data.listing_id])
  const [broken, setBroken] = useState('')         // the photo that did not load
  const { title, price } = listing || data
  const thumb = listing?.images?.[0]?.url || data.thumb
  const status = listing === null ? 'gone' : listing?.status || 'active'
  const off = !['active', 'reserved'].includes(status)
  return (
    <InviteCard to={`/market/l/${encodeURIComponent(data.listing_id)}`}
                art={thumb && thumb !== broken
                  ? <img className={`is-square${off ? ' is-off' : ''}`} src={thumb} alt="" onError={() => setBroken(thumb)} />
                  : <span className={`invite-card__icon${off ? ' is-off' : ''}`}><Tag size={22} strokeWidth={1.75} aria-hidden="true" /></span>}
                title={title} sub={(
                  <span className="tnum d-flex align-items-center gap-2">
                    {fmt.money(price)}
                    {status !== 'active' && (
                      <span className={`fr-chip fr-chip--xs fr-chip--${off ? 'neutral' : 'good'}`}>
                        {t(['reserved', 'sold', 'paused'].includes(status) ? `market.enum.status.${status}` : 'friends.card.notAvailable')}
                      </span>
                    )}
                  </span>
                )} />
  )
}

/** Pick one of my listings for sale and put it in the chat with `to`. The server writes the card. */
export default function ShareListing({ to, onSent, onClose }) {
  const { t, fmt } = useI18n()
  const list = useLoad(d => d.listings.filter(l => l.status === 'active'))
  const [query, setQuery] = useState('')
  const [picked, setPicked] = useState(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  useEffect(() => { list.load('/api/market/my') }, [list.load])

  const rows = list.data || []
  const shown = rows.filter(l => l.title.toLowerCase().includes(query.trim().toLowerCase()))
  const title = t('friends.pane.shareListing')

  const send = async () => {
    setBusy(true); setError('')
    const d = await api.post(`/api/market/listings/${encodeURIComponent(picked)}/share`, { to })
    setBusy(false)
    if (d.ok) onSent(d.message)
    else setError(errText(d, t, 'friends.toast.shareFailed'))
  }

  return createPortal(
    <Modal onClose={onClose} title={title} className="invite-dialog">
      {({ titleId }) => (
        <div className="bill-friends__panel">
          <h2 id={titleId}>{title}</h2>
          {!list.data ? <LoadState of={list} /> : !rows.length ? <p className="bill-friends__msg">{t('friends.pane.nothingForSale')}</p> : (
            <PickRows query={query} onSearch={text => { setQuery(text); setPicked(null) }} placeholder={t('market.mine.filterMy')} total={rows.length}>
              {shown.map(l => (
                <li key={l.id}>
                  <label className="bill-friends__row">
                    <input type="radio" name="listing" checked={picked === l.id} onChange={() => setPicked(l.id)} />
                    <DealItem thumb={l.images?.[0]?.url} title={l.title}>{fmt.money(l.price)}</DealItem>
                  </label>
                </li>
              ))}
            </PickRows>
          )}
          {error && <p className="bill-friends__refused" role="alert">{error}</p>}
          <div className="bill-friends__actions">
            <button type="button" className="btn btn-outline-secondary" onClick={onClose}>{t('common.cancel')}</button>
            {list.data && !rows.length
              ? <Link className="btn btn-primary" to="/market?tab=create">{t('market.form.post')}</Link>
              : <button type="button" className="btn btn-primary" disabled={busy || !picked} onClick={send}>{t('friends.pane.send')}</button>}
          </div>
        </div>
      )}
    </Modal>, document.body)
}
