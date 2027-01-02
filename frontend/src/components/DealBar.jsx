import React, { useEffect, useState } from 'react'
import { createPortal } from 'react-dom'
import { Link } from 'react-router-dom'
import { api } from '../api'
import { useAuth, useNotifications } from '../App'
import { errText, useI18n } from '../i18n'
import { dealRows } from '../lib/chatDeals'
import { publishListing, refreshListing, useListings } from '../lib/listingSnapshots'
import { REVIEW_TAG_CODES } from '../lib/marketEnums'
import Modal, { ConfirmDialog } from './Modal'
import ReviewComposer from './ReviewComposer'

/** One row's listing: photo, title, and a line under it. Also in Market's to-review list. */
export function DealItem({ as: Tag = 'span', thumb, title, children, ...rest }) {
  return (
    <Tag className="fr-deal__item" {...rest}>
      {thumb
        ? <img src={thumb} alt="" className="fr-deal__img" />
        : <span className="fr-deal__img" aria-hidden="true"><i className="fas fa-tag" /></span>}
      <span className="fr-deal__text"><b>{title}</b><span>{children}</span></span>
    </Tag>
  )
}

/**
 * On top of a private chat: the listing the two of you are dealing in and the
 * next step for me. Reserve -> sold -> both review, without leaving the chat.
 * Renders nothing when no step is mine. `listingIds`: what the chat's cards
 * are about, latest first. `review` is the deal being reviewed: a card in the
 * chat opens the same form. Mount it with key={partner}.
 */
export default function DealBar({ partner, partnerName, listingIds, review, setReview, flash }) {
  const { t, fmt } = useI18n()
  const { user } = useAuth()
  const { pendingDeals, refreshPendingReviews } = useNotifications()
  const [open, setOpen] = useState(false)
  const [busy, setBusy] = useState(false)
  const [ask, setAsk] = useState(null)          // { row, action: 'sold' | 'restore' }
  useEffect(() => () => setReview(null), [setReview])      // another chat: the form goes with this one

  const ids = [...new Set([...pendingDeals.filter(d => d.other === partner).map(d => d.listing_id), ...listingIds])]
  const listings = useListings(ids)
  const rows = dealRows({ ids, listings, deals: pendingDeals, me: user.username, partner })

  const act = async (row, action) => {
    setBusy(true)
    const url = `/api/market/listings/${encodeURIComponent(row.id)}/${action}`
    const d = action === 'reserve' ? await api.put(url, { buyer: partner }) : await api.post(url, { buyer: partner })
    // The deal before the listing: the row stays, so focus can come back to its button.
    if (action !== 'reserve') await refreshPendingReviews()
    if (d.listing) publishListing(row.id, d.listing)
    else await refreshListing(row.id)           // also after a refusal: the row was out of date
    setBusy(false)
    setAsk(null)
    if (!d.ok) flash(errText(d, t, 'market.mine.updateFailed'), 'danger')
    else if (d.deal) setReview({ ...d.deal, listing_title: row.title })
    else flash(t(action === 'reserve' ? 'market.mine.reserved' : action === 'sold' ? 'market.mine.markedSold' : 'market.mine.restored'))
  }

  const submitReview = async (payload) => {
    const d = await api.post(`/api/market/deals/${review.id}/review`, payload)
    refreshPendingReviews()
    if (!d.ok) return errText(d, t, 'market.review.submitFailed')
    setReview(null)
    flash(t('market.review.submitted'))
    return true
  }

  return (
    <>
      {rows.length > 0 && (
        <div className="fr-deals" role="group" aria-label={t('friends.deal.label')}>
          {(open ? rows : rows.slice(0, 1)).map((row, i) => (
            <div key={row.id} className="fr-deal">
              <DealItem as={Link} to={`/market/l/${encodeURIComponent(row.id)}`} thumb={row.thumb} title={row.title}>
                {!row.deal && fmt.money(row.price)}
                {(row.deal || row.held) && <span className="fr-chip fr-chip--xs fr-chip--good">{t(`market.enum.status.${row.deal ? 'sold' : 'reserved'}`)}</span>}
              </DealItem>
              {row.deal ? <>
                {row.deal.my_role === 'seller' && (
                  <button type="button" className="btn btn-sm btn-outline-secondary" disabled={busy}
                          onClick={() => setAsk({ row, action: 'restore' })}>{t('friends.deal.undo')}</button>
                )}
                <button type="button" className="btn btn-sm btn-primary" disabled={busy}
                        onClick={() => setReview(row.deal)}>{t('market.review.review')}</button>
              </> : <>
                {!row.held && (
                  <button type="button" className="btn btn-sm btn-outline-secondary" disabled={busy}
                          onClick={() => act(row, 'reserve')}>{t('friends.deal.reserve')}</button>
                )}
                <button type="button" className="btn btn-sm btn-primary" disabled={busy}
                        onClick={() => setAsk({ row, action: 'sold' })}>{t('market.card.markSold')}</button>
              </>}
              {rows.length > 1 && i === 0 && (
                <button type="button" className="fr-deal__more" aria-expanded={open}
                        aria-label={t('friends.deal.all', { n: rows.length })} onClick={() => setOpen(o => !o)}>
                  {!open && `+${rows.length - 1}`}<i className={`fas fa-chevron-${open ? 'up' : 'down'}`} aria-hidden="true" />
                </button>
              )}
            </div>
          ))}
        </div>
      )}
      {/* On the body: on a phone the chat pane is a layer under the top bar. */}
      {ask && createPortal(
        <ConfirmDialog title={t(`friends.deal.${ask.action}Title`, { name: partnerName })} itemName={ask.row.title}
                       confirmLabel={t(ask.action === 'sold' ? 'market.card.markSold' : 'friends.deal.undo')}
                       destructive={false} busy={busy}
                       onConfirm={() => act(ask.row, ask.action)} onClose={() => setAsk(null)} />, document.body)}
      {[review?.seller, review?.buyer].includes(partner) && createPortal(
        <Modal title={partnerName} dismissOnBackdrop={false} onClose={() => setReview(null)}>
          {({ titleId }) => (
            <ReviewComposer deal={{ ...review, counterpart: { display_name: partnerName } }} tags={REVIEW_TAG_CODES}
                            titleId={titleId} onCancel={() => setReview(null)} onSubmit={submitReview} />
          )}
        </Modal>, document.body)}
    </>
  )
}
