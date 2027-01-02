import React, { useState, useEffect, useLayoutEffect, useRef, useCallback } from 'react'
import { PageHead } from '../components/PageShell'
import { SearchBox, Toast, useToast } from '../components/ModuleShell'
import { Link, useLocation, useNavigate } from 'react-router-dom'
import { api } from '../api'
import { Avatar, ChatHead, RowMenu, SendButton, StickerPanel, SwipeRow, dayLabel, listTime } from '../components/ChatParts'
import { ChatBubble, PictureBar, RecalledLine, ReplyBar, messageActions, useJumpToMessage } from '../components/ChatBubble'
import { pastedPicture } from '../lib/clipboardPicture'
import AddFriendButton from '../components/AddFriendButton'
import { useSocket, useSocketEvent } from '../components/SocketProvider'
import FriendRemark from '../components/FriendRemark'
import BillInviteCard from '../components/BillInviteCard'
import GroupInviteCard from '../components/GroupInviteCard'
import GameInviteCard, { invitedGame } from '../components/GameInviteCard'
import HandLoader from '../components/HandLoader'
import LoadState from '../components/LoadState'
import Modal, { ConfirmDialog } from '../components/Modal'
import MeetupTimePicker, { fmtMeetupAt, meetupStatusLabel, MEETUP_STATUS_TONE } from '../components/MeetupTimePicker'
import { pick, useI18n, usePageTitle, errText } from '../i18n'
import OfferSheet from '../components/OfferSheet'
import DealBar from '../components/DealBar'
import ShareListing, { ListingCard } from '../components/ListingShare'
import { publishListing, refreshListing, useListings } from '../lib/listingSnapshots'
import { isOfferExpired } from '../lib/offers'
import { nameForMe } from '../lib/friendName'
import { parseTs } from '../i18n/fmt'
import { useAuth, useNotifications } from '../App'
import { mbtiChipClass, mbtiLabel } from '../lib/mbti'
import { isImeEnter } from '../lib/enterSubmit'
import { StickerText, StickerToggle, useStickerInput } from '../components/Stickers'
import { parseJoinUrl, splitLinks } from '../lib/chatText'
import { GroupCreate, GroupFinder, GroupPane, displayNameOr, useGroupCategories } from './Groups'

/**
 * Chats: friends and groups in one list, the open one beside it.
 *
 * On a desktop the list is on the left and the conversation on the right; on
 * a phone it is one at a time. The list holds, in this order: requests waiting
 * for an answer, then three sections that fold: the groups, the private chats
 * (friends, and people who are not, since Market lets anyone write), both by
 * last message, and every friend by name. A private chat can be cleared from
 * its row, from its ··· menu, or all of them from the heading. The + adds a
 * friend, finds a group or starts one. The group side of the pane is in
 * Groups.jsx.
 */

const GROUP_ID = /^[0-9a-f]{8}(-[0-9a-f]{4}){3}-[0-9a-f]{12}$/i

// Single-pane breakpoint; must match the `@media (max-width: 1023.98px)`
// block in index.css that turns an open chat into a fixed full-screen pane.
const SINGLE_PANE = '(max-width: 1023.98px)'

// MBTI chip next to the chat header's name. Null if the peer has no result or
// hasn't opted into friends/public visibility — the server does the filtering.
function PeerMbtiChip({ username }) {
  const [m, setM] = useState(null)
  useEffect(() => {
    let cancelled = false
    setM(null)
    api.get(`/api/mbti/user/${encodeURIComponent(username)}`).then(d => {
      if (!cancelled && d.ok && d.result) setM({ ...d.result, type_card: d.type_card })
    })
    return () => { cancelled = true }
  }, [username])
  if (!m) return null
  return (
    <span className={`mbti-chip ${mbtiChipClass(m.type)}`} title={m.type_card?.nick || m.type}>{mbtiLabel(m)}</span>
  )
}

// ── Message rendering ──────────────────────────────────────────────────────────
function renderContent(text, isMe) {
  return splitLinks(text).map((part, i) =>
    /^https?:\/\/\S/.test(part)
      ? <a key={i} href={part} target="_blank" rel="noopener noreferrer"
          style={{ color: isMe ? '#d4eaff' : 'var(--accent-text)', textDecoration: 'underline', wordBreak: 'break-all' }}>
          {part}
        </a>
      : <StickerText key={i} text={part} />
  )
}

// Image messages travel as `[img]<url>` in the plain content column so no
// schema change was needed. One image per message is the whole protocol:
// anything after the url is ignored, keeping link-sniffing from eating a
// stray `.` or caption attached to the url.
function parseImageMessage(text) {
  const m = /^\[img\](https?:\/\/\S+)/.exec(text || '')
  return m ? m[1] : null
}

// Server-authored system bubbles travel as `[sys:<kind>]<json>` in the
// plain content column. The server refuses the prefix from clients, so a
// card in the history is always something the server decided to say.
//   interest               — a buyer tapped "Message seller" about a listing
//   listing                — the seller put one of their listings in the chat
//   reserved               — the seller held a listing for this buyer
//   sold / sold_update     — the seller sold it to this buyer / took that back
//   reviewed               — the sender reviewed that sale (never what it says); `both`: so has the other
//   meetup / meetup_update — a proposed time and its answer
//   contact_request        — "may I see your contact?" with Accept / Deny
//   contact                — the owner's stored contact fields (a share, or an Accept)
//   contact_request_update — a Deny, folded back into the request card
//   tarot_gift             — a spare tarot card given to this friend
//   game_invite            — "come into my game room", with the game and the room
//   bill_invite            — "join my bill", with its id and name
//   group_invite           — "come into my group", with its id and name
const SYS_KINDS = ['interest', 'listing', 'reserved', 'reviewed', 'sold_update', 'sold', 'offer_update', 'offer', 'meetup_update', 'meetup',
                   'contact_request_update', 'contact_request', 'contact', 'tarot_gift', 'game_invite', 'bill_invite', 'group_invite']
function parseSystemMessage(text) {
  if (typeof text !== 'string' || !text.startsWith('[sys:')) return null
  const kind = SYS_KINDS.find(k => text.startsWith(`[sys:${k}]`))
  if (!kind) return null
  try {
    const data = JSON.parse(text.slice(`[sys:${kind}]`.length))
    if (!data || typeof data !== 'object') return null
    if (['interest', 'listing', 'reserved', 'reviewed', 'sold', 'sold_update'].includes(kind) && !data.listing_id) return null
    if ((kind === 'offer' || kind === 'offer_update') && (!data.offer_id || !data.listing_id)) return null
    return { kind, data }
  } catch (_) { return null }
}

// Under a received interest card: the seller's one-tap answer, or why the item
// is no longer up for it. Reserving and selling are in the DealBar on top.
function InterestSellerActions({ listingId, me, sendText }) {
  const { t } = useI18n()
  const [listing] = useListings([listingId])
  if (listing?.seller_username !== me) return null   // not my item: nothing to offer

  const note = listing.status === 'sold' ? t('friends.card.alreadySold')
    : listing.status === 'paused' ? t('friends.card.paused')
    : listing.status === 'reserved' && listing.reserved_for ? t('market.enum.status.reserved')
    : !['active', 'reserved'].includes(listing.status) ? t('friends.card.notAvailable') : null
  return (
    <div className="fr-interest-actions">
      {note ? <span><i className="fas fa-lock me-1" aria-hidden="true" />{note}</span>
            : <button type="button" onClick={() => sendText(t('friends.card.stillAvailableMsg'))}>{t('friends.card.stillAvailable')}</button>}
    </div>
  )
}

function renderMessageContent(content, isMe, navigate, ctx) {
  const sys = parseSystemMessage(content)
  if (sys?.kind === 'sold_update') return <div className="fr-deal-note">{ctx.t('friends.preview.saleUndone', { title: sys.data.title })}</div>
  if (sys && ['reserved', 'sold', 'reviewed'].includes(sys.kind)) {
    const d = sys.data
    const undone = ctx.undoneDeals.has(d.deal_id)
    const due = sys.kind === 'reviewed' && !isMe && ctx.pendingDeals.find(p => p.id === d.deal_id)   // my review is still to come
    const icon = sys.kind === 'reserved' ? 'fa-lock' : undone ? 'fa-rotate-left' : sys.kind === 'reviewed' ? 'fa-star' : 'fa-circle-check'
    const tone = undone ? 'neutral' : 'good'
    const price = typeof d.price === 'number' ? `$${d.price.toFixed(2).replace(/\.00$/, '')}` : null
    const href = `/market/l/${encodeURIComponent(d.listing_id)}`
    const iAmBuyer = ctx?.me && d.buyer === ctx.me
    const headline = ctx.t(undone ? 'friends.card.saleUndone'
      : sys.kind === 'reviewed' ? (d.both ? 'friends.card.bothReviewed' : isMe ? 'friends.card.youReviewed' : 'friends.card.reviewedYou')
      : sys.kind === 'sold' ? (iAmBuyer ? 'friends.card.youBought' : 'friends.card.youSold')
      : iAmBuyer ? 'friends.card.reservedForYou' : 'friends.card.youReserved')
    return (
      <>
      <a href={href} className="fr-reserved-card"
         onClick={(e) => {
           if (e.defaultPrevented || e.button !== 0) return
           if (e.metaKey || e.ctrlKey || e.shiftKey || e.altKey) return
           e.preventDefault()
           navigate(href)
         }}
         style={{ textDecoration: 'none', display: 'block', minWidth: 220 }}>
        <div style={{
          display: 'flex', gap: 10, alignItems: 'center',
          background: `var(--badge-${tone}-bg)`, border: `1px solid var(--badge-${tone}-fg)`,
          borderRadius: 10, padding: '8px 10px',
        }}>
          {d.thumb
            ? <img src={d.thumb} alt="" width={44} height={44}
                   style={{ borderRadius: 8, objectFit: 'cover', flexShrink: 0 }}
                   onError={e => { e.currentTarget.style.display = 'none' }} />
            : <span aria-hidden="true" style={{ width: 44, height: 44, borderRadius: 8, flexShrink: 0,
                                                display: 'inline-flex', alignItems: 'center', justifyContent: 'center',
                                                background: 'rgba(0,0,0,.06)', color: `var(--badge-${tone}-fg)` }}>
                <i className={`fas ${icon}`} /></span>}
          <div style={{ minWidth: 0 }}>
            <div style={{ fontSize: '.68rem', textTransform: 'uppercase', letterSpacing: '.08em',
                          color: `var(--badge-${tone}-fg)`, fontWeight: 700, marginBottom: 2 }}>
              <i className={`fas ${icon} me-1`} aria-hidden="true" />{headline}
            </div>
            <div style={{ fontWeight: 700, fontSize: '.9rem', color: 'var(--text-primary)', lineHeight: 1.3 }}>
              {d.title}
            </div>
            <div style={{ fontSize: '.76rem', color: 'var(--text-muted)', marginTop: 2 }}>
              {price ? `${price} · ` : ''}{ctx.t('friends.card.openListing')}
            </div>
          </div>
        </div>
      </a>
      {due && <div className="fr-interest-actions"><button type="button" onClick={() => ctx.onReview(due)}>{ctx.t('market.review.review')}</button></div>}
      </>
    )
  }
  if (sys?.kind === 'listing') return <ListingCard data={sys.data} />
  if (sys && sys.kind === 'interest') {
    const d = sys.data
    const price = typeof d.price === 'number' ? `$${d.price.toFixed(2).replace(/\.00$/, '')}` : null
    const colors = isMe
      ? { bg: 'rgba(255,255,255,0.18)', border: 'rgba(255,255,255,0.35)', text: '#fff', sub: '#e8d9ff' }
      : { bg: 'var(--badge-interest-bg, #f3e8ff)', border: 'var(--badge-interest-fg, #a855f7)', text: 'var(--text-primary)', sub: 'var(--text-muted)' }
    // The listing detail route is /market/l/<id>; the plain anchor used to
    // point at /market/<id>, which falls through the router to /home. Keep
    // it an <a> so middle-click and "open in new tab" still work, but hand
    // the normal left-click to the SPA navigator.
    const href = `/market/l/${encodeURIComponent(d.listing_id)}`
    return (
      <>
      <a href={href}
         onClick={(e) => {
           if (e.defaultPrevented) return
           if (e.button !== 0) return
           if (e.metaKey || e.ctrlKey || e.shiftKey || e.altKey) return
           e.preventDefault()
           navigate(href)
         }}
         style={{ textDecoration: 'none', display: 'block', minWidth: 220 }}>
        <div style={{
          background: colors.bg, border: `1px solid ${colors.border}`,
          borderRadius: 10, padding: '8px 12px',
        }}>
          <div style={{ fontSize: '.68rem', textTransform: 'uppercase', letterSpacing: '.08em',
                        color: colors.sub, marginBottom: 2 }}>
            {ctx.t('friends.card.interestedIn')}
          </div>
          <div style={{ fontWeight: 700, fontSize: '.9rem', color: colors.text, lineHeight: 1.3 }}>
            {d.title}
          </div>
          {price && (
            <div style={{ fontSize: '.78rem', color: colors.sub, marginTop: 2 }}>{price}</div>
          )}
        </div>
        </a>
        {/* Only the receiving side (the seller) gets the quick replies. */}
        {!isMe && ctx?.me && ctx?.partner && (
          <InterestSellerActions listingId={d.listing_id} me={ctx.me} sendText={ctx.sendText} />
        )}
      </>
    )
  }
  const imgUrl = parseImageMessage(content)
  if (imgUrl) {
    const imgTitle = ctx.t('friends.card.openFull')
    const imgAlt = ctx.t('friends.card.sharedImage')
    const imgFailed = ctx.t('friends.card.imageFailed')
    return (
      <a href={imgUrl} target="_blank" rel="noopener noreferrer"
         style={{ display: 'block', lineHeight: 0 }}
         title={imgTitle}>
        <img src={imgUrl} alt={imgAlt} loading="lazy"
             style={{ height: 180, maxWidth: 240, borderRadius: 8,   /* fixed, so the chat does not move when it arrives */
                      display: 'block', objectFit: 'cover' }}
             onError={e => {
               const el = e.currentTarget
               el.style.display = 'none'
               const fb = document.createElement('span')
               fb.textContent = imgFailed
               fb.style.cssText = 'font-size:.8rem;opacity:.6;display:block;padding:4px 0'
               el.parentNode.insertBefore(fb, el.nextSibling)
             }} />
      </a>
    )
  }
  const join = sys ? null : parseJoinUrl(content)
  if (join) {
    const isTravel = join.type === 'travel'
    const label = ctx.t(isTravel ? 'friends.card.travelInvite' : 'friends.card.billInvite')
    const joinHint = ctx.t('friends.card.tapToJoin')
    return (
      <a href={join.url} style={{ textDecoration: 'none', display: 'block', minWidth: 200 }}>
        <div style={{
          background: isMe ? 'rgba(255,255,255,0.18)' : 'var(--badge-info-bg)',
          border: `1px solid ${isMe ? 'rgba(255,255,255,0.35)' : 'var(--border-medium)'}`,
          borderRadius: 10, padding: '8px 12px',
        }}>
          <div className="d-flex align-items-center gap-2">
            <i className={`fas ${isTravel ? 'fa-route' : 'fa-receipt'}`}
               style={{ color: isMe ? '#fff' : 'var(--badge-info-fg)', fontSize: '1.2rem', flexShrink: 0 }} aria-hidden="true" />
            <div style={{ flex: 1 }}>
              <div style={{ fontWeight: 700, fontSize: '.85rem', color: isMe ? '#fff' : 'var(--text-primary)' }}>
                {label}
              </div>
              <div style={{ fontSize: '.72rem', opacity: 0.65, fontFamily: 'monospace', letterSpacing: '.08em' }}>
                {join.code}
              </div>
            </div>
            <span style={{ fontSize: '.72rem', color: isMe ? '#d4eaff' : 'var(--badge-info-fg)', flexShrink: 0 }}>
              {joinHint}
            </span>
          </div>
        </div>
      </a>
    )
  }
  if (sys && (sys.kind === 'offer' || sys.kind === 'offer_update')) {
    return <OfferCard data={sys.data} me={ctx?.me} kind={sys.kind} navigate={navigate}
                      offerStatus={ctx?.offerStatus} onRespond={ctx?.onOfferRespond}
                      onWithdraw={ctx?.onOfferWithdraw} flash={ctx?.flash} />
  }
  if (sys && (sys.kind === 'meetup' || sys.kind === 'meetup_update')) {
    return (
      <MeetupCard data={sys.data} me={ctx?.me} onRespond={ctx?.onMeetupRespond}
                  onCancel={ctx?.onMeetupCancel} onReschedule={ctx?.onMeetupReschedule}
                  flash={ctx?.flash} kind={sys.kind} meetupStatus={ctx?.meetupStatus} />
    )
  }
  if (sys && sys.kind === 'contact') {
    return <ContactCard data={sys.data} me={ctx?.me} flash={ctx?.flash} />
  }
  if (sys && sys.kind === 'contact_request') {
    return (
      <ContactRequestCard data={sys.data} me={ctx?.me}
                          status={ctx?.contactStatus?.[sys.data.request_id]}
                          onRespond={ctx?.onContactRespond} />
    )
  }
  if (sys && sys.kind === 'tarot_gift') {
    return <TarotGiftCard data={sys.data} mine={isMe} />
  }
  if (sys && sys.kind === 'game_invite') {
    return <GameInviteCard data={sys.data} at={ctx?.at} />
  }
  if (sys && sys.kind === 'bill_invite') {
    return <BillInviteCard data={sys.data} />
  }
  if (sys && sys.kind === 'group_invite') {
    return <GroupInviteCard data={sys.data} onOpen={ctx?.onOpenGroup} flash={ctx?.flash} />
  }
  if (sys && sys.kind === 'contact_request_update') {
    return <ContactDeclinedLine data={sys.data} me={ctx?.me} />
  }
  return renderContent(content, isMe)
}

// Offer updates carry the reason as well as the state; keep both on the original card.
function mergeOfferRows(previous, rows) {
  const next = { ...previous }
  for (const row of rows) {
    const id = row.offer_id || row.id
    if (!id || (row.status === 'pending' && next[id]?.status && next[id].status !== 'pending')) continue
    next[id] = { ...next[id], ...row, offer_id: id }
  }
  return next
}

const OFFER_STATUS_KEYS = {
  pending: 'market.offer.pendingStatus', accepted: 'market.offer.accepted',
  declined: 'market.offer.declined', withdrawn: 'market.offer.withdrawn',
  expired: 'market.offer.expired', superseded: 'market.offer.superseded',
}
const OFFER_REASON_KEYS = {
  other_accepted: 'market.offer.closedReason.other_accepted', listing_fixed: 'market.offer.closedReason.listing_fixed',
  listing_unavailable: 'market.offer.closedReason.listing_unavailable', seller: 'market.offer.closedReason.seller',
}

function OfferCard({ data, me, kind, navigate, offerStatus, onRespond, onWithdraw, flash }) {
  const { t, fmt } = useI18n()
  const [busy, setBusy] = useState(false)
  const [now, setNow] = useState(Date.now)
  const offer = { ...data, ...offerStatus?.[data.offer_id] }
  const expiry = parseTs(offer.expires_at).getTime()
  useEffect(() => {
    setNow(Date.now())
    if (offer.status !== 'pending' || !Number.isFinite(expiry)) return
    const timer = setTimeout(() => setNow(Date.now()), Math.max(0, Math.min(expiry - Date.now() + 1, 2147483647)))
    return () => clearTimeout(timer)
  }, [offer.status, expiry])
  const status = isOfferExpired(offer, now) ? 'expired' : offer.status || 'pending'
  const label = t(OFFER_STATUS_KEYS[status] || 'market.offer.pendingStatus')
  const amount = fmt.money(offer.amount)
  const isSeller = me && offer.seller === me
  const isBuyer = me && offer.buyer === me
  const isUpdate = kind === 'offer_update'
  const href = `/market/l/${encodeURIComponent(offer.listing_id)}`
  const openListing = e => {
    if (e.defaultPrevented || e.button !== 0 || e.metaKey || e.ctrlKey || e.shiftKey || e.altKey) return
    e.preventDefault()
    navigate(href)
  }
  const act = async action => {
    setBusy(true)
    try {
      if (action === 'withdraw') await onWithdraw?.(offer)
      else await onRespond?.(offer, action)
    } catch (error) { flash?.(error.message || t('friends.card.offerActionFailed'), 'danger') }
    finally { setBusy(false) }
  }
  const reasonKey = OFFER_REASON_KEYS[offer.decline_reason]
  const accepted = status === 'accepted'
  const tone = accepted ? 'badge-pill--good' : status === 'pending' ? 'badge-pill--info' : ''
  const btn = { fontSize: '.74rem', padding: '3px 9px', minHeight: 28, borderRadius: 999,
    border: '1px solid var(--border-medium)', background: 'var(--bg-surface)', color: 'var(--text-primary)', cursor: 'pointer' }

  if (isUpdate) return (
    <div className="offer-card offer-card--update" style={{ padding: '6px 10px', color: 'var(--text-secondary)', fontSize: '.78rem' }}>
      <i className={`fas ${accepted ? 'fa-check' : 'fa-hand-holding-dollar'} me-1`} aria-hidden="true" />
      {t('friends.card.offerUpdate', { amount, status: label })}
      {reasonKey && <span> · {t(reasonKey)}</span>}
    </div>
  )
  return (
    <div className="offer-card" style={{ borderRadius: 12, padding: '10px 12px', minWidth: 220, maxWidth: 340,
      color: 'var(--text-primary)', background: 'var(--bg-surface)', border: '1px solid var(--border-medium)' }}>
      <div style={{ display: 'flex', alignItems: 'center', gap: 6, flexWrap: 'wrap' }}>
        <strong style={{ fontSize: '.88rem' }}><i className="fas fa-hand-holding-dollar me-1" aria-hidden="true" />{t('friends.card.offer', { amount })}</strong>
        <span className={`badge-pill ${tone}`} style={{ marginLeft: 'auto' }}>{label}</span>
      </div>
      <div style={{ color: 'var(--text-muted)', fontSize: '.74rem', marginTop: 3 }}>
        {t('market.offer.listPrice', { amount: fmt.money(offer.list_price) })}
      </div>
      <a href={href} onClick={openListing} style={{ display: 'block', marginTop: 5, color: 'var(--accent-text)', fontSize: '.82rem' }}>
        {offer.title || offer.listing_title || t('friends.card.openListing')}
      </a>
      {offer.message && <p style={{ fontSize: '.82rem', margin: '6px 0', overflowWrap: 'anywhere', whiteSpace: 'pre-wrap' }}>{offer.message}</p>}
      {status === 'pending' && Number.isFinite(expiry) && (
        <div style={{ fontSize: '.72rem', color: 'var(--text-muted)', marginTop: 5 }}>{t('friends.card.offerExpiresAt', { time: fmt.datetime(offer.expires_at) })}</div>
      )}
      {status === 'pending' && (isSeller || isBuyer) && (
        <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap', marginTop: 8 }}>
          {isSeller ? <>
            <button type="button" disabled={busy} onClick={() => act('accept')}
                    style={{ ...btn, color: 'var(--badge-good-fg)', background: 'var(--badge-good-bg)' }}>{t('market.offer.accept')}</button>
            <button type="button" disabled={busy} style={btn} onClick={() => act('decline')}>{t('market.offer.decline')}</button>
          </> : <button type="button" disabled={busy} style={btn} onClick={() => act('withdraw')}>{t('market.offer.withdraw')}</button>}
        </div>
      )}
      {accepted && (isBuyer || isSeller) && <div style={{ fontSize: '.78rem', color: 'var(--badge-good-fg)', marginTop: 7 }}>
        {t(isBuyer ? 'friends.card.offerReservedForYou' : 'friends.card.offerYouAccepted', { amount })}
      </div>}
      {status === 'declined' && reasonKey && <div style={{ fontSize: '.74rem', color: 'var(--text-muted)', marginTop: 6 }}>{t(reasonKey)}</div>}
    </div>
  )
}

// ── Meetup card ───────────────────────────────────────────────────────────────
// Lifecycle: pending -> accepted | declined; pending/accepted -> cancelled
// (either side) or superseded (a newer time replaced it). The original
// [sys:meetup] JSON never changes; later [sys:meetup_update] cards carry the
// real state and the page folds the latest one in as `meetupStatus`.
const MEETUP_ACTION_BTN = {
  flex: '1 1 auto', fontSize: '.78rem', padding: '4px 8px', borderRadius: 6, cursor: 'pointer',
  background: 'transparent', color: 'var(--text-secondary)', border: '1px solid var(--border-medium)',
  whiteSpace: 'nowrap',
}

function MeetupCard({ data, me, onRespond, onCancel, onReschedule, flash, kind, meetupStatus }) {
  const { t } = useI18n()
  const [busy, setBusy] = useState(false)
  const iAmProposer = me && data.proposed_by === me
  const iAmParticipant = me && (data.seller === me || data.buyer === me)
  const status = (meetupStatus && meetupStatus[data.meetup_id]) || data.status
  const fmtAt = fmtMeetupAt

  const respond = async (action) => {
    if (!onRespond) return
    setBusy(true)
    try { await onRespond(data.meetup_id, action) }
    catch (_) { flash?.(t('friends.meetupCard.respondFailed'), 'danger') }
    finally { setBusy(false) }
  }

  const isUpdate = kind === 'meetup_update'
  const isLive   = status === 'pending' || status === 'accepted'
  const statusColor = status === 'accepted' ? 'var(--badge-good-fg)'
                    : status === 'declined' ? 'var(--badge-warn-fg, #c65d00)'
                    : 'var(--text-muted)'
  // Actions live on the proposal card only; an update card is a receipt.
  const canAct = !isUpdate && iAmParticipant && isLive
  const cancelLabel = status === 'pending' ? t('friends.meetupCard.cancelProposal') : t('friends.meetupCard.cancelMeetup')
  const showCancel  = canAct && (status === 'accepted' || iAmProposer) && !!onCancel
  const showReschedule = canAct && status === 'accepted' && !!onReschedule

  return (
    <div style={{
      borderRadius: 12, padding: '10px 12px', minWidth: 220,
      background: 'var(--bg-surface)',
      border: '1px solid var(--badge-good-fg, var(--accent))',
      boxShadow: 'var(--shadow-sm, 0 1px 3px rgba(0,0,0,.06))',
    }}>
      <div style={{ display: 'flex', gap: 8, alignItems: 'center', marginBottom: 6 }}>
        <i className="fas fa-calendar-check" style={{ color: statusColor }} aria-hidden="true" />
        <span style={{ fontWeight: 700, fontSize: '.88rem' }}>
          {isUpdate && data.replaced_by ? t('friends.meetupCard.rescheduled') : t('friends.meetupCard.proposal')}
        </span>
        {status !== 'pending' && (
          <span className={`badge-pill ${MEETUP_STATUS_TONE[status] || ''}`}
                style={{ marginLeft: 'auto', fontWeight: 700, textTransform: 'uppercase', letterSpacing: '.06em', fontSize: '.68rem' }}>
            {meetupStatusLabel(t, status)}
          </span>
        )}
      </div>
      <div style={{ fontSize: '.82rem', marginBottom: 2 }}>
        <i className="fas fa-clock me-1" style={{ opacity: .6 }} aria-hidden="true" />
        {fmtAt(data.at)}
      </div>
      {data.title && (
        <div style={{ fontSize: '.78rem', color: 'var(--text-muted)', marginBottom: 4 }}>
          {data.title}
        </div>
      )}
      {!isUpdate && !iAmProposer && status === 'pending' && iAmParticipant && (
        <div style={{ display: 'flex', gap: 6, marginTop: 8 }}>
          <button type="button" disabled={busy}
                  onClick={() => respond('accept')}
                  style={{ flex: 1, fontSize: '.78rem', padding: '4px 0', borderRadius: 6,
                           background: 'var(--badge-good-bg)', color: 'var(--badge-good-fg)',
                           border: '1px solid var(--badge-good-fg)', cursor: 'pointer' }}>
            <i className="fas fa-check me-1" aria-hidden="true" />{t('friends.meetupCard.accept')}
          </button>
          <button type="button" disabled={busy}
                  onClick={() => respond('decline')}
                  style={{ flex: 1, fontSize: '.78rem', padding: '4px 0', borderRadius: 6,
                           background: 'transparent', color: 'var(--text-muted)',
                           border: '1px solid var(--border-medium)', cursor: 'pointer' }}>
            <i className="fas fa-times me-1" aria-hidden="true" />{t('friends.meetupCard.decline')}
          </button>
        </div>
      )}
      {status === 'accepted' && (
        <a href={`/api/market/meetup/${data.meetup_id}.ics`}
           style={{ display: 'block', marginTop: 8, fontSize: '.76rem',
                    color: 'var(--accent-text)', textDecoration: 'none' }}
           download>
          <i className="fas fa-calendar-plus me-1" aria-hidden="true" />{t('friends.meetupCard.addCalendar')}
        </a>
      )}
      {(showReschedule || showCancel) && (
        <div style={{ display: 'flex', gap: 6, marginTop: 8, flexWrap: 'wrap' }}>
          {showReschedule && (
            <button type="button" disabled={busy} style={MEETUP_ACTION_BTN}
                    onClick={() => onReschedule(data)}>
              <i className="fas fa-clock-rotate-left me-1" aria-hidden="true" />{t('friends.meetupCard.proposeNew')}
            </button>
          )}
          {showCancel && (
            <button type="button" disabled={busy} style={MEETUP_ACTION_BTN}
                    onClick={() => onCancel({ ...data, status })}>
              <i className="fas fa-ban me-1" aria-hidden="true" />{cancelLabel}
            </button>
          )}
        </div>
      )}
      {isUpdate && status === 'cancelled' && data.responder && (
        <div style={{ fontSize: '.74rem', color: 'var(--text-muted)', marginTop: 4 }}>
          {data.was === 'pending'
            ? t('friends.meetupCard.withdrew', { who: data.responder === me ? t('friends.you') : data.responder })
            : t('friends.meetupCard.cancelled', { who: data.responder === me ? t('friends.you') : data.responder })}
        </div>
      )}
    </div>
  )
}

// ── Contact cards ─────────────────────────────────────────────────────────────
// A phone number or address never travels through the chat as typed text.
// The server builds a [sys:contact] card from the owner's *stored* profile
// (the "+" menu "Share my contact" — one card with phone, WeChat, address
// and postal code, scope `all` — or an accepted request);
// [sys:contact_request] is the Accept / Deny ask and
// [sys:contact_request_update] folds a Deny into it.
const CONTACT_CARD_STYLE = {
  borderRadius: 12, padding: '10px 12px', minWidth: 220, maxWidth: 320,
  background: 'var(--bg-surface)', border: '1px solid var(--border-medium)',
  boxShadow: 'var(--shadow-sm, 0 1px 3px rgba(0,0,0,.06))', color: 'var(--text-primary)',
}
const contactRows = (fields, t) => {
  const f = fields || {}
  const rows = []
  if (f.phone)  rows.push({ icon: 'fas fa-phone',  label: t('friends.contact.phone'),  value: f.phone,
                            href: `tel:${String(f.phone).replace(/[^\d+]/g, '')}` })
  if (f.wechat) rows.push({ icon: 'fab fa-weixin', label: t('friends.contact.wechat'), value: f.wechat })
  const addr = [f.address, f.address2, f.postal_code].filter(Boolean).join('  ')
  if (addr) rows.push({ icon: 'fas fa-location-dot', label: t('friends.contact.address'), value: addr })
  return rows
}

function ContactCard({ data, me, flash }) {
  const { t } = useI18n()
  const mine = data.owner === me
  const rows = contactRows(data.fields, t)
  const isAddress = data.scope === 'address'
  const who  = data.owner_name || data.owner
  const headline = mine
    ? (isAddress ? t('friends.contact.youSharedAddress') : t('friends.contact.youSharedContact'))
    : (isAddress ? t('friends.contact.theySharedAddress', { who }) : t('friends.contact.theySharedContact', { who }))
  const copy = async (value) => {
    try { await navigator.clipboard.writeText(value); flash?.(t('friends.contact.copied'), 'success') }
    catch (_) { flash?.(t('friends.contact.copyFailed'), 'danger') }
  }
  return (
    <div style={CONTACT_CARD_STYLE}>
      <div style={{ display: 'flex', gap: 8, alignItems: 'center', marginBottom: rows.length ? 8 : 4 }}>
        <i className="fas fa-id-card" style={{ color: 'var(--badge-good-fg)' }} aria-hidden="true" />
        <span style={{ fontWeight: 700, fontSize: '.88rem' }}>
          {headline}
        </span>
      </div>
      {rows.length === 0 && (
        <div style={{ fontSize: '.8rem', color: 'var(--text-muted)' }}>
          {mine ? t('friends.contact.nothingMine') : t('friends.contact.nothingTheirs')}
        </div>
      )}
      {rows.map(r => (
        <div key={r.label} style={{ display: 'flex', gap: 8, alignItems: 'center', fontSize: '.84rem', padding: '3px 0' }}>
          <i className={r.icon} style={{ width: 16, textAlign: 'center', color: 'var(--text-muted)', flexShrink: 0 }} aria-hidden="true" />
          <span style={{ color: 'var(--text-muted)', flexShrink: 0, whiteSpace: 'nowrap' }}>{r.label}</span>
          {r.href
            ? <a href={r.href} style={{ color: 'var(--text-primary)', fontWeight: 600, wordBreak: 'break-all' }}>{r.value}</a>
            : <span style={{ fontWeight: 600, wordBreak: 'break-all' }}>{r.value}</span>}
          <button type="button" onClick={() => copy(r.value)} aria-label={t('friends.contact.copyField', { label: r.label })} title={t('friends.contact.copy')}
                  style={{ marginLeft: 'auto', border: 0, background: 'none', color: 'var(--text-muted)',
                           padding: '2px 4px', cursor: 'pointer', flexShrink: 0 }}>
            <i className="far fa-copy" aria-hidden="true" />
          </button>
        </div>
      ))}
    </div>
  )
}

function ContactRequestCard({ data, me, status, onRespond }) {
  const { t } = useI18n()
  const [busy, setBusy] = useState(false)
  const iAmAsked = data.to_user === me
  // The request JSON stays 'pending'; the answer arrives as a later card and
  // is folded in by the caller. Prefer the folded status.
  const st  = status || data.status || 'pending'
  const who = data.from_name || data.from_user
  const respond = async (action) => {
    if (!onRespond) return
    setBusy(true)
    try { await onRespond(data.request_id, action, data.from_user) }
    finally { setBusy(false) }
  }
  const stateColor = st === 'accepted' ? 'var(--badge-good-fg)'
                   : st === 'declined' ? 'var(--badge-warn-fg, #c65d00)'
                   : 'var(--text-muted)'
  return (
    <div style={CONTACT_CARD_STYLE}>
      <div style={{ display: 'flex', gap: 8, alignItems: 'center', marginBottom: 4 }}>
        <i className="fas fa-address-card" style={{ color: stateColor }} aria-hidden="true" />
        <span style={{ fontWeight: 700, fontSize: '.88rem' }}>{t('friends.contact.request')}</span>
        {st !== 'pending' && (
          <span style={{ marginLeft: 'auto', fontSize: '.72rem', textTransform: 'uppercase', letterSpacing: '.06em',
                         color: stateColor, fontWeight: 700 }}>
            {st === 'accepted' ? t('friends.contact.accepted') : t('friends.contact.declined')}
          </span>
        )}
      </div>
      <div style={{ fontSize: '.82rem', color: 'var(--text-muted)' }}>
        {iAmAsked
          ? <><strong style={{ color: 'var(--text-primary)' }}>{who}</strong> {t('friends.contact.askedYou')}</>
          : t('friends.contact.youAsked')}
      </div>
      {st === 'pending' && iAmAsked && (
        <div style={{ display: 'flex', gap: 6, marginTop: 8 }}>
          <button type="button" disabled={busy} onClick={() => respond('approve')}
                  style={{ flex: 1, fontSize: '.78rem', padding: '4px 0', borderRadius: 6,
                           background: 'var(--badge-good-bg)', color: 'var(--badge-good-fg)',
                           border: '1px solid var(--badge-good-fg)', cursor: 'pointer' }}>
            <i className="fas fa-check me-1" aria-hidden="true" />{t('friends.meetupCard.accept')}
          </button>
          <button type="button" disabled={busy} onClick={() => respond('decline')}
                  style={{ flex: 1, fontSize: '.78rem', padding: '4px 0', borderRadius: 6,
                           background: 'transparent', color: 'var(--text-muted)',
                           border: '1px solid var(--border-medium)', cursor: 'pointer' }}>
            <i className="fas fa-times me-1" aria-hidden="true" />{t('friends.contact.deny')}
          </button>
        </div>
      )}
      {st === 'pending' && !iAmAsked && (
        <div style={{ fontSize: '.76rem', color: 'var(--text-muted)', marginTop: 6 }}>
          <i className="fas fa-clock me-1" aria-hidden="true" />{t('friends.contact.waiting')}
        </div>
      )}
    </div>
  )
}

function TarotGiftCard({ data, mine }) {
  const { t, lang } = useI18n()
  return (
    <Link to="/tarot/album" className="tarot-gift tarot-night daily-night">
      <img src={`/tarot/${data.upgraded_img}`} alt="" draggable="false" />
      <span>
        <small>{t(mine ? 'tarot.faces.giftSent' : 'tarot.faces.giftGot')}</small>
        <b>{pick(data, lang, 'name')}</b>
        {!mine && <em>{t('tarot.faces.seeAlbum')}</em>}
      </span>
    </Link>
  )
}

function ContactDeclinedLine({ data, me }) {
  const { t } = useI18n()
  const mine = data.responder === me
  const who  = data.responder_name || data.responder
  return (
    <div style={{ fontSize: '.78rem', color: 'var(--text-muted)', padding: '4px 8px' }}>
      <i className="fas fa-ban me-1" aria-hidden="true" />
      {mine ? t('friends.contact.youDeclined') : t('friends.contact.theyDeclined', { who })}
    </div>
  )
}

// One line for the Chats list. A share card reads as what it is, not as a URL;
// an image reads as a photo rather than its raw url.
function sysPreview(sys, t, fmt, lang) {
  switch (sys.kind) {
    case 'listing':                return t('friends.preview.listing', { title: sys.data.title })
    case 'reserved':               return t('friends.preview.reserved', { title: sys.data.title })
    case 'sold':                   return t('friends.preview.sold', { title: sys.data.title })
    case 'reviewed':               return t('friends.preview.reviewed', { title: sys.data.title })
    case 'sold_update':            return t('friends.preview.saleUndone', { title: sys.data.title })
    case 'offer':
    case 'offer_update':           return t('friends.preview.offer', { amount: fmt.money(sys.data.amount), title: sys.data.title || sys.data.listing_title || '' })
    case 'meetup':
    case 'meetup_update':          return t('friends.preview.meetup', { time: fmtMeetupAt(sys.data.at) })
    case 'contact':                return sys.data.scope === 'address' ? t('friends.preview.addressCard') : t('friends.preview.contactCard')
    case 'contact_request':        return t('friends.preview.contactRequest')
    case 'contact_request_update': return t('friends.preview.contactDeclined')
    case 'tarot_gift':             return t('friends.preview.tarotGift', { name: pick(sys.data, lang, 'name') })
    case 'game_invite':            return t('friends.preview.gameInvite', { game: t(invitedGame(sys.data)?.label || 'nav.fun') })
    case 'bill_invite':            return t('friends.preview.billInvite', { name: sys.data.name })
    case 'group_invite':           return t('friends.preview.groupInvite', { name: sys.data.name })
    default:                       return t('friends.preview.interested', { title: sys.data.title })
  }
}
function previewText(content, isMine, t, fmt, lang) {
  const sys  = parseSystemMessage(content)
  const img  = sys ? null : parseImageMessage(content)
  const join = sys || img ? null : parseJoinUrl(content)
  const body = sys  ? sysPreview(sys, t, fmt, lang)
              : img  ? t('friends.preview.photo')
              : join ? t(join.type === 'travel' ? 'friends.card.travelInvite' : 'friends.card.billInvite')
              : content
  return (isMine ? t('friends.youPrefix') : '') + body
}

function FriendSuggestions({ onStatusChange }) {
  const { user } = useAuth()
  const navigate = useNavigate()
  const { t, fmt } = useI18n()
  const [suggestions, setSuggestions] = useState([])
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')
  const [retry, setRetry] = useState(0)
  useEffect(() => {
    let active = true
    setLoading(true)
    setError('')
    api.get('/api/friends/suggestions').then(d => {
      if (!active) return
      if (d.ok) setSuggestions(d.suggestions || [])
      else setError(d.error || t('friends.suggest.loadFailed'))
      setLoading(false)
    })
    return () => { active = false }
  }, [user?.username, retry, t])
  return (
    <section className="mb-3">
      <h2 className="h6">{t('friends.suggest.title')}</h2>
      {loading ? <p className="fr-sub">{t('common.loading')}</p> : error ? (
        <div>
          <p className="small text-danger" role="alert">{error}</p>
          <button type="button" className="btn btn-sm btn-outline-secondary" onClick={() => setRetry(n => n + 1)}>{t('friends.suggest.retry')}</button>
        </div>
      ) : suggestions.length === 0 ? <p className="fr-sub">{t('friends.suggest.empty')}</p> : (
        <ul className="list-unstyled" role="list">
          {suggestions.map(u => (
            <li key={u.username} className="fr-row fr-row--stack">
              <button type="button" className="fr-row__hit"
                onClick={() => navigate('/u/' + encodeURIComponent(u.username))}
                aria-label={t('friends.suggest.viewProfile', { name: u.display_name })}>
                <Avatar display={u.display_name} avatar={u.avatar_url} size={40} />
                <span className="fr-row__body">
                  <span className="fr-row__name">{u.display_name}</span>
                  <span className="fr-sub">{t('friends.suggest.mutual', { count: u.mutual_count, n: fmt.number(u.mutual_count) })}</span>
                </span>
              </button>
              <span className="fr-row__acts">
                <AddFriendButton username={u.username} onStatusChange={onStatusChange} />
              </span>
            </li>
          ))}
        </ul>
      )}
    </section>
  )
}

const UnreadCount = ({ count }) => <span className="fr-conv__count">{count > 99 ? '99+' : count}</span>

/** One line of the list. `children` sits under the last message. */
function ChatRow({ avatar, name, time, last, count = 0, current, onClick, children }) {
  return (
    <button type="button" role="listitem" className={`fr-conv${count > 0 ? ' is-unread' : ''}`}
            aria-current={current ? 'true' : undefined} onClick={onClick}>
      {avatar}
      <span className="fr-conv__body">
        <span className="fr-conv__top">
          <span className="fr-conv__name">{name}</span>
          {time && <span className="fr-conv__time">{time}</span>}
        </span>
        <span className="fr-conv__last">{last}</span>
        {children}
      </span>
      {count > 0 && <UnreadCount count={count} />}
    </button>
  )
}

/** A heading of the list and the rows it folds away; the browser remembers it.
    Folded, it shows `unread`. While searching it is open and `locked`. */
function ListSection({ id, label, locked, unread, action, children }) {
  const key = `chats.${id}Folded`
  const [folded, setFolded] = useState(() => {
    try { return localStorage.getItem(key) === '1' } catch { return false }
  })
  if (children.length === 0) return null
  const open = !folded || locked
  const toggle = () => {
    setFolded(!folded)
    try { localStorage.setItem(key, folded ? '0' : '1') } catch { /* private mode */ }
  }
  return (
    <>
      <div className="fr-sec__head">
        <button type="button" className="fr-sec fr-sec--fold" onClick={toggle} aria-expanded={open} disabled={locked}>
          <i className="fas fa-chevron-down" aria-hidden="true" />{label}
          {!open && unread > 0 && <UnreadCount count={unread} />}
        </button>
        {action}
      </div>
      {open && children}
    </>
  )
}

export default function Friends() {
  const { user } = useAuth()
  const { t, fmt, lang } = useI18n()
  const {
    clearUnread, groupUnread,
    friendRequests: pending, groupRequests,
    dismissFriendRequest, dismissContactRequest, dismissGroupRequest, contactRequestFrom,
    refresh: refreshNotifications, pendingDeals,
  } = useNotifications()
  usePageTitle('nav.chats')
  const { socket } = useSocket()
  const location      = useLocation()
  const navigate      = useNavigate()
  const [reviewDeal, setReviewDeal] = useState(null)    // the deal being reviewed, from the bar or a card
  const msgsRef       = useRef(null)
  const inputRef      = useRef(null)
  const activeChatRef = useRef(null)   // mirror of activeChat for socket handler
  const viewRef       = useRef('list')

  const [view, setView]               = useState('list')   // what the rail shows: 'list' | 'requests' | 'add'
  // The right pane when it is not a friend's chat:
  // { kind: 'group', group, from? } | { kind: 'find' } | { kind: 'create' }
  const [side, setSide]               = useState(null)
  const [groups, setGroups]           = useState([])
  const categories                    = useGroupCategories()
  const [conversations, setConversations] = useState([])
  const [friends, setFriends]         = useState([])
  const [chatFilter, setChatFilter]   = useState('')
  const [searchQuery, setSearchQuery] = useState('')
  const [searchResults, setSearchResults] = useState([])
  const [searching, setSearching]     = useState(false)
  const [sentSet, setSentSet]         = useState(new Set())
  const [activeChat, setActiveChat]   = useState(null)
  const [chatHistory, setChatHistory] = useState([])
  const [chatLoad, setChatLoad]       = useState(null)   // { failed } until the first page of a chat is here
  const [chatHasMore, setChatHasMore] = useState(false)
  const [chatLoadingOlder, setChatLoadingOlder] = useState(false)
  const [chatInput, setChatInput]     = useState('')
  const [replyTo, setReplyTo]         = useState(null)   // the message being answered
  const replyToRef                    = useRef(null)
  replyToRef.current = replyTo
  // Interest card attached to the next outgoing message. Set when the buyer
  // reaches out from a listing; cleared when they send or cancel. Only sent
  // to the server when the user hits send — never on mount, so closing the
  // chat without sending leaves no trace.
  const [interestDraft, setInterestDraft] = useState(null)
  const [picture, setPicture] = useState(null)   // a pasted File, shown over the composer until it is sent
  const [contactPromptDismissed, setContactPromptDismissed] = useState(false)
  const sendingInterest = useRef(false)
  const [onlineSet, setOnlineSet]     = useState(new Set())
  const [contactModal, setContactModal]   = useState(null)
  const [shareOpen, setShareOpen]         = useState(false)
  const [sharePick, setSharePick]         = useState([])
  const [shareBusy, setShareBusy]         = useState(false)
  // contactStatusMap: { [username]: 'pending' | 'approved' | 'declined' | 'hidden' }
  const [contactStatusMap, setContactStatusMap] = useState({})
  const [remarkFor, setRemarkFor] = useState(null)               // the friend whose remark is being written
  const [confirmUnfriend, setConfirmUnfriend] = useState(null)   // { username, display_name }
  const [confirmClear, setConfirmClear] = useState(null)   // whose chat to clear, or {} for all of them
  // Someone clicked Share but has no phone/WeChat on their own profile:
  // nudge them to fill one first, since the other side will see a blank card.
  // Shape: { reqId, fromUser } | null
  const [approvePrompt, setApprovePrompt] = useState(null)
  const [toast, flash]                = useToast()
  const [loading, setLoading]         = useState(true)
  // ─ Meetup state ─
  const [meetupPickerOpen, setMeetupPickerOpen] = useState(false)
  const [offerSheetOpen, setOfferSheetOpen] = useState(false)
  const [shareListingOpen, setShareListingOpen] = useState(false)
  const [offerStates, setOfferStates] = useState({})
  const [offerAcceptTarget, setOfferAcceptTarget] = useState(null)
  const [offerAcceptBusy, setOfferAcceptBusy] = useState(false)
  const refreshOffers = useCallback(async () => {
    const res = await api.get('/api/market/offers/mine?role=all')
    if (res.ok) setOfferStates(previous => mergeOfferRows(previous, res.offers || []))
  }, [])
  useEffect(() => { refreshOffers().catch(() => {}) }, [refreshOffers])
  const [chatMenuOpen, setChatMenuOpen] = useState(false)
  // The accepted/pending card whose Cancel is awaiting confirmation.
  const [meetupCancelTarget, setMeetupCancelTarget] = useState(null)
  const [meetupCancelBusy, setMeetupCancelBusy] = useState(false)

  const stickers = useStickerInput({ inputRef, value: chatInput, setValue: setChatInput, max: 1000,
    onFull: () => flash(t('stickers.full'), 'warning') })

  // ── Phone keyboard: follow the visual viewport ───────────────────────────
  // iOS never resizes the layout viewport for the keyboard (the
  // interactive-widget hint in index.html is ignored there), so the fixed
  // pane keeps full height and Safari pans the page to reveal the composer:
  // the chat header leaves the screen and a gap opens above the keyboard.
  // While the keyboard is open on a phone, pin the pane to the visible
  // rectangle. This stands down while the page is zoomed, which is why the
  // composer must stay at 16px (index.css): iOS zooms on focus below that.
  useEffect(() => {
    const vv = window.visualViewport
    if (!vv) return
    const root = document.documentElement
    const phoneQuery = window.matchMedia('(max-width: 1023.98px)')
    let raf = 0
    let scrollRaf = 0
    let wasOpen = false
    // Full height with no keyboard, remembered while nothing is being typed.
    // On a real iPhone PWA (2026-12-11 screenshots) the old test,
    // innerHeight - vv.height > 100, evidently never fired: the pane was not
    // pinned and iOS panned the chat header off the top. Compare against this
    // remembered height instead, and treat any pan (offsetTop) as a keyboard.
    let baseH = Math.max(window.innerHeight, root.clientHeight, vv.height)
    const sync = () => {
      raf = 0
      const zoomed = Math.abs((vv.scale || 1) - 1) > 0.01
      const composing = !!document.activeElement?.closest?.('.fr-compose')
      if (!composing) baseH = Math.max(window.innerHeight, root.clientHeight, vv.height)
      const keyboard = baseH - vv.height > 100 || vv.offsetTop > 1
      const open = phoneQuery.matches && !zoomed && composing && keyboard
      document.body.classList.toggle('kb-open', open)
      if (open) {
        root.style.setProperty('--vv-top', `${Math.round(vv.offsetTop)}px`)
        root.style.setProperty('--vv-h', `${Math.round(vv.height)}px`)
      } else if (wasOpen) {
        // Keyboard just closed: drop the pinned state and undo the pan iOS
        // left behind. Without this the document stays scrolled by exactly
        // the topbar height and a background-coloured strip shows below the
        // composer.
        root.style.removeProperty('--vv-top')
        root.style.removeProperty('--vv-h')
        if (scrollRaf) cancelAnimationFrame(scrollRaf)
        scrollRaf = requestAnimationFrame(() => {
          scrollRaf = 0
          if (window.scrollY && !document.body.classList.contains('kb-open')) window.scrollTo(0, 0)
        })
      }
      wasOpen = open
    }
    const schedule = () => { if (!raf) raf = requestAnimationFrame(sync) }
    vv.addEventListener('resize', schedule)
    vv.addEventListener('scroll', schedule)
    window.addEventListener('orientationchange', schedule)
    // The keyboard animates in after focus; re-check across it so a resize
    // event that lands before the focus is recorded is not the last word.
    let focusTimers = []
    const onFocusChange = () => {
      schedule()
      focusTimers.forEach(clearTimeout)
      focusTimers = [100, 300, 600].map(ms => setTimeout(schedule, ms))
    }
    document.addEventListener('focusin', onFocusChange)
    document.addEventListener('focusout', onFocusChange)
    sync()
    return () => {
      if (raf) cancelAnimationFrame(raf)
      if (scrollRaf) cancelAnimationFrame(scrollRaf)
      vv.removeEventListener('resize', schedule)
      vv.removeEventListener('scroll', schedule)
      window.removeEventListener('orientationchange', schedule)
      document.removeEventListener('focusin', onFocusChange)
      document.removeEventListener('focusout', onFocusChange)
      focusTimers.forEach(clearTimeout)
      document.body.classList.remove('kb-open')
      root.style.removeProperty('--vv-top')
      root.style.removeProperty('--vv-h')
    }
  }, [])

  // Opening a chat on a phone: the pane is fixed to the screen, so any scroll
  // the page kept from the list (or from an earlier keyboard pan) would only
  // show as page background under the composer. Start from the top.
  const paneKey = activeChat?.username || side?.group?.id || side?.kind
  useEffect(() => {
    if (!paneKey) return
    if (window.matchMedia('(max-width: 1023.98px)').matches && window.scrollY) window.scrollTo(0, 0)
  }, [paneKey])

  const friendOf = new Map(friends.map(f => [f.username, f]))
  const isFriend = (username) => friendOf.has(username)
  /** What this screen calls someone: my remark for a friend, else their own name. */
  const nameOf = (p) => nameForMe({ ...p, remark: friendOf.get(p.username)?.remark })
  const senderOf = (r) => nameOf({ username: r.from_user, display_name: r.from_display || r.from_user })

  // ── Data loaders ────────────────────────────────────────────────────────────
  async function loadConversations() {
    const d = await api.get('/api/friends/conversations')
    if (d.ok) setConversations(d.conversations)
  }

  async function loadGroups() {
    const d = await api.get('/api/groups')
    if (d.ok) setGroups(d.groups)
  }
  useSocketEvent('group_message', loadGroups)
  useSocketEvent('group_added', loadGroups)
  useSocketEvent('group_join_request_resolved', loadGroups)

  async function loadFriends() {
    const [fRes, cRes] = await Promise.all([
      api.get('/api/friends/list'),
      api.get('/api/friends/contact/sent'),
    ])
    if (fRes.ok) setFriends(fRes.friends)
    if (cRes.ok) {
      const map = {}
      // requests are ordered created_at DESC — first entry per user is the latest; skip older duplicates
      cRes.requests.forEach(r => {
        if (!(r.to_user in map)) map[r.to_user] = r.status
      })
      if (fRes.ok) fRes.friends.forEach(f => {
        if (f.contact_access) map[f.username] = 'approved'
        else if (map[f.username] === 'approved') delete map[f.username]
      })
      setContactStatusMap(map)
    }
  }

  async function loadSentRequests() {
    const d = await api.get('/api/friends/requests/sent')
    if (d.ok) {
      const pendingTo = d.requests.filter(r => r.status === 'pending').map(r => r.to_user)
      setSentSet(new Set(pendingTo))
    }
  }

  // The list needs all three: conversations, groups, and the friends nobody
  // has written to yet. Friends also decide the "not friends" banner.
  const loadList = () => Promise.all([loadConversations(), loadGroups(), loadFriends()])

  useEffect(() => {
    viewRef.current = view
    if (view === 'list')     loadList().finally(() => setLoading(false))
    if (view === 'requests') refreshNotifications()
    if (view === 'add')      loadSentRequests()
    else setSearchQuery('')
  }, [view])

  // Search as they type, a moment after the last key.
  useEffect(() => {
    const q = searchQuery.trim()
    setSearching(q.length >= 2)
    if (q.length < 2) { setSearchResults([]); return }
    let stale = false
    const id = setTimeout(async () => {
      const d = await api.get(`/api/friends/users?q=${encodeURIComponent(q)}`)
      if (stale) return
      if (!d.ok) flash(d.error, 'danger')
      setSearchResults(d.ok ? d.users : null)
      setSearching(false)
    }, 250)
    return () => { stale = true; clearTimeout(id) }
  }, [searchQuery])

  // Refresh when the user comes back to the tab.
  useEffect(() => {
    const onVisible = () => {
      if (document.visibilityState !== 'visible') return
      refreshOffers().catch(() => {})
      loadList()
      if (viewRef.current === 'requests') refreshNotifications()
    }
    document.addEventListener('visibilitychange', onVisible)
    return () => document.removeEventListener('visibilitychange', onVisible)
  }, [])

  /** A message of the open chat was recalled or got a reaction, here or on the other side. */
  const applyMessageUpdate = (msg) => {
    setChatHistory(h => h.map(m => m.id === msg.id ? msg
      : msg.deleted_at && m.reply_to?.id === msg.id ? { ...m, reply_to: { id: msg.id, sender: null, content: null } }
      : m))
    if (!msg.deleted_at) return
    setReplyTo(r => r?.id === msg.id ? null : r)
    loadConversations()
  }

  const changeMessage = async (request) => {
    const d = await request
    if (d.ok) applyMessageUpdate(d.message)
    else flash(errText(d, t, 'friends.msg.failed'), 'danger')
  }

  // ── Socket ──────────────────────────────────────────────────────────────────
  /* The connection itself is owned by SocketProvider and lives for the whole
     session; this page only attaches the handlers it needs and detaches them
     on unmount. It must never disconnect the socket — other pages and the
     notification badge are listening on the same one.

     Friend and contact requests are handled in NotificationsProvider so they
     arrive wherever the user is; what stays here is presence, the open
     conversation, the Chats list, and send errors. */
  useEffect(() => {
    if (!socket) return

    const askOnline  = () => socket.emit('friends_get_online')
    const onReconnect = () => { askOnline(); refreshOffers().catch(() => {}) }
    const onOnline   = ({ online }) => setOnlineSet(new Set(online))
    const onAccepted = ({ from_user }) => {
      flash(t('friends.toast.acceptedYou', { name: from_user }), 'success')
      loadFriends(); loadConversations()
    }
    const onChatMessage = (msg) => {
      const sys = parseSystemMessage(msg.content)
      if (sys && (sys.kind === 'offer' || sys.kind === 'offer_update')) {
        setOfferStates(previous => mergeOfferRows(previous, [sys.data]))
      }
      if (sys && ['listing', 'offer_update', 'reserved', 'sold', 'sold_update'].includes(sys.kind)) refreshListing(sys.data.listing_id)
      const chat = activeChatRef.current
      const [sa, sb] = msg.room_key.split(':')
      const other = sa === user.username ? sb : sa
      // Keep the Chats list current without a refetch: move the row up and
      // rewrite its last line. A brand-new correspondent gets a refetch,
      // because the identity (name, avatar) is not on the message.
      setConversations(prev => {
        const idx = prev.findIndex(c => c.username === other)
        if (idx < 0) { loadConversations(); return prev }
        const isOpen = chat && chat.username === other
        const row = { ...prev[idx], last_sender: msg.sender, last_content: msg.content, last_at: msg.created_at,
                      unread: (msg.sender === user.username || isOpen) ? 0 : (prev[idx].unread || 0) + 1 }
        return [row, ...prev.filter((_, i) => i !== idx)]
      })
      if (!chat) return
      const [ua, ub] = [user.username, chat.username].sort()
      if (msg.room_key !== `${ua}:${ub}`) return
      setChatHistory(h => {
        // Author's echo swaps the pending bubble in place so the clock on
        // the message stays the server one, not the local optimistic time.
        if (msg.client_id) {
          const idx = h.findIndex(m => m._client_id === msg.client_id)
          if (idx >= 0) {
            const t = pendingTimers.current.get(msg.client_id)
            if (t) { clearTimeout(t); pendingTimers.current.delete(msg.client_id) }
            const next = h.slice()
            next[idx] = { ...msg, _state: 'sent' }
            return next
          }
        }
        return h.some(m => m.id && m.id === msg.id) ? h : [...h, msg]
      })
      if (msg.sender !== user.username) {
        api.post(`/api/friends/${chat.username}/read`)
      }
    }
    const onChatError = ({ message, client_id }) => {
      if (client_id) {
        const t = pendingTimers.current.get(client_id)
        if (t) { clearTimeout(t); pendingTimers.current.delete(client_id) }
        setChatHistory(h => h.map(m => m._client_id === client_id ? { ...m, _state: 'failed', _error: message } : m))
      }
      flash(message, 'danger')
    }
    // A contact request I sent was answered: flip the chip for that person.
    const onContactResolved = ({ action, responder, requester }) => {
      if (requester === user.username) {
        setContactStatusMap(prev => ({ ...prev, [responder]: action === 'approve' ? 'approved' : 'declined' }))
      }
    }

    if (socket.connected) askOnline()
    socket.on('connect', onReconnect)
    socket.on('online_list', onOnline)
    socket.on('friend_accepted', onAccepted)
    socket.on('chat_message', onChatMessage)
    socket.on('chat_message_update', applyMessageUpdate)
    socket.on('chat_error', onChatError)
    socket.on('contact_request_resolved', onContactResolved)

    return () => {
      socket.off('connect', onReconnect)
      socket.off('online_list', onOnline)
      socket.off('friend_accepted', onAccepted)
      socket.off('chat_message', onChatMessage)
      socket.off('chat_message_update', applyMessageUpdate)
      socket.off('chat_error', onChatError)
      socket.off('contact_request_resolved', onContactResolved)
    }
  }, [socket, user.username])

  // Toast the requests that NotificationsProvider received, but only while
  // this page is the one on screen.
  useSocketEvent('friend_request_incoming', () => flash(t('friends.toast.newFriendRequest'), 'info'))
  useSocketEvent('contact_request_incoming', () => flash(t('friends.toast.newContactRequest'), 'info'))
  useSocketEvent('meetup_reminder', (d) => {
    flash(t('friends.toast.meetupSoon', { title: d.title || t('friends.toast.checkChat') }), 'info')
  })

  // Auto-scroll the message column, not the page — scrollIntoView on a
  // two-pane layout drags the whole document down and hides the header.
  // On open, jump to the newest. After that, follow new messages only while
  // the reader is already near the bottom — someone scrolled up reading last
  // month should not be yanked down by every incoming line.
  const stickToBottom = useRef(true)
  const preservedHeight = useRef(null)   // scrollHeight before an older page is prepended
  // While the reader is scrolled up, partner messages that land below the
  // fold are counted into a "↓ n new messages" pill instead of moving the
  // list. `seenTail` is the newest message the reader has actually been
  // shown at the bottom; everything after it from the partner is unseen.
  // Matched by client id as well as id, because the author's echo swaps a
  // pending bubble's temp id for the server one (and keeps the client id
  // under `client_id`). The tail's index is kept as a floor so a tail that
  // vanished from the list can never make the whole history count as new.
  const [newBelow, setNewBelow] = useState(0)
  const seenTail = useRef(null)            // { msg, len }
  const prevHistoryLen = useRef(0)
  const clientIdOf = (m) => m._client_id || m.client_id
  const sameMsg = (a, b) => !!a && !!b && ((clientIdOf(a) && clientIdOf(a) === clientIdOf(b)) || a.id === b.id)
  const markTailSeen = (history) => {
    seenTail.current = { msg: history[history.length - 1] || null, len: history.length }
    setNewBelow(0)
  }
  // Layout effects: pin before a late scroll event, from clearing the last
  // chat or from a taller card, can pass for the reader scrolling up.
  useLayoutEffect(() => {
    const el = msgsRef.current
    if (!el) return
    // Loading older messages prepends rows: keep the viewport anchored to
    // the message the reader was already looking at instead of yanking them
    // further up by the newly inserted height.
    const prevLen = prevHistoryLen.current
    prevHistoryLen.current = chatHistory.length
    if (preservedHeight.current != null) {
      el.scrollTop = el.scrollHeight - preservedHeight.current
      preservedHeight.current = null
      // Older rows went in above the tail: shift its index floor with them.
      if (seenTail.current) seenTail.current.len += chatHistory.length - prevLen
      return
    }
    if (stickToBottom.current) {
      el.scrollTop = el.scrollHeight
      markTailSeen(chatHistory)
      return
    }
    const tail = seenTail.current || { msg: null, len: 0 }
    let unseen = 0
    for (let i = chatHistory.length - 1; i >= 0; i--) {
      const m = chatHistory[i]
      if (i < tail.len || sameMsg(m, tail.msg)) break
      if (m.sender !== user.username) unseen++
    }
    setNewBelow(unseen)
  }, [chatHistory])

  // The pill: jump to the newest message and go back to following the
  // conversation. Clearing the count here means the pill is gone before the
  // (smooth) scroll settles, instead of flickering through onMsgsScroll.
  const jumpToNewest = () => {
    const el = msgsRef.current
    if (!el) return
    stickToBottom.current = true
    markTailSeen(chatHistory)
    const reduce = typeof window.matchMedia === 'function' && window.matchMedia('(prefers-reduced-motion: reduce)').matches
    el.scrollTo({ top: el.scrollHeight, behavior: reduce ? 'auto' : 'smooth' })
  }

  // The '+' panel opens below the composer and pushes the message column up
  // by shrinking it. A scroll container that shrinks keeps its scrollTop, so
  // the newest message would slide under the composer edge frame by frame.
  // Re-pin to the bottom on every size change while the reader is already
  // there — this also covers the keyboard rising and window resizes. The
  // observer is attached whenever the message column mounts (chat opened).
  useEffect(() => {
    const el = msgsRef.current
    if (!el || typeof ResizeObserver === 'undefined') return
    const ro = new ResizeObserver(() => {
      if (stickToBottom.current) el.scrollTop = el.scrollHeight
    })
    ro.observe(el)
    return () => ro.disconnect()
  }, [activeChat?.username])

  // Once the deals load, a review card gains its button and the bar appears above.
  useLayoutEffect(() => {
    const el = msgsRef.current
    if (el && stickToBottom.current) el.scrollTop = el.scrollHeight
  }, [pendingDeals])

  // Belt-and-braces for the panel transition: once the height animation
  // settles, make sure the last message is fully visible.
  const onPlusPanelSettled = (e) => {
    if (e.target !== e.currentTarget) return
    const el = msgsRef.current
    if (el && stickToBottom.current) el.scrollTop = el.scrollHeight
  }

  const chatHasMoreRef    = useRef(false)
  const chatLoadingRef    = useRef(false)
  const activeChatForLoad = useRef(null)
  // Pending-send watchdog: a message that never gets its server echo back
  // within SEND_TIMEOUT_MS flips to the failed state so the sender can retry.
  // Keyed by client_id, cleared on echo or error.
  const pendingTimers = useRef(new Map())
  const SEND_TIMEOUT_MS = 5000
  useEffect(() => { chatHasMoreRef.current = chatHasMore },      [chatHasMore])
  useEffect(() => { chatLoadingRef.current = chatLoadingOlder }, [chatLoadingOlder])

  const loadOlder = useCallback(async () => {
    const chat = activeChatForLoad.current
    const el   = msgsRef.current
    if (!chat || !el || chatLoadingRef.current || !chatHasMoreRef.current) return
    const oldest = chatHistory[0]
    if (!oldest) return
    setChatLoadingOlder(true)
    try {
      const d = await api.get(`/api/friends/${chat.username}/history?before=${encodeURIComponent(oldest.id)}&limit=50`)
      if (d.ok) {
        preservedHeight.current = el.scrollHeight
        setChatHistory(h => {
          // Guard the double-fire: if any returned id is already on screen,
          // merge without duplicates. Messages are oldest-first inside each page.
          const seen = new Set(h.map(m => m.id))
          const fresh = d.messages.filter(m => !seen.has(m.id))
          return [...fresh, ...h]
        })
        setChatHasMore(!!d.has_more)
      }
    } finally {
      setChatLoadingOlder(false)
    }
  }, [chatHistory])

  const onMsgsScroll = () => {
    const el = msgsRef.current
    if (!el) return
    stickToBottom.current = el.scrollHeight - el.scrollTop - el.clientHeight < 80
    // Reaching the bottom by hand counts as having read everything.
    if (stickToBottom.current && newBelow) markTailSeen(chatHistory)
    if (el.scrollTop < 60) loadOlder()
  }

  // Auto-open chat if navigated here from Market with state
  useEffect(() => {
    const state = location.state
    if (!state?.openChat) return
    const friend = state.openChat
    const initialMsg = state.initialMessage || ''
    const draft      = state.interestDraft || null
    // clear navigation state so back-navigation doesn't re-trigger
    window.history.replaceState({}, '')
    openChat(friend).then(() => {
      if (draft) {
        setInterestDraft(draft)
        // The card is the message; buyers may add their own optional note.
        setChatInput(initialMsg)
      } else if (initialMsg) {
        setChatInput(initialMsg)
      }
    })
  }, [])

  // Links from notifications and shared group links: ?with=<username>, ?g=<group id>.
  useEffect(() => {
    const params = new URLSearchParams(location.search)
    const who = params.get('with')
    const gid = params.get('g')
    if (who == null && gid == null) return
    navigate(location.pathname, { replace: true })
    if (who) openChat(who)
    else if (GROUP_ID.test(gid)) openGroupById(gid)
  }, [location.search])

  // ── Actions ─────────────────────────────────────────────────────────────────
  const sendRequest = async (toUser) => {
    const d = await api.post('/api/friends/requests', { to_user: toUser })
    if (d.ok) { setSentSet(s => new Set([...s, toUser])); flash(t('friends.toast.requestSent')) }
    else flash(d.error, 'danger')
  }

  const respond = async (reqId, action) => {
    const d = await api.put(`/api/friends/requests/${reqId}`, { action })
    if (d.ok) {
      dismissFriendRequest(reqId)
      if (action === 'accept') { flash(t('friends.toast.friendAdded')); loadFriends(); loadConversations() }
    } else flash(d.error, 'danger')
  }

  const unfriend = async () => {
    const { username } = confirmUnfriend
    const d = await api.delete(`/api/friends/${username}`)
    setConfirmUnfriend(null)
    if (d.ok) {
      setFriends(prev => prev.filter(f => f.username !== username))
      setConversations(prev => prev.map(c => c.username === username ? { ...c, is_friend: false } : c))
      flash(t('friends.toast.removed'))
    } else flash(d.error, 'danger')
  }

  const clearChats = async () => {
    const { username } = confirmClear   // none: every private chat
    const d = await api.delete(username ? `/api/friends/${username}/history` : '/api/friends/conversations')
    setConfirmClear(null)
    if (!d.ok) { flash(d.error, 'danger'); return }
    if (!username || activeChatRef.current?.username === username) {
      setChatHistory([])
      setChatHasMore(false)
      setReplyTo(null)
    }
    loadConversations()
    refreshNotifications()
  }

  const loadHistory = async (person) => {
    setChatLoad({})
    const d = await api.get(`/api/friends/${person.username}/history?limit=50`)
    if (activeChatRef.current?.username !== person.username) return   // another chat was opened meanwhile
    setChatLoad(d.ok ? null : { failed: d })
    if (d.ok) {
      setChatHistory(d.messages)
      setChatHasMore(!!d.has_more)
    }
  }

  /** Show a group, the group finder or the new-group form instead of a friend. */
  const openSide = (next) => {
    closeChat()
    setSide(next)
  }

  const openGroupById = async (gid) => {
    let d = await api.get(`/api/groups/${gid}`)
    if (!d.ok) d = await api.get(`/api/groups/${gid}/preview`)
    if (d.ok) openSide({ kind: 'group', group: d.group })   // a group that is gone leaves the list as it is
  }

  /** `who` is a person ({ username, display_name, … }) or just a username. */
  const openChat = async (who) => {
    let person = who
    if (typeof who === 'string') {
      const d = await api.get(`/api/auth/users/${encodeURIComponent(who)}/public`)
      person = d.ok ? d.user : { username: who, display_name: who }
    }
    setSide(null)
    activeChatRef.current = person
    activeChatForLoad.current = person
    // NotificationsProvider listens for every message app-wide; this tells it
    // not to raise a badge for the conversation already on screen.
    window.__hzActiveChatWith = person.username
    // Drop pending bubbles from a previous conversation — they belong to
    // another room_key and would reappear on the wrong screen on reload.
    pendingTimers.current.forEach(t => clearTimeout(t))
    pendingTimers.current.clear()
    setActiveChat(person)
    setInterestDraft(null)
    setOfferSheetOpen(false)
    setChatHistory([])
    setChatHasMore(false)
    setChatLoadingOlder(false)
    stickToBottom.current = true
    preservedHeight.current = null
    seenTail.current = null          // the pill count belongs to one conversation too
    setNewBelow(0)
    setChatInput('')                 // a draft belongs to one conversation
    setPicture(null)
    setReplyTo(null)
    stickers.setOpen(false)
    clearUnread(person.username)
    setConversations(prev => prev.map(c => c.username === person.username ? { ...c, unread: 0 } : c))
    api.post(`/api/friends/${person.username}/read`)
    await loadHistory(person)
    // preventScroll: a plain focus() scrolls every overflow-hidden ancestor
    // to reveal the input, which drags the shell's content out of frame.
    // Only with a real pointer: on a phone a programmatic focus raises no
    // keyboard on iOS but still leaves the field focused, and iOS then treats
    // the next tap as a re-focus (scroll, zoom) of a field it never showed.
    if (window.matchMedia('(hover: hover) and (pointer: fine)').matches) {
      requestAnimationFrame(() => inputRef.current?.focus({ preventScroll: true }))
    }
    return person
  }

  const closeChat = () => {
    activeChatRef.current = null
    activeChatForLoad.current = null
    window.__hzActiveChatWith = null
    setActiveChat(null)
    setSide(null)
    setInterestDraft(null)
    setOfferSheetOpen(false)
    setChatHistory([])
    setChatHasMore(false)
    setChatLoadingOlder(false)
    seenTail.current = null
    setNewBelow(0)
  }

  // Escape closes the open pane, but never while a field with text in it has
  // focus, and never a half-filled new-group form.
  useEffect(() => {
    if (!paneKey || side?.kind === 'create') return
    const onKey = (e) => {
      if (e.key !== 'Escape') return
      if (e.target?.value) return
      closeChat()
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [paneKey, side?.kind])

  // Leaving the page entirely counts as closing the conversation.
  useEffect(() => () => {
    window.__hzActiveChatWith = null
    pendingTimers.current.forEach(t => clearTimeout(t))
    pendingTimers.current.clear()
  }, [])

  const emitChat = (chat, content, clientId, replyId) => {
    // A failed emit (socket not connected) leaves the pending bubble
    // without an echo — the watchdog flips it to failed after the timeout.
    try {
      socket?.emit('chat_send', { to_user: chat.username, content, client_id: clientId, reply_to: replyId })
    } catch (_) { /* handled by watchdog */ }
    const timer = setTimeout(() => {
      pendingTimers.current.delete(clientId)
      setChatHistory(h => h.map(m => m._client_id === clientId && m._state === 'sending'
        ? { ...m, _state: 'failed', _error: t('friends.toast.unreachable') }
        : m))
    }, SEND_TIMEOUT_MS)
    pendingTimers.current.set(clientId, timer)
  }

  // One-tap canned reply from a chat card: same path as typing it, so the
  // pending bubble, echo swap and retry all behave the same.
  const sendText = (text) => {
    if (!activeChat || !text) return
    const clientId = insertPending(activeChat, text)
    emitChat(activeChat, text, clientId)
  }

  // A server-authored card merged into the open conversation by id. The
  // socket echo carries the same id, so whichever arrives second is dropped.
  const mergeCard = (withUser, msg) => {
    if (!msg || typeof msg !== 'object' || !msg.id || activeChatRef.current?.username !== withUser) return
    stickToBottom.current = true
    setChatHistory(h => h.some(m => m.id === msg.id) ? h : [...h, msg])
  }

  // Share my contact: the sender previews exactly which fields leave the
  // profile. Nothing is sent until Send. Values come from the stored profile;
  // the client never types a contact card.
  const shareOptions = () => [
    { key: 'phone',   label: t('friends.contact.phone'),   value: (user?.phone || '').trim(),  fields: ['phone'] },
    { key: 'wechat',  label: t('friends.contact.wechat'),  value: (user?.wechat || '').trim(), fields: ['wechat'] },
    { key: 'address', label: t('friends.contact.address'), value: [user?.address, user?.address2, user?.postal_code].filter(Boolean).join('  '),
      fields: ['address', 'address2', 'postal_code'] },
  ].filter(o => o.value)

  const openSharePreview = () => {
    const opts = shareOptions()
    if (!opts.length) {
      flash(t('friends.toast.addContactFirst'), 'danger')
      return
    }
    setSharePick(opts.map(o => o.key))
    setShareOpen(true)
  }

  const sendShare = async () => {
    if (!activeChat || !sharePick.length) return
    const fields = shareOptions()
      .filter(o => sharePick.includes(o.key))
      .flatMap(o => o.fields)
    if (!fields.length) return
    setShareBusy(true)
    try {
      const to = activeChat.username
      const d  = await api.post(`/api/friends/${encodeURIComponent(to)}/contact/share`, { fields })
      if (d.ok) { mergeCard(to, d.card); setShareOpen(false) }
      else flash(d.error || t('friends.toast.shareFailed'), 'danger')
    } finally {
      setShareBusy(false)
    }
  }

  // What this chat already knows about the partner's contact, read off the
  // loaded history. The latest [sys:contact] card they sent wins; a request
  // of mine counts as pending until a contact card or a declined update
  // answers it. Both drive "Ask contact" and the bar above the messages.
  const partnerContactState = (() => {
    const partner = activeChat?.username
    const me      = user?.username
    if (!partner) return { card: null, pendingRequest: null }
    const answered = new Set()
    let card = null, pendingRequest = null
    for (const m of chatHistory) {
      const sys = parseSystemMessage(m.content)
      if (!sys) continue
      if (sys.kind === 'contact' && sys.data?.owner === partner) card = m
      if (sys.kind === 'contact' && sys.data?.request_id) answered.add(sys.data.request_id)
      if (sys.kind === 'contact_request_update' && sys.data?.request_id) answered.add(sys.data.request_id)
    }
    for (let i = chatHistory.length - 1; i >= 0; i--) {
      const sys = parseSystemMessage(chatHistory[i].content)
      if (sys?.kind === 'contact_request' && sys.data?.from_user === me && !answered.has(sys.data.request_id)) {
        pendingRequest = chatHistory[i]; break
      }
    }
    return { card, pendingRequest }
  })()

  // Scroll a message into view and pulse it, so "open that card" lands the
  // reader on the card rather than only on a sheet.
  const [highlightId, jumpToMessage] = useJumpToMessage()
  const scrollToMessage = (msgId) => {
    const found = jumpToMessage(msgId)
    if (found) stickToBottom.current = false
    return found
  }

  // Open the partner's contact as a sheet. A card in the chat is the source
  // of truth when there is one (it is server-authored and already here);
  // otherwise an approved request lets us fetch it.
  const openPartnerContact = async ({ scroll = true } = {}) => {
    if (!activeChat) return
    const { card } = partnerContactState
    if (card) {
      const sys = parseSystemMessage(card.content)
      if (scroll) scrollToMessage(card.id)
      setContactModal({
        name: nameOf(activeChat),
        ...(sys.data.fields || {}),
        shared_at: card.created_at,
      })
      return
    }
    if (contactStatusMap[activeChat.username] === 'approved') { showContact(activeChat); return }
    flash(t('friends.toast.noContactYet'), 'info')
  }

  // "Ask contact" is context-aware. If they already shared a card, open it;
  // if my request is pending, show that card instead of asking again; if
  // access is approved, open the contact. Only with nothing in hand does it
  // send a [sys:contact_request] (friends) or a plain question (anyone else).
  const askContact = () => {
    if (!activeChat) return
    const { card, pendingRequest } = partnerContactState
    if (card) { openPartnerContact(); return }
    const st = contactStatusMap[activeChat.username]
    if (pendingRequest || st === 'pending') {
      if (pendingRequest) scrollToMessage(pendingRequest.id)
      flash(t('friends.toast.alreadyAsked'), 'info')
      return
    }
    if (st === 'approved') { showContact(activeChat); return }
    if (!isFriend(activeChat.username)) {
      sendText(t('friends.toast.askContactMsg'))
      return
    }
    requestContact(activeChat.username)
  }

  const updateOffer = async (offer, action) => {
    const endpoint = action === 'withdraw' ? 'withdraw' : 'respond'
    const res = await api.post(`/api/market/offers/${encodeURIComponent(offer.offer_id)}/${endpoint}`, action === 'withdraw' ? {} : { action })
    if (!res.ok) {
      await refreshOffers().catch(() => {})
      throw new Error(errText(res, t, 'friends.card.offerActionFailed'))
    }
    if (res.offer) setOfferStates(previous => mergeOfferRows(previous, [res.offer]))
    if (res.listing) publishListing(offer.listing_id, res.listing)
    await refreshOffers().catch(() => {})
    flash(t(action === 'accept' ? 'market.offer.accepted' : action === 'decline' ? 'market.offer.declined' : 'market.offer.withdrawn'))
  }
  const onOfferRespond = async (offer, action) => {
    if (action === 'accept') {
      const res = await api.get(`/api/market/listings/${encodeURIComponent(offer.listing_id)}?track=0`)
      if (!res.ok || !res.listing) throw new Error(errText(res, t, 'friends.card.offerActionFailed'))
      publishListing(offer.listing_id, res.listing)
      if (res.listing.status === 'reserved' && res.listing.reserved_for && res.listing.reserved_for !== offer.buyer) {
        setOfferAcceptTarget({ ...offer, held_for_display: res.listing.reserved_for_display || t('common.member') })
        return
      }
    }
    await updateOffer(offer, action)
  }
  const confirmOfferAccept = async () => {
    if (!offerAcceptTarget) return
    setOfferAcceptBusy(true)
    try { await updateOffer(offerAcceptTarget, 'accept'); setOfferAcceptTarget(null) }
    catch (error) { flash(error.message, 'danger') }
    finally { setOfferAcceptBusy(false) }
  }

  const onMeetupRespond = async (meetupId, action) => {
    const res = await api.post(`/api/market/meetup/${encodeURIComponent(meetupId)}/respond`, { action })
    if (!res.ok) throw new Error(res.error || 'Failed')
  }

  // Either party may call off a live meetup; the card asks for a confirm
  // first and the server posts the [sys:meetup_update] both chats fold in.
  const confirmMeetupCancel = async () => {
    const target = meetupCancelTarget
    if (!target) return
    setMeetupCancelBusy(true)
    try {
      const res = await api.post(`/api/market/meetup/${encodeURIComponent(target.meetup_id)}/cancel`, {})
      if (!res.ok) { flash(res.error || t('friends.toast.cancelMeetupFailed'), 'danger'); return }
      flash(target.status === 'pending' ? t('friends.toast.proposalWithdrawn') : t('friends.toast.meetupCancelled'), 'success')
      setMeetupCancelTarget(null)
    } finally {
      setMeetupCancelBusy(false)
    }
  }

  // "Propose new time" on an accepted card and the "+" menu both open the
  // same picker (default now + 1 h). The server supersedes the old slot.
  const openMeetupPicker = () => setMeetupPickerOpen(true)

  // The listings this chat is about: the attached draft, then the cards, latest first.
  // A review comes after the trade, when the talk may be about another item.
  const chatListingIds = [...new Set([interestDraft?.listingId,
    ...chatHistory.map(m => parseSystemMessage(m.content)).map(s => s?.kind !== 'reviewed' && s?.data.listing_id).reverse()].filter(Boolean))]

  // Theirs, not one I shared after it.
  const offerListing = useListings(chatListingIds).find(l => l && l.seller_username === activeChat?.username)
  const canMakeOffer = !!(offerListing?.negotiable && ['active', 'reserved'].includes(offerListing.status))

  // Returns false to keep the picker open on failure.
  const proposeMeetup = async (atUtc) => {
    if (!activeChat) return false
    const [listing_id] = chatListingIds
    if (!listing_id) {
      flash(t('friends.toast.noListing'), 'danger')
      return false
    }
    const res = await api.post('/api/market/meetup', { listing_id, at: atUtc, buyer: activeChat.username })
    if (!res.ok) { flash(res.error || t('friends.toast.proposeFailed'), 'danger'); return false }
    // The server echoes the cards via socket; no local insert needed.
    flash(res.superseded?.length ? t('friends.toast.newTimeProposed') : t('friends.toast.meetupProposed'), 'success')
    return true
  }

  const insertPending = (chat, content, reply = null) => {
    const clientId  = `c-${Date.now()}-${Math.random().toString(36).slice(2, 8)}`
    const createdAt = new Date().toISOString()
    const row = {
      id: clientId,                    // temp id so React keys stay unique
      _client_id: clientId,
      _state: 'sending',
      sender: user.username,
      room_key: [user.username, chat.username].sort().join(':'),
      content,
      created_at: createdAt,
      reply_to: reply && { id: reply.id, sender: reply.sender, content: reply.content },
    }
    if (activeChatRef.current?.username !== chat.username) return clientId   // another chat was opened while a picture uploaded
    setChatHistory(h => [...h, row])
    stickToBottom.current = true
    return clientId
  }

  const sendMessage = async () => {
    if (!activeChat) return
    const text = stickers.stored.trim()
    if (!text && !interestDraft && !picture) return
    if (stickers.over) { flash(t('stickers.full'), 'warning'); return }

    // If the user has an interest draft attached, post that first so the
    // interest bubble lands before any free-form note. The backend writes the
    // sys:interest row as its own message. Merge the HTTP response by id,
    // so it appears even when the socket is disconnected.
    if (interestDraft) {
      if (sendingInterest.current) return
      sendingInterest.current = true
      try {
        const r = await api.post(`/api/market/listings/${interestDraft.listingId}/interest`)
        if (!r.ok) { flash(r.error || t('friends.toast.interestFailed'), 'danger'); return }
        if (r.message && activeChatRef.current?.username === activeChat.username) {
          setChatHistory(h => h.some(m => m.id === r.message.id) ? h : [...h, r.message])
        }
      } catch (e) {
        flash(t('friends.toast.interestFailed'), 'danger')
        return
      } finally {
        sendingInterest.current = false
      }
      setInterestDraft(null)
    }

    if (text) {
      const clientId = insertPending(activeChat, text, replyTo)
      emitChat(activeChat, text, clientId, replyTo?.id)
      setReplyTo(null)
    }
    setChatInput('')

    if (picture) {
      setPicture(null)
      // Not sent: it goes back over the composer, unless something else is there by now.
      if (!await sendImage(picture) && activeChatRef.current?.username === activeChat.username) setPicture(p => p || picture)
    }
  }

  const retryMessage = (row) => {
    if (!activeChat) return
    const clientId = row._client_id
    const existing = pendingTimers.current.get(clientId)
    if (existing) { clearTimeout(existing); pendingTimers.current.delete(clientId) }
    setChatHistory(h => h.map(m => m._client_id === clientId
      ? { ...m, _state: 'sending', _error: undefined }
      : m))
    emitChat(activeChat, row.content, clientId, row.reply_to?.id)
  }

  const [uploadingImage, setUploadingImage] = useState(false)
  const chatFileRef = useRef(null)

  const imageFits = (file) => {
    const problem = !/^image\/(jpeg|png|gif|webp)$/.test(file.type) ? 'imagesOnly' : file.size > 5 * 1024 * 1024 ? 'imageTooLarge' : null
    if (problem) flash(t(`friends.toast.${problem}`), 'danger')
    return !problem
  }

  const onPaste = (e) => {
    const file = pastedPicture(e.clipboardData)
    if (!file) { stickers.fieldProps.onPaste(e); return }
    e.preventDefault()
    if (imageFits(file)) setPicture(file)
  }

  /** Whether the picture went out. */
  const sendImage = async (file) => {
    if (!file || !activeChat || !imageFits(file)) return false
    setUploadingImage(true)
    const answering = replyTo
    try {
      const form = new FormData()
      form.append('image', file)
      const r = await fetch('/api/friends/chat/upload', { method: 'POST', body: form, credentials: 'include' })
      const d = await r.json()
      if (!d.ok) { flash(d.error || t('friends.toast.uploadFailed'), 'danger'); return false }
      // Treat an image like a text message: optimistic bubble + watchdog.
      const content  = `[img]${d.url}`
      const reply = replyToRef.current === answering ? answering : null   // cancelled or sent with other words meanwhile
      const clientId = insertPending(activeChat, content, reply)
      emitChat(activeChat, content, clientId, reply?.id)
      if (reply) setReplyTo(null)
      return true
    } catch (e) {
      flash(t('friends.toast.uploadFailed'), 'danger')
      return false
    } finally {
      setUploadingImage(false)
      if (chatFileRef.current) chatFileRef.current.value = ''
    }
  }

  const showContact = async (person) => {
    const d = await api.get(`/api/friends/${person.username}/contact`)
    if (d.ok) setContactModal({
      name: nameOf(person),
      phone: d.phone, wechat: d.wechat,
      address: d.address, address2: d.address2, postal_code: d.postal_code,
    })
    else flash(d.error, 'danger')
  }

  const requestContact = async (username) => {
    const d = await api.post(`/api/friends/${username}/contact/request`)
    if (d.ok) {
      setContactStatusMap(prev => ({ ...prev, [username]: 'pending' }))
      mergeCard(username, d.card)
      flash(t('friends.toast.contactRequestSent'))
    } else {
      if (/^contact is hidden$/i.test(d.error || '')) setContactStatusMap(prev => ({ ...prev, [username]: 'hidden' }))
      flash(d.error, 'danger')
    }
  }

  const myContactEmpty = () =>
    !(user?.phone || '').trim() && !(user?.wechat || '').trim()

  const respondContact = async (reqId, action, fromUser, { skipPrompt = false } = {}) => {
    // Approving while your own phone+WeChat are empty is the main gap: the
    // other side gets a blank contact card and no way to reach you. Nudge
    // once before sending; the user can still proceed.
    if (action === 'approve' && !skipPrompt && myContactEmpty()) {
      setApprovePrompt({ reqId, fromUser })
      return
    }
    const d = await api.put(`/api/friends/contact/requests/${reqId}`, { action })
    if (d.ok) {
      mergeCard(fromUser, d.card)
      dismissContactRequest(reqId)
      if (action === 'approve' && d.no_contact) {
        flash(d.message || t('friends.toast.sharedNoContact'), 'warning')
      } else {
        flash(action === 'approve' ? t('friends.toast.contactShared') : t('friends.toast.requestDeclined'))
      }
    } else flash(d.error, 'danger')
  }

  // The "···" in the chat header.
  const personMenu = (p) => {
    const items = [{ label: t('friends.menu.viewProfile'), icon: 'fa-user', onClick: () => navigate(`/u/${p.username}`) }]
    if (isFriend(p.username)) {
      items.push({ label: t('friends.menu.remark'), icon: 'fa-pen', onClick: () => setRemarkFor(friendOf.get(p.username)) })
      items.push({ label: t('friends.menu.removeFriend'), icon: 'fa-user-minus', danger: true,
                   onClick: () => setConfirmUnfriend(p) })
    } else if (!sentSet.has(p.username)) {
      items.push({ label: t('friends.menu.addFriend'), icon: 'fa-user-plus', onClick: () => sendRequest(p.username) })
    }
    if (chatHistory.length > 0) items.push({ label: t('friends.clear.menu'), icon: 'fa-broom', danger: true, onClick: () => setConfirmClear(p) })
    return items
  }

  const decideGroupRequest = async (req, action) => {
    const d = await api.post(`/api/groups/${req.group_id}/requests/${req.id}`, { action })
    if (!d.ok) { flash(d.error, 'danger'); return }
    dismissGroupRequest(req.id)
    flash(t(action === 'accept' ? 'groups.toast.requestAccepted' : 'groups.toast.requestDeclined'))
    loadGroups()
  }

  // Everyone waiting on an answer, newest first; the first one is the line
  // under Requests in the list. `line` is its wording.
  const requests = [
    ...pending.map(r => ({ ...r, line: 'friends.requests.friendLine' })),
    ...groupRequests.map(r => ({ ...r, line: 'friends.requests.groupLine' })),
  ].sort((a, b) => parseTs(b.created_at) - parseTs(a.created_at))

  const requestSections = [
    { title: 'friends.requests.friendRequests', rows: pending,
      sub: r => r.message || t('friends.requests.wantsToBeFriends'),
      yes: 'friends.requests.accept',  onYes: r => respond(r.id, 'accept'),
      no: 'friends.requests.decline',  onNo: r => respond(r.id, 'reject') },
    { title: 'friends.requests.groupSection', rows: groupRequests,
      sub: r => <>{t('friends.requests.wantsToJoin', { group: r.group_name })}{r.message && <><br />{r.message}</>}</>,
      yes: 'groups.room.accept',       onYes: r => decideGroupRequest(r, 'accept'),
      no: 'groups.room.decline',       onNo: r => decideGroupRequest(r, 'decline') },
  ]

  const matches = (...names) => names.join(' ').toLowerCase().includes(chatFilter.trim().toLowerCase())
  const newestFirst = (a, b) => parseTs(b.last_at || 0) - parseTs(a.last_at || 0)
  const groupRows = groups.filter(g => matches(g.name)).sort(newestFirst)
  const chatRows  = conversations.filter(c => matches(nameOf(c), c.display_name, c.username)).sort(newestFirst)
  const searchingChats = !!chatFilter.trim()
  const talkedTo = new Set(conversations.map(c => c.username))
  // A search shows a person once: their chat, or the friend when there is none.
  const friendRows = friends
    .filter(f => !(searchingChats && talkedTo.has(f.username)) && matches(nameOf(f), f.display_name, f.username))
    .sort((a, b) => nameOf(a).localeCompare(nameOf(b)))

  const chatNameOf = (username) => username === user.username ? t('friends.you') : nameOf(activeChat)
  /** What a bubble or the reply bar shows of another message. */
  const quoteOf = ({ sender, content }) => ({
    name: chatNameOf(sender),
    text: content == null ? null : <StickerText text={previewText(content, false, t, fmt, lang)} />,
  })

  // ── Render ──────────────────────────────────────────────────────────────────
  return (
    <div className={`fr-page page-shell${activeChat || side ? ' is-chat' : ''}`}>
      <Toast toast={toast} assertive />

      {shareOpen && (
        <Modal onClose={() => setShareOpen(false)} title={t('friends.contact.shareTitle')} className="share-contact-modal" scrollable={false}>
          {({ titleId }) => (
            <>
              <div className="modal-header">
                <h5 className="modal-title fw-semibold" id={titleId} style={{ fontSize: '1rem' }}>{t('friends.contact.shareTitle')}</h5>
                <button type="button" className="btn-close" aria-label={t('friends.pane.close')} onClick={() => setShareOpen(false)} />
              </div>
              <div className="modal-body px-3 py-2">
                <p className="small text-muted mb-2">{t('friends.contact.shareIntro')}</p>
                {shareOptions().map(o => (
                  <label key={o.key} className="share-contact-option d-flex align-items-center gap-2 py-2 border-bottom">
                    <input type="checkbox" className="form-check-input mt-0"
                           checked={sharePick.includes(o.key)}
                           onChange={e => setSharePick(prev => e.target.checked ? [...prev, o.key] : prev.filter(k => k !== o.key))} />
                    <span className="flex-grow-1 overflow-hidden">
                      <span className="fw-semibold d-block">{o.label}</span>
                      <span className="fr-sub d-block text-truncate">{o.value}</span>
                    </span>
                  </label>
                ))}
              </div>
              <div className="modal-footer">
                <button type="button" className="btn btn-outline-secondary" onClick={() => setShareOpen(false)}>{t('common.cancel')}</button>
                <button type="button" className="btn btn-primary" disabled={!sharePick.length || shareBusy} onClick={sendShare}>
                  {shareBusy ? t('friends.addBtn.sending') : t('friends.contact.send')}
                </button>
              </div>
            </>
          )}
        </Modal>
      )}

      {contactModal && (
        <Modal onClose={() => setContactModal(null)} title={t('friends.contact.ofName', { name: contactModal.name })} className="contact-modal" scrollable={false}>
          {({ titleId }) => (
            <>
              <div className="modal-header">
                <h5 className="modal-title fw-semibold" id={titleId} style={{ fontSize: '1rem' }}>{t('friends.contact.ofName', { name: contactModal.name })}</h5>
                <button type="button" className="btn-close" aria-label={t('friends.pane.close')} onClick={() => setContactModal(null)} />
              </div>
              <div className="modal-body px-3 py-2">
                {contactModal.shared_at && (
                  <div className="fr-sub pt-2">
                    <i className="fas fa-id-card me-1" aria-hidden="true" />
                    {t('friends.contact.sharedInChat', { date: dayLabel(contactModal.shared_at, t, fmt) })}
                  </div>
                )}
                {[
                  { icon: 'fas fa-phone',          label: t('friends.contact.phone'),   value: contactModal.phone },
                  { icon: 'fab fa-weixin',          label: t('friends.contact.wechat'),  value: contactModal.wechat },
                  { icon: 'fas fa-map-marker-alt',  label: t('friends.contact.address'),
                    value: [contactModal.address, contactModal.address2, contactModal.postal_code].filter(Boolean).join('  ') },
                ].filter(row => row.value).map(row => (
                  <div key={row.label} className="d-flex align-items-center gap-3 py-3 border-bottom">
                    <i className={row.icon} style={{ color: 'var(--accent-text)', width: 18, textAlign: 'center' }} aria-hidden="true" />
                    <div className="flex-grow-1 overflow-hidden">
                      <div className="fr-sub">{row.label}</div>
                      <div className="fw-semibold text-truncate">{row.value}</div>
                    </div>
                    <button type="button" className="btn btn-sm btn-outline-secondary flex-shrink-0"
                            aria-label={t('friends.contact.copyField', { label: row.label })}
                            onClick={() => { navigator.clipboard.writeText(row.value); flash(t('friends.toast.copied')) }}>
                      <i className="fas fa-copy" aria-hidden="true" />
                    </button>
                  </div>
                ))}
              </div>
            </>
          )}
        </Modal>
      )}

      {remarkFor && (
        <FriendRemark friend={remarkFor} onClose={() => setRemarkFor(null)}
                      onSaved={remark => setFriends(prev => prev.map(f => f.username === remarkFor.username ? { ...f, remark } : f))} />
      )}

      {confirmUnfriend && (
        <ConfirmDialog
          title={t('friends.unfriend.title')}
          message={t('friends.unfriend.message', { name: nameOf(confirmUnfriend) })}
          confirmLabel={t('friends.unfriend.confirm')}
          onConfirm={unfriend}
          onClose={() => setConfirmUnfriend(null)}
        />
      )}

      {confirmClear && (
        <ConfirmDialog
          title={confirmClear.username ? t('friends.clear.title', { name: nameOf(confirmClear) }) : t('friends.clear.allTitle')}
          message={t(confirmClear.username ? 'friends.clear.message' : 'friends.clear.allMessage')}
          confirmLabel={t('friends.clear.do')}
          onConfirm={clearChats}
          onClose={() => setConfirmClear(null)}
        />
      )}

      {approvePrompt && (
        <Modal onClose={() => setApprovePrompt(null)} title={t('friends.contact.addFirstTitle')} scrollable={false}>
          {({ titleId }) => (
            <>
              <div className="modal-header">
                <h5 className="modal-title fw-semibold" id={titleId} style={{ fontSize: '1rem' }}>{t('friends.contact.addFirstTitle')}</h5>
                <button type="button" className="btn-close" aria-label={t('friends.pane.close')} onClick={() => setApprovePrompt(null)} />
              </div>
              <div className="modal-body">
                <p className="mb-0" style={{ color: 'var(--text-secondary)', fontSize: '.9rem' }}>
                  {t('friends.contact.addFirstBody')}
                </p>
              </div>
              <div className="modal-footer">
                <button
                  type="button"
                  className="btn btn-outline-secondary"
                  onClick={() => {
                    const p = approvePrompt
                    setApprovePrompt(null)
                    respondContact(p.reqId, 'approve', p.fromUser, { skipPrompt: true })
                  }}
                >
                  {t('friends.contact.shareAnyway')}
                </button>
                <button
                  type="button"
                  className="btn btn-primary"
                  onClick={() => {
                    setApprovePrompt(null)
                    navigate('/profile#contact')
                  }}
                >
                  {t('friends.contact.addContact')}
                </button>
              </div>
            </>
          )}
        </Modal>
      )}

      {shareListingOpen && activeChat && (
        <ShareListing to={activeChat.username} onClose={() => setShareListingOpen(false)}
                      onSent={msg => { setShareListingOpen(false); mergeCard(activeChat.username, msg) }} />
      )}
      {offerSheetOpen && canMakeOffer && (
        <OfferSheet key={offerListing.id} listing={offerListing} onClose={() => setOfferSheetOpen(false)}
                    onSent={() => { setInterestDraft(null); refreshOffers().catch(() => {}); flash(t('market.offer.sent')) }} />
      )}
      {offerAcceptTarget && (
        <ConfirmDialog title={t('market.offer.switchTitle')}
                       itemName={offerAcceptTarget.title || offerAcceptTarget.listing_title}
                       message={t('market.offer.switchBody', { name: offerAcceptTarget.held_for_display })}
                       confirmLabel={t('market.offer.switchConfirm')} destructive={false} busy={offerAcceptBusy}
                       onConfirm={confirmOfferAccept} onClose={() => setOfferAcceptTarget(null)} />
      )}
      {meetupPickerOpen && (
        <MeetupTimePicker onSubmit={proposeMeetup} onClose={() => setMeetupPickerOpen(false)} />
      )}

      {meetupCancelTarget && (
        <ConfirmDialog
          title={meetupCancelTarget.status === 'pending' ? t('friends.meetupCancel.withdrawTitle') : t('friends.meetupCancel.cancelTitle')}
          itemName={`${fmtMeetupAt(meetupCancelTarget.at)}${meetupCancelTarget.title ? ` · ${meetupCancelTarget.title}` : ''}`}
          message={meetupCancelTarget.status === 'pending'
            ? t('friends.meetupCancel.withdrawBody')
            : t('friends.meetupCancel.cancelBody')}
          confirmLabel={meetupCancelTarget.status === 'pending' ? t('friends.meetupCancel.withdrawConfirm') : t('friends.meetupCard.cancelMeetup')}
          cancelLabel={t('friends.meetupCancel.keep')}
          busy={meetupCancelBusy}
          onConfirm={confirmMeetupCancel}
          onClose={() => setMeetupCancelTarget(null)}
        />
      )}

      <PageHead title={t('nav.chats')} />

      <div className={`fr-shell${activeChat || side ? ' is-chat' : ''}`}>
        {/* ── Left rail ─────────────────────────────────────────────────────── */}
        <div className="fr-rail">
          {view === 'list' ? (
            <div className="fr-rail__top">
              <SearchBox value={chatFilter} onChange={setChatFilter} placeholder={t('friends.chats.search')} />
              <RowMenu className="fr-more--add" icon="fa-plus" label={t('friends.addMenu.aria')} items={[
                { icon: 'fa-user-plus', label: t('friends.addMenu.friend'), onClick: () => setView('add') },
                { icon: 'fa-search', label: t('friends.addMenu.findGroup'), onClick: () => openSide({ kind: 'find' }) },
                { icon: 'fa-users', label: t('friends.addMenu.newGroup'), onClick: () => openSide({ kind: 'create' }) },
              ]} />
            </div>
          ) : (
            <div className="fr-rail__top">
              <button type="button" className="btn btn-sm fr-rail__back" onClick={() => setView('list')} aria-label={t('friends.pane.back')}>
                <i className="fas fa-arrow-left" aria-hidden="true" />
              </button>
              <b>{t(view === 'requests' ? 'friends.requests.title' : 'friends.addMenu.friend')}</b>
            </div>
          )}

          {loading ? (
            <div className="text-center py-5"><HandLoader /></div>

          ) : view === 'list' ? (
            <div className="fr-list" role="list">
              {!searchingChats && (
                <ChatRow avatar={<span className="fr-bell"><i className="fas fa-bell" aria-hidden="true" /></span>}
                         name={t('friends.requests.title')} count={requests.length}
                         last={requests[0] ? t(requests[0].line, { name: senderOf(requests[0]), group: requests[0].group_name })
                                           : t('friends.requests.empty')}
                         onClick={() => setView('requests')} />
              )}
              <ListSection id="groups" label={t('friends.chats.groupsSection')} locked={searchingChats}
                           unread={groupRows.reduce((n, g) => n + (groupUnread[g.id] || 0), 0)}>
                {groupRows.map(g => (
                  <ChatRow key={g.id} current={side?.group?.id === g.id}
                           avatar={<Avatar group display={g.name} avatar={g.cover_url} size={44} />}
                           name={g.name} time={listTime(g.last_at, t, fmt)} count={groupUnread[g.id]}
                           last={g.last_content
                             ? <>{g.replied_to_me && groupUnread[g.id] > 0 && <b className="fr-conv__reply">{t('friends.chats.repliedToYou')} </b>}
                                 {g.last_sender === user.username ? t('friends.youPrefix') : t('friends.chats.from', { name: displayNameOr(g.last_sender_display, t('groups.neutralLabel')) })}
                                 <StickerText text={g.last_content} /></>
                             : t('groups.noMessages')}
                           onClick={() => openSide({ kind: 'group', group: g })} />
                ))}
              </ListSection>
              <ListSection id="private" label={t('friends.chats.privateSection')} locked={searchingChats}
                           unread={chatRows.reduce((n, c) => n + c.unread, 0)}
                           action={!searchingChats && (
                             <button type="button" className="fr-sec__act" title={t('friends.clear.all')} aria-label={t('friends.clear.all')}
                                     onClick={() => setConfirmClear({})}>
                               <i className="fas fa-broom" aria-hidden="true" />{t('friends.clear.do')}
                             </button>
                           )}>
                {chatRows.map(c => (
                  <SwipeRow key={c.username} icon="fa-broom" text={t('friends.clear.do')}
                            label={t('friends.clear.one', { name: nameOf(c) })} onAction={() => setConfirmClear(c)}>
                    <ChatRow current={activeChat?.username === c.username}
                             avatar={<Avatar display={nameOf(c)} avatar={c.avatar_url} size={44} online={onlineSet.has(c.username)} />}
                             name={nameOf(c)} time={listTime(c.last_at, t, fmt)} count={c.unread}
                             last={<StickerText text={previewText(c.last_content, c.last_sender === user.username, t, fmt, lang)} />}
                             onClick={() => openChat(c)}>
                      {!c.is_friend && (
                        <span className="fr-chip fr-chip--warn fr-chip--xs">
                          <i className="fas fa-user-plus" aria-hidden="true" />{t('friends.chats.notFriends')}
                        </span>
                      )}
                    </ChatRow>
                  </SwipeRow>
                ))}
              </ListSection>
              <ListSection id="friends" label={t('friends.chats.friendsSection')} locked={searchingChats}>
                {friendRows.map(f => (
                  <ChatRow key={f.username} current={activeChat?.username === f.username && !talkedTo.has(f.username)}
                           avatar={<Avatar display={nameOf(f)} avatar={f.avatar_url} size={44} online={onlineSet.has(f.username)} />}
                           name={nameOf(f)} last={t(onlineSet.has(f.username) ? 'friends.online' : 'friends.offline')}
                           onClick={() => openChat(f)} />
                ))}
              </ListSection>
              {groupRows.length + chatRows.length + friendRows.length === 0 && (
                <div className="fr-empty">
                  <i className="fas fa-comment-dots" aria-hidden="true" />
                  <p>{t(searchingChats ? 'friends.chats.noMatch' : 'friends.chats.empty')}</p>
                  {!searchingChats && <p className="fr-sub">{t('friends.chats.emptyHint')}</p>}
                </div>
              )}
            </div>

          ) : view === 'requests' ? (
            <div className="fr-list">
              {requestSections.every(s => s.rows.length === 0) && (
                <div className="fr-empty">
                  <i className="fas fa-bell" aria-hidden="true" />
                  <p>{t('friends.requests.empty')}</p>
                </div>
              )}
              {requestSections.filter(s => s.rows.length > 0).map(s => (
                <React.Fragment key={s.title}>
                  <div className="fr-sec">{t(s.title)}</div>
                  {s.rows.map(r => (
                    <div key={r.id} className="fr-row fr-row--stack">
                      <span className="fr-row__hit fr-row__hit--static">
                        <Avatar display={senderOf(r)} avatar={r.from_avatar} size={44} />
                        <span className="fr-row__body">
                          <span className="fr-row__name">{senderOf(r)}</span>
                          <span className="fr-sub">{s.sub(r)}</span>
                        </span>
                      </span>
                      <span className="fr-row__acts">
                        <button type="button" className="btn btn-sm btn-primary" onClick={() => s.onYes(r)}>{t(s.yes)}</button>
                        <button type="button" className="btn btn-sm btn-outline-secondary" onClick={() => s.onNo(r)}>{t(s.no)}</button>
                      </span>
                    </div>
                  ))}
                </React.Fragment>
              ))}
            </div>

          ) : (
            /* Add */
            <div className="fr-list">
              <FriendSuggestions onStatusChange={(status, username) => {
                if (status !== 'friend') setSentSet(s => new Set([...s, username]))
                else loadFriends()
              }} />
              <SearchBox className="my-3" value={searchQuery} onChange={setSearchQuery} placeholder={t('friends.add.searchPlaceholder')} />
              {searchResults?.length === 0 && !searching && (
                <div className="fr-empty">
                  <i className="fas fa-user-plus" aria-hidden="true" />
                  <p>{searchQuery.trim().length >= 2 ? t('friends.add.noOne') : t('friends.add.typeMore')}</p>
                </div>
              )}
              {searchResults?.map(u => {
                const friend  = isFriend(u.username)
                const waiting = sentSet.has(u.username)
                return (
                  <div key={u.username} className="fr-row">
                    <button type="button" className="fr-row__hit" onClick={() => openChat(u)}
                            aria-label={t('friends.add.openChatWith', { name: nameOf(u) })}>
                      <Avatar display={nameOf(u)} avatar={u.avatar_url} size={44} />
                      <span className="fr-row__body">
                        <span className="fr-row__name">{nameOf(u)}</span>
                        <span className="fr-sub">{u.username}</span>
                      </span>
                    </button>
                    <span className="fr-row__acts">
                      {friend
                        ? <span className="fr-chip fr-chip--good"><i className="fas fa-check" aria-hidden="true" />{t('friends.add.friends')}</span>
                        : waiting
                          ? <span className="fr-chip fr-chip--warn"><i className="fas fa-clock" aria-hidden="true" />{t('friends.add.requestSent')}</span>
                          : <button type="button" className="fr-chip fr-chip--info" onClick={() => sendRequest(u.username)}>
                              <i className="fas fa-user-plus" aria-hidden="true" />{t('friends.add.addFriend')}
                            </button>}
                      <button type="button" className="btn btn-sm btn-outline-secondary" onClick={() => openChat(u)}
                              aria-label={t('friends.add.message', { name: nameOf(u) })}>
                        <i className="fas fa-comment-dots" aria-hidden="true" />
                      </button>
                    </span>
                  </div>
                )
              })}
            </div>
          )}
        </div>

        {/* ── Right pane ────────────────────────────────────────────────────── */}
        <div className="fr-pane">
          {side?.kind === 'group' ? (
            <GroupPane key={side.group.id} group={groups.find(g => g.id === side.group.id) || side.group}
                       categories={categories} showToast={flash} onChanged={loadGroups}
                       onClose={() => side.from ? openSide({ kind: side.from }) : closeChat()} />
          ) : side?.kind === 'find' ? (
            <GroupFinder categories={categories} showToast={flash} onClose={closeChat}
                         onOpen={group => openSide({ kind: 'group', group, from: 'find' })} />
          ) : side?.kind === 'create' ? (
            <GroupCreate categories={categories} showToast={flash} onClose={closeChat}
                         onCreated={group => { loadGroups(); openSide({ kind: 'group', group }) }} />
          ) : !activeChat ? (
            <div className="fr-empty fr-empty--pane">
              <i className="fas fa-comment-dots" aria-hidden="true" />
              <p>{t('friends.pane.pick')}</p>
            </div>
          ) : (
            <>
              <ChatHead avatar={<Avatar display={nameOf(activeChat)} avatar={activeChat.avatar_url} size={36} online={onlineSet.has(activeChat.username)} />}
                        title={nameOf(activeChat)}
                        sub={<>
                          {onlineSet.has(activeChat.username) ? t('friends.online') : t('friends.offline')}
                          {!isFriend(activeChat.username) && t('friends.notAFriend')}
                        </>}
                        menu={personMenu(activeChat)} onClose={closeChat}>
                <PeerMbtiChip username={activeChat.username} />
              </ChatHead>

              {!isFriend(activeChat.username) && (
                <div className="fr-banner fr-banner--slim" role="status">
                  {sentSet.has(activeChat.username)
                    ? <span className="fr-chip fr-chip--warn ms-auto"><i className="fas fa-clock" aria-hidden="true" />{t('friends.add.requestSent')}</span>
                    : <button type="button" className="btn btn-sm fr-banner__btn ms-auto" onClick={() => sendRequest(activeChat.username)}>
                        <i className="fas fa-user-plus me-1" aria-hidden="true" />{t('friends.add.addFriend')}
                      </button>}
                </div>
              )}

              {/* Someone asked to see your contact details and is waiting:
                  answerable right here, and in Settings > Contact. */}
              {(() => {
                const req = contactRequestFrom(activeChat.username)
                if (!req) return null
                return (
                  <div className="fr-banner" role="status">
                    <i className="fas fa-address-card" aria-hidden="true" />
                    <span><strong>{nameOf(activeChat)}</strong> {t('friends.pane.askedContactBanner')}</span>
                    <span className="d-flex gap-2 ms-auto flex-shrink-0">
                      <button type="button" className="btn btn-sm btn-primary"
                              onClick={() => respondContact(req.id, 'approve', req.from_user)}>{t('friends.requests.share')}</button>
                      <button type="button" className="btn btn-sm fr-banner__btn"
                              onClick={() => respondContact(req.id, 'decline', req.from_user)}>{t('friends.requests.notNow')}</button>
                    </span>
                  </div>
                )
              })()}

              <DealBar key={activeChat.username} partner={activeChat.username} partnerName={nameOf(activeChat)}
                       listingIds={chatListingIds} review={reviewDeal} setReview={setReviewDeal} flash={flash} />

              {/* Upcoming accepted meetup banner */}
              {(() => {
                // The latest update per meetup wins: an accepted slot that was
                // later cancelled or superseded must not stay in the banner.
                const now = Date.now()
                const latest = {}
                for (const m of chatHistory) {
                  const sys = parseSystemMessage(m.content)
                  if (sys && (sys.kind === 'meetup' || sys.kind === 'meetup_update') && sys.data?.meetup_id) {
                    latest[sys.data.meetup_id] = sys.data
                  }
                }
                let banner = null
                for (const d of Object.values(latest)) {
                  if (d.status !== 'accepted' || !d.at) continue
                  const tt = new Date(d.at).getTime()
                  if (tt > now && (!banner || tt < new Date(banner.at).getTime())) banner = d
                }
                if (!banner) return null
                const fmtBanner = fmtMeetupAt
                return (
                  <div style={{
                    padding: '8px 12px', background: 'var(--badge-good-bg)', borderBottom: '1px solid var(--badge-good-fg)',
                    display: 'flex', alignItems: 'center', gap: 8, fontSize: '.82rem',
                  }} role="status" aria-live="polite">
                    <i className="fas fa-calendar-check" style={{ color: 'var(--badge-good-fg)', flexShrink: 0 }} aria-hidden="true" />
                    <span style={{ flex: 1 }}>
                      <strong>{t('friends.pane.meetup')}</strong> {fmtBanner(banner.at)}
                      {banner.title ? ` · ${banner.title}` : ''}
                    </span>
                    <a href={`/api/market/meetup/${banner.meetup_id}.ics`}
                       style={{ fontSize: '.76rem', color: 'var(--badge-good-fg)', textDecoration: 'none', flexShrink: 0 }}
                       download>
                      <i className="fas fa-calendar-plus me-1" aria-hidden="true" />{t('friends.pane.addCalendar')}
                    </a>
                  </div>
                )
              })()}

              {/* Compact "contact available" bar: only when the partner's contact
                  is in hand (a card they sent, or approved access). Sits above
                  the list in normal flow so it never covers a message, and is
                  not rendered at all otherwise. */}


              <div className="fr-msgs" ref={msgsRef} onScroll={onMsgsScroll}>
                {chatLoad && <LoadState of={{ ...chatLoad, reload: () => loadHistory(activeChat) }} />}
                {!chatLoad && chatHistory.length === 0 && (
                  <div className="fr-empty my-auto"><p>{t('friends.pane.noMessages')}</p></div>
                )}
                {chatHistory.length > 0 && (chatHasMore || chatLoadingOlder) && (
                  <div className="fr-day" aria-live="polite">
                    {chatLoadingOlder ? t('friends.pane.loadingEarlier') : t('friends.pane.scrollForEarlier')}
                  </div>
                )}
                {chatHistory.length > 0 && !chatHasMore && !chatLoadingOlder && (
                  <div className="fr-day">{t('friends.pane.start')}</div>
                )}
                {(() => {
                  // A meetup update is a later message; the original card's JSON
                  // stays 'pending'. Fold the latest status in before rendering.
                  // Same for a contact request: an Accept arrives as the
                  // contact card itself, a Deny as a small update.
                  const meetupStatus = {}
                  const offerStatus = { ...offerStates }
                  const contactStatus = {}
                  const undoneDeals = new Set()
                  for (const mm of chatHistory) {
                    const ss = parseSystemMessage(mm.content)
                    if (!ss) continue
                    if (ss.kind === 'sold_update') undoneDeals.add(ss.data.deal_id)
                    if (ss.kind === 'offer_update') offerStatus[ss.data.offer_id] = ss.data
                    if (ss.kind === 'meetup_update' && ss.data?.meetup_id) {
                      meetupStatus[ss.data.meetup_id] = ss.data.status
                    } else if (ss.kind === 'contact_request_update' && ss.data?.request_id) {
                      contactStatus[ss.data.request_id] = ss.data.status
                    } else if (ss.kind === 'contact' && ss.data?.request_id) {
                      contactStatus[ss.data.request_id] = 'accepted'
                    }
                  }
                  let lastDate = null
                  return chatHistory.flatMap(m => {
                    const isMe = m.sender === user.username
                    const dateLabel = dayLabel(m.created_at, t, fmt)
                    const items = []
                    if (dateLabel !== lastDate) {
                      lastDate = dateLabel
                      items.push(<div key={`sep-${m.id}`} className="fr-day">{dateLabel}</div>)
                    }
                    if (m.deleted_at) {
                      items.push(<RecalledLine key={m.id}>{t(isMe ? 'friends.msg.youRecalled' : 'friends.msg.theyRecalled')}</RecalledLine>)
                      return items
                    }
                    const sysMsg = parseSystemMessage(m.content)
                    const isCard = !!parseJoinUrl(m.content) ||
                      (sysMsg && sysMsg.kind !== 'interest')
                    const state  = m._state
                    const stateCls = state === 'sending' ? ' is-pending'
                                   : state === 'failed'  ? ' is-failed'
                                   : ''
                    items.push(
                      <ChatBubble key={m.id} message={m} isMe={isMe} me={user.username} nameOf={chatNameOf}
                           className={`${stateCls}${isCard ? ' fr-msg--card' : ''}${highlightId === m.id ? ' is-flash' : ''}`}
                           quote={m.reply_to && quoteOf(m.reply_to)}
                           onQuote={() => scrollToMessage(m.reply_to.id) || flash(t('friends.msg.quoteNotLoaded'), 'info')}
                           onReact={emoji => changeMessage(api.put(`/api/friends/messages/${m.id}/reaction`, { emoji }))}
                           actions={(!state || state === 'sent') && messageActions(t, {
                             text: sysMsg || parseImageMessage(m.content) ? null : m.content,
                             image: parseImageMessage(m.content),
                             notify: flash,
                             onReply: () => { setReplyTo(m); inputRef.current?.focus({ preventScroll: true }) },
                             onRecall: isMe && !sysMsg && (() => changeMessage(api.delete(`/api/friends/messages/${m.id}`))),
                           })}>
                        {renderMessageContent(m.content, isMe, navigate,
                          { t, me: user.username, at: m.created_at, partner: activeChat?.username, sendText, flash, onMeetupRespond, meetupStatus,
                            offerStatus, onOfferRespond, onOfferWithdraw: offer => updateOffer(offer, 'withdraw'),
                            onMeetupCancel: setMeetupCancelTarget, onMeetupReschedule: openMeetupPicker,
                            contactStatus, undoneDeals, pendingDeals, onReview: setReviewDeal, onContactRespond: respondContact,
                            onOpenGroup: gid => { loadGroups(); openGroupById(gid) } })}
                        <small>
                          {fmt.time(m.created_at)}
                          {state === 'sending' && <> · <i className="fas fa-clock" aria-hidden="true" /> {t('friends.pane.sending')}</>}
                          {state === 'failed'  && (
                            <>
                              {' · '}
                              <button type="button" className="fr-msg__retry"
                                      onClick={() => retryMessage(m)}
                                      aria-label={t('friends.pane.retry')}>
                                <i className="fas fa-rotate-right" aria-hidden="true" /> {t('friends.pane.failedRetry')}
                              </button>
                            </>
                          )}
                        </small>
                      </ChatBubble>
                    )
                    return items
                  })
                })()}
                {/* Sticky last child: floats above the composer edge while the
                    reader is scrolled up. The live region is always in the DOM
                    (a region inserted together with its text is often not read
                    out); empty it has no height and cancels the list gap, so the
                    layout is exactly as before. */}
                <div className="fr-newpill" role="status" aria-live="polite">
                  {newBelow > 0 && (
                    <button type="button" className="fr-newpill__btn" onClick={jumpToNewest}>
                      <i className="fas fa-arrow-down" aria-hidden="true" />
                      {t('friends.pane.newBelow', { count: newBelow })}
                    </button>
                  )}
                </div>
              </div>

              {interestDraft && !contactPromptDismissed && myContactEmpty() && (
                <div className="fr-contact-hint" role="status">
                  <i className="fas fa-id-card me-1" aria-hidden="true" />
                  <span>{t('friends.pane.contactHint')}</span>
                  <button
                    type="button"
                    className="fr-contact-hint__link"
                    onClick={() => navigate('/profile#contact')}
                  >
                    {t('friends.pane.addNow')}
                  </button>
                  <button
                    type="button"
                    className="fr-contact-hint__dismiss"
                    aria-label={t('friends.pane.dismiss')}
                    onClick={() => setContactPromptDismissed(true)}
                  >
                    <i className="fas fa-times" aria-hidden="true" />
                  </button>
                </div>
              )}
              {interestDraft && (
                <div className="fr-draft" role="group" aria-label={t('friends.pane.attached')}>
                  <button type="button" className="fr-draft__link"
                          onClick={() => navigate(`/market/l/${interestDraft.listingId}`)}
                          aria-label={t('friends.pane.openListing', { title: interestDraft.title })}>
                    {interestDraft.imageUrl
                      ? <img src={interestDraft.imageUrl} alt="" className="fr-draft__img" onError={e => { e.currentTarget.style.display = 'none' }} />
                      : <div className="fr-draft__img fr-draft__img--placeholder" aria-hidden="true"><i className="fas fa-image" /></div>}
                    <div className="fr-draft__body">
                      <div className="fr-draft__title">{interestDraft.title}</div>
                      {interestDraft.price != null && (
                        <div className="fr-draft__price">${Number(interestDraft.price).toFixed(2)}</div>
                      )}
                    </div>
                  </button>
                  <button type="button" className="fr-draft__close"
                          onClick={() => { setInterestDraft(null); setChatInput('') }}
                          aria-label={t('friends.pane.removeAttached')} title={t('friends.pane.remove')}>
                    <i className="fas fa-times" aria-hidden="true" />
                  </button>
                </div>
              )}
              {replyTo && <ReplyBar {...quoteOf(replyTo)} onCancel={() => setReplyTo(null)} />}
              {picture && <PictureBar file={picture} onCancel={() => setPicture(null)} />}
              <div className="fr-compose">
                <input
                  ref={chatFileRef}
                  type="file"
                  accept="image/jpeg,image/png,image/gif,image/webp"
                  style={{ display: 'none' }}
                  onChange={e => { const f = e.target.files?.[0]; if (f) sendImage(f) }}
                />
                <button type="button" className="btn btn-outline-secondary fr-compose__plus"
                        onClick={() => {
                          // Opening swaps the keyboard for the panel, as in WeChat.
                          if (!chatMenuOpen) inputRef.current?.blur()
                          stickers.setOpen(false)
                          setChatMenuOpen(o => !o)
                        }}
                        disabled={uploadingImage}
                        aria-label={t('friends.pane.moreActions')} aria-expanded={chatMenuOpen}
                        title={t('friends.pane.moreActions')}>
                  {uploadingImage
                    ? <i className="fas fa-spinner fa-spin" aria-hidden="true" />
                    : <i className={`fas ${chatMenuOpen ? 'fa-xmark' : 'fa-plus'}`} aria-hidden="true" />}
                </button>
                <StickerToggle open={stickers.open} controls="fr-stickers"
                               onToggle={() => { setChatMenuOpen(false); stickers.toggle() }} />
                <input
                  ref={inputRef} {...stickers.fieldProps} onPaste={onPaste}
                  className="fr-compose__in stk-field"
                  placeholder={t('friends.pane.placeholder')}
                  aria-label={t('friends.pane.messageTo', { name: nameOf(activeChat) })}
                  onKeyDown={e => {
                    if (e.key !== 'Enter' || isImeEnter(e)) return
                    e.preventDefault()
                    sendMessage()
                  }}
                  onFocus={() => { setChatMenuOpen(false); stickers.fieldProps.onFocus() }}
                  enterKeyHint="send"
                />
                {stickers.note}
                <SendButton onClick={sendMessage} disabled={!chatInput.trim() && !interestDraft && !picture} />
              </div>
              {/* The panel sits below the composer, where the keyboard would be
                  (the WeChat layout Horizon chose 2026-12-12): opening it lifts
                  the composer and shrinks the message column. Always mounted so
                  the height can animate both ways; inert + aria-hidden keep the
                  hidden buttons out of tab order and AT while it is closed. */}
              <div className={`fr-plus-wrap${chatMenuOpen ? ' is-open' : ''}`}
                   aria-hidden={!chatMenuOpen}
                   inert={chatMenuOpen ? undefined : ''}
                   onTransitionEnd={onPlusPanelSettled}>
                <div className="fr-plus-wrap__in">
                  <div className="fr-plus-menu" role="menu" aria-label={t('friends.pane.moreActions')}>
                    <button type="button" className="fr-plus-menu__item" role="menuitem"
                            onClick={() => { setChatMenuOpen(false); chatFileRef.current?.click() }}>
                      <span className="fr-plus-menu__icon"><i className="fas fa-image" aria-hidden="true" /></span>
                      <span>{t('friends.pane.photos')}</span>
                    </button>
                    <button type="button" className="fr-plus-menu__item" role="menuitem"
                            onClick={() => { setChatMenuOpen(false); openMeetupPicker() }}>
                      <span className="fr-plus-menu__icon"><i className="fas fa-calendar-plus" aria-hidden="true" /></span>
                      <span>{t('friends.pane.meetupAction')}</span>
                    </button>
                    <button type="button" className="fr-plus-menu__item" role="menuitem" disabled={!canMakeOffer}
                            onClick={() => { setChatMenuOpen(false); setOfferSheetOpen(true) }}>
                      <span className="fr-plus-menu__icon"><i className="fas fa-hand-holding-dollar" aria-hidden="true" /></span>
                      <span>{t('market.offer.make')}</span>
                    </button>
                    <button type="button" className="fr-plus-menu__item" role="menuitem"
                            onClick={() => { setChatMenuOpen(false); setShareListingOpen(true) }}>
                      <span className="fr-plus-menu__icon"><i className="fas fa-tag" aria-hidden="true" /></span>
                      <span>{t('friends.pane.shareListing')}</span>
                    </button>
                    <button type="button" className="fr-plus-menu__item" role="menuitem"
                            onClick={() => { setChatMenuOpen(false); openSharePreview() }}>
                      <span className="fr-plus-menu__icon"><i className="fas fa-id-card" aria-hidden="true" /></span>
                      <span>{t('friends.pane.shareContact')}</span>
                    </button>
                    <button type="button" className="fr-plus-menu__item" role="menuitem"
                            onClick={() => { setChatMenuOpen(false); askContact() }}>
                      <span className="fr-plus-menu__icon"><i className="fas fa-address-card" aria-hidden="true" /></span>
                      <span>{partnerContactState.card || contactStatusMap[activeChat.username] === 'approved' ? t('friends.pane.theirContact') : t('friends.pane.askContact')}</span>
                    </button>
                  </div>
                </div>
              </div>
              {/* Stickers use the same panel; only one of the two is open at a time. */}
              <StickerPanel id="fr-stickers" stickers={stickers} onSettled={onPlusPanelSettled} />
            </>
          )}
        </div>
      </div>
    </div>
  )
}
