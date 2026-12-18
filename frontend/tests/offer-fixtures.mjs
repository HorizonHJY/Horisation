// Shared offer fixtures for route DOM and primary-action browser gates.
import { ME, json } from './smoke-lib.mjs'

export async function mockOffers(context, { owner = false, status = 'pending' } = {}) {
  const seller = owner ? ME : 'mia'
  const buyer = owner ? 'mia' : ME
  const timestamp = new Date().toISOString()
  const listing = {
    id: '1', seller_username: seller, seller_display: owner ? 'Horizon' : 'Mia', seller_avatar: null,
    title: 'Offer smoke lamp', description: 'Warm desk light', price: 100, original_price: null,
    category: 'furniture', condition: 'new', negotiable: true, contact: 'dm', images: [],
    delivery_type: 'pickup', pickup_available: true, delivery_available: false, delivery_fee: null,
    status: status === 'accepted' ? 'reserved' : 'active', reserved_for: status === 'accepted' ? buyer : null,
    agreed_price: status === 'accepted' ? 80 : null, pending_offer_count: owner && status === 'pending' ? 1 : 0,
    view_count: 3, click_count: 0, created_at: timestamp, updated_at: timestamp,
  }
  const offer = {
    id: 'offer-smoke', offer_id: 'offer-smoke', listing_id: '1', seller, buyer, amount: 80, list_price: 100,
    title: listing.title, listing_title: listing.title, listing_status: listing.status, status,
    message: 'Can collect tomorrow', decline_reason: null, created_at: timestamp,
    expires_at: new Date(Date.now() + 72 * 3600_000).toISOString(), responded_at: status === 'pending' ? null : timestamp,
    other_user: 'mia', other_display: 'Mia', other_avatar: null,
    seller_display: owner ? 'Horizon' : 'Mia', buyer_display: owner ? 'Mia' : 'Horizon',
  }
  const posts = []
  const conversations = [{ username: 'mia', display_name: 'Mia', avatar_url: null, is_friend: true,
    unread: 0, last_sender: 'mia', last_content: '[sys:offer]' + JSON.stringify(offer), last_at: timestamp }]
  const messages = [{ id: 501, sender: buyer, room_key: [ME, 'mia'].sort().join(':'),
    content: '[sys:offer]' + JSON.stringify({ ...offer, status: 'pending' }), created_at: timestamp }]
  if (status !== 'pending') messages.push({ id: 502, sender: seller, room_key: [ME, 'mia'].sort().join(':'),
    content: '[sys:offer_update]' + JSON.stringify(offer), created_at: timestamp })

  await context.route(/\/api\/market\/listings(?:\?.*)?$/, json({ ok: true, listings: [listing], total: 1, has_more: false }))
  await context.route(/\/api\/market\/listings\/1(?:\?.*)?$/,  json({ ok: true, listing }))
  await context.route('**/api/market/my/funnel', json({ ok: true, funnels: {} }))
  await context.route('**/api/market/my', json({ ok: true, listings: owner ? [listing] : [] }))
  await context.route('**/api/market/categories*', json({ ok: true, categories: [{ slug: 'furniture', label: 'Furniture', label_zh: '家具', icon: 'fa-couch' }] }))
  // Buyer detail opens the sheet first; no existing pending offer masks its button.
  await context.route('**/api/market/offers/mine*', json({ ok: true, offers: owner || status === 'accepted' ? [offer] : [] }))
  await context.route('**/api/market/listings/1/offers', async route => {
    if (route.request().method() !== 'POST') return json({ ok: true, offers: [offer] })(route)
    const body = route.request().postDataJSON()
    posts.push(body)
    return json({ ok: true, offer: { ...offer, ...body } }, 201)(route)
  })
  await context.route('**/api/market/offers/offer-smoke/respond', async route => {
    const body = route.request().postDataJSON()
    posts.push(body)
    offer.status = body.action === 'accept' ? 'accepted' : 'declined'
    return json({ ok: true, offer, listing: { ...listing, status: 'reserved', reserved_for: buyer, agreed_price: 80 }, declined: [] })(route)
  })
  await context.route('**/api/friends/conversations', json({ ok: true, conversations }))
  await context.route('**/api/friends/list', json({ ok: true, friends: [{ username: 'mia', display_name: 'Mia', avatar_url: null }] }))
  await context.route('**/api/friends/mia/history*', json({ ok: true, messages, has_more: false }))
  return { listing, offer, posts }
}
