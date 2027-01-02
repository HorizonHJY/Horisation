// A small chat backend in memory: two private chats and two groups, with quotes,
// reactions, a recalled message and a card. `chatApi()` answers a request the way
// friends_controller / groups_controller do, for the calls that the chat pages make.
// Leo asked about two of my listings; `mock.sell()` / `mock.restore()` are what the
// server does to a listing and its deal, also for a sale that someone else makes.
export const ME = 'horizon'
export const USER = { id: 1, username: ME, display_name: 'Horizon', role: 'horizon', lang: null, avatar_url: null }

const at = (minAgo) => new Date(Date.now() - minAgo * 60_000).toISOString()
const GROUP = '3b1f7c52-9a4e-4c0d-8f21-6a5d0e9b7c11'
const BOOKS = '7e2a9d14-1b3c-4f5e-9a60-2c8b4d7f0e33'
const NAMES = { [ME]: 'Horizon', mia: 'Mia', leo: 'Leo', ana: 'Ana' }

export function chatApi() {
  const line = (id, sender, content, minAgo, more) => ({
    id, sender, content, created_at: at(minAgo), deleted_at: null, reply_to: null, reactions: [], ...more })
  const quote = (m) => ({ id: m.id, sender: m.sender, content: m.content })
  const priv = (m, who = 'mia') => ({ ...m, room_key: `${ME}:${who}` })

  const mia = []
  for (let i = 0; i < 14; i++) {
    mia.push(line(100 + i, i % 3 ? 'mia' : ME, i % 2 ? '周末的安排我再确认一下，晚点告诉你。' : '好的，不着急。', 600 - i * 10))
  }
  mia.push(line(120, 'mia', '[sys:contact]' + JSON.stringify({ owner: 'mia', owner_name: 'Mia', scope: 'contact', fields: { phone: '+1 314 555 0100' } }), 90))
  mia.push(line(121, 'mia', '周六去植物园看灯展吗？听说今年加了新的路线，晚上六点开始入场，要提前订票。', 60, { reactions: [{ username: ME, emoji: 'heart' }] }))
  mia.push(line(122, ME, '可以啊', 58))
  mia.push(line(123, ME, '发错了', 57, { content: '', deleted_at: at(56) }))
  mia.push(line(124, ME, '我来订票，两张对吗？', 55, { reply_to: quote(mia.find(m => m.id === 121)) }))
  mia.push(line(125, 'mia', '对，两张。谢谢！', 54, { reply_to: { id: 124, sender: ME, content: '我来订票，两张对吗？' }, reactions: [{ username: ME, emoji: 'like' }] }))
  const listing = (id, title, price, more) => ({ id, title, price, status: 'active', seller_username: ME, reserved_for: null, agreed_price: null, images: [], negotiable: false, ...more })
  const listings = Object.fromEntries([
    listing('desk', '实木书桌', 80), listing('chair', '阅读椅', 35), listing('lamp', '落地灯', 20, { status: 'reserved', reserved_for: 'mia' }),
    listing('bike', '城市自行车', 120, { seller_username: 'mia' }),
  ].map(l => [l.id, l]))
  const card = (kind, l, more) => `[sys:${kind}]` + JSON.stringify({ listing_id: l.id, title: l.title, price: l.price, thumb: null, seller: l.seller_username, ...more })
  const leo = [line(296, 'leo', card('interest', listings.lamp), 1600), line(297, 'leo', card('interest', listings.chair), 1510),
    line(298, 'leo', card('interest', listings.desk), 1501), line(300, 'leo', '桌子还在吗？', 1500), line(301, ME, '还在，周末可以来看。', 1490)]

  const g = (id, sender, content, minAgo, more) => ({ ...line(id, sender, content, minAgo, more), sender_display: NAMES[sender], sender_avatar: null })
  const gq = (m) => ({ ...quote(m), sender_display: m.sender_display })
  const hike = [
    g(1, 'ana', '周日早上爬山，九点在南门集合，大家都能来吗？', 180, { reactions: [{ username: 'leo', emoji: 'like' }, { username: ME, emoji: 'like' }, { username: 'mia', emoji: 'question' }] }),
    g(2, ME, '我可以，带上咖啡。', 170),
    g(3, 'leo', '我可能晚十分钟。', 160),
  ]
  hike.push(g(4, 'mia', '算了', 158, { content: '', deleted_at: at(157) }))
  hike.push(g(5, 'ana', '没问题，我们等你。', 150, { reply_to: gq(hike[2]) }))
  hike.push(g(6, 'leo', '太好了，咖啡我请下一次。', 20, { reply_to: gq(hike[1]) }))
  const books = [g(50, 'mia', '这个月读《长安的荔枝》。', 900)]
  const rooms = { mia, leo }
  const chats = { [GROUP]: hike, [BOOKS]: books }

  const members = [ME, 'ana', 'leo', 'mia'].map(username => ({ username, display_name: NAMES[username], avatar_url: null, role: username === 'ana' ? 'owner' : 'member' }))
  const group = (id, name, unread, replied) => {
    const last = chats[id].filter(m => !m.deleted_at).at(-1)
    return { id, name, description: '', category: null, owner: 'ana', my_status: 'member', member_count: 4, max_members: null, cover_url: null,
      visibility: 'public', unread, replied_to_me: replied, last_at: last.created_at, last_content: last.content, last_sender: last.sender, last_sender_display: last.sender_display }
  }
  const groups = () => [group(GROUP, '周末爬山', 2, true), group(BOOKS, '读书会', 0, false)]
  const convo = (username) => {
    const last = rooms[username].filter(m => !m.deleted_at).at(-1)
    return { username, display_name: NAMES[username], avatar_url: null, is_friend: true, unread: 0, last_sender: last.sender, last_content: last.content, last_at: last.created_at }
  }

  const calls = []       // [method, path, body] of everything that changes something
  const change = (list, id, method, path, body) => {
    const m = list.find(x => x.id === Number(id))
    if (!m) return { ok: false, code: 'MESSAGE_GONE' }
    if (method === 'DELETE') Object.assign(m, { content: '', deleted_at: at(0), reactions: [], reply_to: null })
    else {
      m.reactions = m.reactions.filter(r => r.username !== ME)
      if (body.emoji) m.reactions.push({ username: ME, emoji: body.emoji })
    }
    for (const x of list) if (m.deleted_at && x.reply_to?.id === m.id) x.reply_to = { id: m.id, sender: null, content: null }
    return { ok: true, message: m }
  }

  // ── Market: reserve, sell, undo, review ──
  let deals = []         // open, waiting for my review
  const note = (to, content, from = ME) => { const m = { ...line(2000 + rooms[to].length, from, content, 0), room_key: [ME, to].sort().join(':') }; rooms[to].push(m); return m }
  const sell = (id, buyer) => {
    const l = listings[id]
    l.status = 'sold'
    const deal = { id: `deal-${id}`, listing_id: id, seller: l.seller_username, buyer, status: 'open' }
    const other = l.seller_username === ME ? buyer : l.seller_username
    deals.push({ ...deal, other, my_role: other === buyer ? 'seller' : 'buyer', listing_title: l.title, listing_price: l.price })
    return { deal, message: note(other, card('sold', l, { buyer, deal_id: deal.id })) }
  }
  const restore = (id) => {
    const l = listings[id], deal = deals.find(d => d.listing_id === id)
    Object.assign(l, { status: 'active', reserved_for: null })
    deals = deals.filter(d => d !== deal)
    return note(deal.other, card('sold_update', l, { deal_id: deal.id, status: 'cancelled' }))
  }
  const done = new Set()     // deals with a first review
  const reviewed = (deal, from) => {
    const message = note(deal.other, card('reviewed', { ...listings[deal.listing_id], price: undefined }, { buyer: deal.buyer, deal_id: deal.id, both: done.has(deal.id) }), from)
    done.add(deal.id)
    return message
  }
  const market = (method, path, body) => {
    if (path === '/api/market/deals/pending') return { ok: true, deals }
    if (path === '/api/market/my') return { ok: true, listings: Object.values(listings).filter(l => l.seller_username === ME) }
    let hit = path.match(/^\/api\/market\/deals\/([\w-]+)\/review$/)
    if (hit) {
      const deal = deals.find(d => d.id === hit[1])
      if (!deal) return { ok: false, code: 'ALREADY_REVIEWED', error: 'You have already reviewed this deal.' }
      deals = deals.filter(d => d !== deal)
      reviewed(deal, ME)
      return { ok: true }
    }
    hit = path.match(/^\/api\/market\/listings\/(\w+)(?:\/(reserve|sold|restore|share))?$/)
    const l = hit && listings[hit[1]]
    if (!l) return null
    if (hit[2] === 'sold') return l.status === 'sold' ? { ok: false, code: 'SOLD_NOT_ALLOWED', error: 'Only active or reserved listings can be marked sold.' } : { ok: true, deal: sell(l.id, body.buyer).deal }
    if (hit[2] === 'share') return l.status === 'active' ? { ok: true, message: note(body.to, card('listing', l, { buyer: body.to })) } : { ok: false, code: 'LISTING_UNAVAILABLE', error: 'This listing is no longer available.' }
    if (hit[2] === 'restore') restore(l.id)
    if (hit[2] === 'reserve') { Object.assign(l, { status: 'reserved', reserved_for: body.buyer }); note(body.buyer, card('reserved', l, { buyer: body.buyer })) }
    return { ok: true, listing: { ...l } }
  }

  const answer = (method, url, body = {}) => {
    const path = url.split('?')[0]
    if (method !== 'GET' && !path.endsWith('/read')) calls.push([method, path, body])
    let hit
    if (path === '/api/auth/check-session') return { ok: true, logged_in: true, local_dev: false, user: USER }
    if (path === '/api/friends/notifications') return { ok: true, unread: { total: 0, by_friend: {}, by_group: { [GROUP]: 2 } }, friend_requests: [], contact_requests: [] }
    if (path === '/api/friends/conversations') {
      if (method === 'DELETE') mia.length = leo.length = 0
      return { ok: true, conversations: ['mia', 'leo'].filter(u => rooms[u].length).map(convo) }
    }
    if (path === '/api/friends/list') return { ok: true, friends: ['mia', 'leo', 'ana'].map(u => ({ username: u, display_name: NAMES[u], remark: u === 'leo' ? '攀岩搭子' : '', avatar_url: null, contact_access: false })) }
    if ((hit = path.match(/^\/api\/friends\/(mia|leo)\/history$/))) {
      if (method === 'DELETE') rooms[hit[1]].length = 0
      return { ok: true, messages: rooms[hit[1]].map(m => priv(m, hit[1])), has_more: false }
    }
    if ((hit = path.match(/^\/api\/friends\/messages\/(\d+)(\/reaction)?$/))) {
      const r = change(rooms.mia, hit[1], method, path, body)
      return r.ok ? { ok: true, message: priv(r.message) } : r
    }
    if (path === '/api/groups') return { ok: true, groups: groups() }
    if ((hit = path.match(/^\/api\/groups\/([0-9a-f-]{36})$/))) return { ok: true, group: { ...groups().find(x => x.id === hit[1]), members, requests: [] } }
    if ((hit = path.match(/^\/api\/groups\/([0-9a-f-]{36})\/messages$/))) {
      const list = chats[hit[1]]
      if (method === 'POST') {
        const of = list.find(m => m.id === body.reply_to)
        list.push(g(1000 + list.length, ME, body.content, 0, { reply_to: of ? gq(of) : null }))
      }
      return { ok: true, messages: list, message: list.at(-1) }
    }
    if ((hit = path.match(/^\/api\/groups\/([0-9a-f-]{36})\/messages\/(\d+)(\/reaction)?$/))) return change(chats[hit[1]], hit[2], method, path, body)
    const sale = market(method, path, body)
    if (sale) return sale
    return { ok: true, requests: [], friends: [], conversations: [], groups: [], messages: [], suggestions: [], users: [], online: [], deals: [], categories: [], items: [], result: null, count: 0, release: null }
  }
  return { answer, calls, listings, sell, restore, theyReview: (id) => { const deal = deals.find(d => d.id === id); return reviewed(deal, deal.other) } }
}

/** The mock on every /api request of a browser context. */
export async function mockChat(context) {
  const mock = chatApi()
  await context.route('**/api/**', (route) => {
    const r = route.request()
    const u = new URL(r.url())
    let body = {}
    try { body = r.postDataJSON() || {} } catch { /* not JSON */ }
    return route.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify(mock.answer(r.method(), u.pathname + u.search, body)) })
  })
  return mock
}
