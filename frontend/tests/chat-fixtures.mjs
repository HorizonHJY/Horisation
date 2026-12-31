// A small chat backend in memory: two private chats and two groups, with quotes,
// reactions, a recalled message and a card. `chatApi()` answers a request the way
// friends_controller / groups_controller do, for the calls that the chat pages make.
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
  const priv = (m) => ({ ...m, room_key: `${ME}:mia` })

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
  const leo = [line(300, 'leo', '桌子还在吗？', 1500), line(301, ME, '还在，周末可以来看。', 1490)]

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

  const answer = (method, url, body = {}) => {
    const path = url.split('?')[0]
    if (method !== 'GET' && !path.endsWith('/read')) calls.push([method, path, body])
    let hit
    if (path === '/api/auth/check-session') return { ok: true, logged_in: true, local_dev: false, user: USER }
    if (path === '/api/friends/notifications') return { ok: true, unread: { total: 0, by_friend: {}, by_group: { [GROUP]: 2 } }, friend_requests: [], contact_requests: [] }
    if (path === '/api/friends/conversations') return { ok: true, conversations: ['mia', 'leo'].map(convo) }
    if (path === '/api/friends/list') return { ok: true, friends: ['mia', 'leo', 'ana'].map(u => ({ username: u, display_name: NAMES[u], remark: u === 'leo' ? '攀岩搭子' : '', avatar_url: null, contact_access: false })) }
    if ((hit = path.match(/^\/api\/friends\/(mia|leo)\/history$/))) return { ok: true, messages: rooms[hit[1]].map(priv), has_more: false }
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
    return { ok: true, requests: [], friends: [], conversations: [], groups: [], messages: [], suggestions: [], users: [], online: [], deals: [], categories: [], items: [], result: null, count: 0, release: null }
  }
  return { answer, calls }
}
