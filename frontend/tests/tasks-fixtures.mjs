// Task board rows for tasks-kind-check.mjs: both kinds, three posters. The
// titles are user content, so they stay in the language they were typed in.
const row = (id, kind, poster, display, title, description, category, bounty, extra = {}) => ({
  id, kind, poster_username: poster, poster_display: display, poster_avatar: null,
  title, description, category, bounty, location: '', due_date: '', status: 'open', claimed_by: null,
  created_at: '2026-12-22T18:00:00', updated_at: '2026-12-22T18:00:00', ...extra,
})

export const TASKS = [
  row('t1', 'offer', 'mia', 'Mia Chen', '接机送机，STL 机场', '周末和晚上都可以，车能放四个大箱子。', 'airport', 30, { location: 'STL Airport' }),
  row('t2', 'request', 'leo', 'Leo Park', 'Pick up a desk from Webster Groves', 'It is in two pieces and fits in an SUV. Saturday morning works best.', 'moving', 40, { location: 'Webster Groves', due_date: '2026-12-28' }),
  row('t3', 'offer', 'leo', 'Leo Park', 'Costco or Walmart run every Sunday', 'Send me a list by Saturday night and I will drop it at your door.', 'grocery', 0, { due_date: '2027-01-31' }),
  row('t4', 'request', 'mia', 'Mia Chen', '明早去 Costco 帮我带些水果', '草莓和蓝莓各两盒，小票留给我就行。', 'grocery', 15),
  row('t5', 'offer', 'horizon', 'Horizon', '周末帮忙搬家', '有推车和绑带，两个人一起来，市区内都行。', 'moving', 25.5),
  row('t6', 'request', 'horizon', 'Horizon', 'Set up a home router', 'New apartment, need the mesh network working in both rooms.', 'tech_support', 20),
  row('t7', 'request', 'horizon', 'Horizon', 'Walk the dog on Friday', 'Forest Park, about an hour.', 'pet', 18, { status: 'in_progress' }),
]
