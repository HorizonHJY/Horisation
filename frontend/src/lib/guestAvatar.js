/* A guest on a bill has no profile, so their picture has to come from their
   name. It is a pure function of the name on purpose: picking at random would
   hand the same person a different face on every reload, and the member table
   is read as a list of people.

   The arithmetic is duplicated from `bill_db.guest_avatar` so a row rendered
   before the server answers shows the same face the server will send. Keep
   the two in step: code points, `h * 31 + c` modulo a prime, and this order
   of file names. The modulo on every step keeps every intermediate value
   inside the range a JS number holds exactly, so both languages agree. */
export const GUEST_AVATARS = [
  'bear.svg', 'bloom.svg', 'bunny.svg', 'cat.svg', 'fish.svg',
  'fox.svg', 'leaf.svg', 'moon.svg', 'owl.svg', 'star.svg',
]

export function guestAvatar(name) {
  let h = 7
  for (const ch of String(name ?? '')) h = (h * 31 + ch.codePointAt(0)) % 1000003
  return '/avatars/' + GUEST_AVATARS[h % GUEST_AVATARS.length]
}
