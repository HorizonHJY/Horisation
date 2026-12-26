/* Links inside a friend-chat message. Stickers are split off first: one that
   sits right after a link must not become part of the address. */
import { splitStickers } from './stickers.js'

/** 'see https://a.com[cat:cry]' → ['see ', 'https://a.com', '[cat:cry]'] */
export const splitLinks = (text) => splitStickers(text).flatMap(p =>
  typeof p === 'string' ? p.split(/(https?:\/\/[^\s]+)/).filter(Boolean) : [`[cat:${p.sticker}]`])

const JOIN_RE = /https?:\/\/\S*\/(travel|bill-split)\?join=([A-Z0-9]+)\S*/i

/** The travel or bill invite in a message, or null. */
export function parseJoinUrl(text) {
  for (const part of splitStickers(text)) {
    const m = typeof part === 'string' && part.match(JOIN_RE)
    if (m) return { type: m[1], code: m[2].toUpperCase(), url: m[0] }
  }
  return null
}
