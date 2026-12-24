/** What stands between the player and one shop item. `kind` is one of
 *  unlocked / maxed / level / coins; `ok` says whether it can be bought now.
 *  The server checks all of this again. */
export function shopStatus(item, { coins = 0, progress, levels = [] }) {
  if (item.unlocked) return { kind: 'unlocked', ok: false }
  if (item.unlock_level != null) {
    const target = levels.find(row => row.level === item.unlock_level) || null
    const xpShort = target && progress ? Math.max(0, target.xp - progress.xp) : null
    return { kind: 'level', ok: false, level: item.unlock_level, target, xpShort }
  }
  const price = item.unlock_price ?? item.price
  if (price == null) return { kind: 'maxed', ok: false }
  return { kind: 'coins', ok: coins >= price, price, short: Math.max(0, price - coins) }
}

/** A level row or a progress object → its name in the current language. */
export const levelName = (row, lang) => {
  const zh = row?.name ?? row?.level_name, en = row?.name_en ?? row?.level_name_en
  return (lang === 'zh' ? zh || en : en || zh) || ''
}

/** Crops each platform level unlocks: { 2: ['strawberry'], … }. */
export function cropsByLevel(categories = []) {
  const out = {}
  for (const item of categories.flatMap(c => c.items)) if (item.unlock_level != null) (out[item.unlock_level] ||= []).push(item.slug)
  return out
}
