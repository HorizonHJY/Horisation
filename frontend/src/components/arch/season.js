import { activeHoliday, chicagoDay } from '../../holiday/active.js'
import { HOLIDAYS } from '../../holiday/config.js'
import { safeNext } from '../../lib/maintenance.js'

const seasons = ['winter', 'spring', 'summer', 'autumn']

export function seasonAt({ now = new Date(), search = '', storage = null, login = false } = {}) {
  if (activeHoliday({ now, search, storage, holidays: HOLIDAYS })) return null
  const params = new URLSearchParams(search)
  // Login keeps the original URL in next, including across browser handoffs.
  let preview = params.get('season')
  if (login && preview === null) {
    const next = safeNext(params.get('next'))
    const query = next.split('#', 1)[0]
    if (query.includes('?')) preview = new URLSearchParams(query.slice(query.indexOf('?'))).get('season')
  }
  if (preview === 'none') return null
  if (seasons.includes(preview)) return preview
  return seasons[Math.floor(Number(chicagoDay(now).slice(5, 7)) / 3) % 4]
}
