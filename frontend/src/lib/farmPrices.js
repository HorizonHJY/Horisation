/** Lowest, highest, first and last price of a series, and the change over it;
 *  null for an empty one. */
export function priceStats(points) {
  if (!points.length) return null
  const prices = points.map(p => p.price)
  const first = prices[0], last = prices[prices.length - 1]
  return { first, last, min: Math.min(...prices), max: Math.max(...prices), change: first ? (last - first) / first * 100 : 0 }
}

/** Whole-coin axis: at most five ticks, always with a little room around a flat line. */
export function priceTicks(min, max) {
  if (min === max) return [Math.max(0, min - 1), min, min + 1]
  let step = 1
  for (const next of [2, 5, 10, 20, 50, 100, 200, 500]) {
    if (Math.ceil(max / step) - Math.floor(min / step) <= 4) break
    step = next
  }
  const ticks = []
  for (let v = Math.floor(min / step) * step; v < max + step; v += step) ticks.push(v)
  return ticks
}

/** Pixel geometry of the line. Day labels count back from the newest point, at
 *  least `labelGap` px apart, so they never overlap on a phone. */
export function chartGeometry(points, { width, height, left = 34, right = 28, top = 12, bottom = 26, labelGap = 62 }) {
  const { min, max } = priceStats(points)
  const ticks = priceTicks(min, max)
  const low = ticks[0], high = ticks[ticks.length - 1]
  const inner = Math.max(1, width - left - right), tall = height - top - bottom
  const gap = points.length > 1 ? inner / (points.length - 1) : 0
  const x = i => +(left + gap * i).toFixed(2)
  const y = v => +(top + tall * (1 - (v - low) / (high - low))).toFixed(2)
  const dots = points.map((p, i) => ({ x: x(i), y: y(p.price) }))
  const every = Math.max(1, Math.ceil(labelGap / (gap || labelGap)))
  return {
    dots, left, right: width - right, top, bottom: height - bottom,
    line: dots.map((d, i) => `${i ? 'L' : 'M'}${d.x} ${d.y}`).join(' '),
    yTicks: ticks.map(value => ({ value, y: y(value) })),
    xTicks: dots.map((d, i) => ({ index: i, x: d.x })).filter(({ index }) => (points.length - 1 - index) % every === 0),
    indexAt: px => Math.min(points.length - 1, Math.max(0, gap ? Math.round((px - left) / gap) : 0)),
  }
}

/** Remembers answers for the page's lifetime. The Chicago day is in the key, so
 *  a new day asks again; an answer for another day is shown but not kept, and
 *  two callers at once share one request. */
export function createHistoryStore(get) {
  const saved = new Map(), pending = new Map()
  const key = (crop, days, day) => `${day}|${crop}|${days}`
  return {
    peek: (crop, days, day) => saved.get(key(crop, days, day)) || null,
    async load(crop, days, day) {
      const id = key(crop, days, day)
      if (saved.has(id)) return saved.get(id)
      if (!pending.has(id)) {
        pending.set(id, get(`/api/farm/prices/history?crop=${encodeURIComponent(crop)}&days=${days}`).then(result => {
          if (result.ok && result.today === day) saved.set(id, result)
          return result
        }).finally(() => pending.delete(id)))
      }
      return pending.get(id)
    },
  }
}
