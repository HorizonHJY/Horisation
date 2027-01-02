/* How a question is set on its card: short lines that end where the sentence
   pauses, never in the middle of a word, and no two far apart in length. */

const MAX = 10   // full-width characters across the card
const PAUSE = /[，。？！：；、）》」]$/
const QUOTED = /[「《（][^」》）]*$/
const LOOSE = /[\u4e00\u4e24\u51e0\u540c]\u4e2a?$/   // one, two, a few, the same, with their measure word
const OF = '\u7684'   // the particle that ties a word to the one before it
const TAIL = /[，。？！：；、]+$/

/** The line without its closing mark, and the mark: it hangs outside the
 *  centred line, so the words sit in the middle. */
export const hang = (line) => {
  const tail = line.match(TAIL)?.[0] || ''
  return [line.slice(0, line.length - tail.length), tail]
}
// Latin letters and digits are about half as wide.
const width = (line) => [...line.trim()].reduce((n, c) => n + (c < '\u2000' ? .55 : 1), 0)

function words(text) {
  const parts = Intl.Segmenter
    ? [...new Intl.Segmenter('zh', { granularity: 'word' }).segment(text)].map(s => s.segment)
    : text.match(/[\w ]+|[^\w ]/g) || []
  // A closing mark stays with its word, an opening one with the next.
  return parts.reduce((out, w) => {
    const last = out.length - 1
    if (last >= 0 && (/^[，。？！：；、）》」\s]/.test(w) || /[（《「]$/.test(out[last]))) out[last] += w
    else out.push(w)
    return out
  }, [])
}

/** The cheapest set of lines: a short line costs its empty room, squared, and
 *  a break inside a phrase costs extra, one before a noun or its particle
 *  more, and one inside quotation marks most. */
export function breakLines(text) {
  const list = words(text)
  const best = [{ cost: 0, lines: [] }]
  for (let end = 1; end <= list.length; end++) {
    for (let start = end - 1; start >= 0; start--) {
      const line = list.slice(start, end).join('')
      const room = MAX - width(line)
      if (room < 0 && start < end - 1) break
      const cut = end === list.length || PAUSE.test(line) ? 0
        : QUOTED.test(line) ? 60
          : LOOSE.test(line) || list[end][0] === OF ? 24 : 14
      const cost = best[start].cost + room * room + cut
      if (!best[end] || cost < best[end].cost) best[end] = { cost, lines: [...best[start].lines, line.trim()] }
    }
  }
  return best[list.length].lines
}
