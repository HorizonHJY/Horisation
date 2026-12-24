// MBTI → group → colour. The 16 types split into the four classic families,
// and every place that renders a type gets its colour from this one map so
// adding a new badge somewhere can't pick a different palette by accident.
//
// Groups (and why the colour): analyst/NT = purple (thinkers, kept the old
// indigo-purple so existing screenshots don't shift), diplomat/NF = green
// (idealists, growth), sentinel/SJ = blue (steady, duty), explorer/SP =
// yellow (energy). Yellow keeps dark text in the CSS so contrast works.

const GROUPS = {
  analyst:  ['INTJ', 'INTP', 'ENTJ', 'ENTP'],
  diplomat: ['INFJ', 'INFP', 'ENFJ', 'ENFP'],
  sentinel: ['ISTJ', 'ISFJ', 'ESTJ', 'ESFJ'],
  explorer: ['ISTP', 'ISFP', 'ESTP', 'ESFP'],
}

export const MBTI_GROUP = Object.freeze(
  Object.entries(GROUPS).reduce((acc, [g, types]) => {
    for (const t of types) acc[t] = g
    return acc
  }, {})
)

export function mbtiGroup(type) {
  if (!type || typeof type !== 'string') return null
  // 'INFP-T' colours like 'INFP': the A/T suffix never changes the group.
  return MBTI_GROUP[type.toUpperCase().replace(/-[AT]$/, '')] || null
}

// What a badge says. `type` stays the four-letter key (image, card, colour);
// `label` adds -A / -T when the result has one. Results from the old
// two-choice test have no suffix, and none is ever guessed for them.
export function mbtiLabel(result) {
  return result?.label || result?.type || ''
}

const PAIRS = [['E', 'I'], ['S', 'N'], ['T', 'F'], ['J', 'P']]

// The bars of one result, in display order. New results (`scoring` set) carry
// percentages and a fifth A/T pair; old ones carry votes and four pairs.
export function mbtiDims(result) {
  const counts = result?.counts || {}
  const percent = !!result?.scoring
  const row = (key, left, right, from) => {
    const leftN = from[left] || 0, rightN = from[right] || 0
    const total = leftN + rightN
    return { key, left, right, leftN, rightN, percent, pct: total ? Math.round(leftN / total * 100) : 50 }
  }
  const dims = PAIRS.map(([a, b]) => row(a + b, a, b, counts))
  if (result?.identity_counts) dims.push(row('AT', 'A', 'T', result.identity_counts))
  return dims
}

// Modifier class to append to an `mbti-badge` or `mbti-chip` element.
// Returns '' for unknown/missing types, so the base class keeps the default
// look rather than throwing.
export function mbtiBadgeClass(type, base = 'mbti-badge') {
  const g = mbtiGroup(type)
  return g ? `${base}--${g}` : ''
}

export function mbtiChipClass(type) {
  return mbtiBadgeClass(type, 'mbti-chip')
}
