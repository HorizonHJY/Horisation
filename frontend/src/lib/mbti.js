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
  return MBTI_GROUP[type.toUpperCase()] || null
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
