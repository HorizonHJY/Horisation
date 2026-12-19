// Use the server's Chicago-calendar countdown, never the browser's local date.
export function birthdayGroup(row) {
  if (row.convertible === false || !Number.isFinite(row.days_until) || row.days_until < 0) return 'later'
  if (row.days_until === 0) return 'today'
  if (row.days_until <= 7) return 'week'
  if (row.days_until <= 30) return 'month'
  return 'later'
}

export function groupBirthdays(rows = []) {
  const groups = ['today', 'week', 'month', 'later'].map(key => ({ key, items: [] }))
  const distance = row => row.convertible !== false && Number.isFinite(row.days_until) && row.days_until >= 0 ? row.days_until : Infinity
  for (const row of [...rows].sort((a, b) => distance(a) - distance(b))) {
    groups.find(g => g.key === birthdayGroup(row)).items.push(row)
  }
  return groups.filter(g => g.items.length)
}
