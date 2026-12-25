/** Best total first, unrated last, newer first on a tie. Same rule as
 *  places_db.list_places; `score` is the server's unrounded total. */
export function comparePlaces(a, b) {
  const rated = p => p.score != null
  return (rated(b) - rated(a))
    || (rated(a) ? b.score - a.score : 0)
    || String(b.created_at).localeCompare(String(a.created_at))
}

// API enums own the display order; grouping never mutates the server rows.
export function groupPlaces(places, categories, cuisines) {
  const sorted = [...places].sort(comparePlaces)
  return categories.map(category => {
    const rows = sorted.filter(p => p.category === category.slug)
    return {
      ...category,
      places: rows,
      cuisines: category.slug === 'restaurant'
        ? cuisines.map(c => ({ ...c, places: rows.filter(p => p.cuisine === c.slug) })).filter(c => c.places.length)
        : [],
    }
  }).filter(category => category.places.length)
}
