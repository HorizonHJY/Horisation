// API enums own the display order; grouping never mutates the server rows.
export function groupPlaces(places, categories, cuisines) {
  const sorted = [...places].sort((a, b) => (a.sort_order - b.sort_order)
    || String(b.created_at).localeCompare(String(a.created_at)))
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
