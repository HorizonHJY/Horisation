/**
 * The listings in a private chat that wait for a step from me, for the bar on top.
 *
 *   a deal I have not reviewed             -> review (and the seller can undo the sale)
 *   my listing, for sale or held for them  -> reserve / mark sold
 *   sold, paused, held for someone else    -> nothing to do here
 *
 * `listings` are the current ones, in the order of `ids`. Deals come first:
 * that is the step that is due.
 */
export function dealRows({ ids, listings, deals, me, partner }) {
  const due = deals.filter(d => d.other === partner && d.listing_title)      // no title: the listing is deleted
  const rows = due.map(deal => {
    const listing = listings[ids.indexOf(deal.listing_id)]
    return { id: deal.listing_id, title: deal.listing_title, thumb: listing?.images?.[0]?.url, deal }
  })
  ids.forEach((id, i) => {
    const l = listings[i]
    if (!l || l.seller_username !== me || due.some(d => d.listing_id === id)) return
    const held = l.status === 'reserved' && l.reserved_for
    if (l.status !== 'active' && !(l.status === 'reserved' && (!held || held === partner))) return
    rows.push({ id, title: l.title, price: (held && l.agreed_price) || l.price, thumb: l.images?.[0]?.url, held: !!held })
  })
  return rows
}
