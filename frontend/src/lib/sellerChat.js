/** `navigate('/friends', { state })` for a chat with a listing's seller.
 *  `partner` is the friend row when the caller has one. Coming from a listing
 *  that is not the viewer's own, Friends shows a draft card of the item above
 *  the composer; nothing is sent until the viewer sends it. */
export function sellerChatState(listing, me, username = listing?.seller_username, partner = null) {
  const state = {
    openChat: partner || {
      username,
      display_name: listing?.seller_display || username,
      avatar_url:   listing?.seller_avatar || null,
    },
  }
  if (listing?.id && me && listing.seller_username !== me) {
    // The draft card already carries the title and price; leave text optional.
    state.interestDraft = {
      listingId: listing.id,
      title:     listing.title,
      price:     listing.price,
      imageUrl:  listing.images?.[0]?.url || listing.image_url || null,
      category:  listing.category,
      prefill:   '',
    }
  }
  return state
}
