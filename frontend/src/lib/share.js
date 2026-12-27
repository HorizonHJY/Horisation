/* Hand a page of the site to someone else. Used through ShareButton. */

/**
 * The system share sheet where the browser has one, otherwise the link goes to
 * the clipboard. Call it straight from the tap: browsers refuse a share sheet
 * that opens later.
 *
 * Only `title` and `url` are passed. With a `text` beside them Safari joins the
 * two into one line, and WeChat then sends a line of text instead of a card.
 *
 * @returns {Promise<'shared' | 'cancelled' | 'copied' | 'failed'>}
 */
export async function shareLink({ title, url }) {
  if (navigator.share) {
    try {
      await navigator.share({ title, url })
      return 'shared'
    } catch (err) {
      // Closed by the person, or a second tap while the sheet is still open.
      if (['AbortError', 'InvalidStateError'].includes(err?.name)) return 'cancelled'
    }
  }
  try {
    await navigator.clipboard.writeText(url)
    return 'copied'
  } catch {
    return 'failed'
  }
}
