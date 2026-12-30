/* Terms, Privacy Policy and the two agreements, in one place.
   The documents themselves are i18n/legal.<lang>.js, fetched only when one
   of the two pages opens. */

/** The date shown on both documents. Change it when their meaning changes. */
export const LEGAL_UPDATED = '2026-12-30'

export const LEGAL_DOCS = ['terms', 'privacy']
export const legalPath = doc => `/${doc}`

/** Pages the consent gate leaves open, so the documents can be read
 *  before agreeing to them. */
export const isLegalPath = pathname => LEGAL_DOCS.some(doc => pathname === legalPath(doc))

export async function loadLegal(lang) {
  const mod = lang === 'zh' ? await import('../i18n/legal.zh.js') : await import('../i18n/legal.en.js')
  return mod.default
}

/** The gate stands in front of a signed-in member who has not agreed yet,
 *  everywhere but on the documents themselves. Guests are never asked. */
export function showConsentGate(user, pathname) {
  return Boolean(user && user.needs_terms === true && !isLegalPath(pathname))
}

/** A section body is a list of blocks: a string is a paragraph, an array a
 *  bulleted list. */
export const blockKind = block => (Array.isArray(block) ? 'list' : 'text')
