/* Report and block, the parts with no React in them. Mirrors
   Backend/Controller/moderation_db.py and moderation_controller.py. */

export const REPORT_REASONS = ['spam', 'scam', 'harassment', 'sexual', 'violence', 'illegal', 'privacy', 'other']
export const REPORT_ACTIONS = ['ignore', 'hide', 'delete', 'suspend']
export const REPORT_SLA_HOURS = 24

/** A report about a person can only be ignored or end in a suspension. */
export function actionsFor(targetType) {
  return targetType === 'user' ? ['ignore', 'suspend'] : REPORT_ACTIONS
}

/** The account nobody can block (the server answers ROOT_ACCOUNT). */
const ROOT = 'horizon'

/**
 * May this viewer report or block here at all? Guests cannot, and nobody
 * acts on their own content. `owner` may be empty (anonymous content): the
 * viewer can still report it.
 */
export function canModerate(user, owner) {
  if (!user || user.isGuest || !user.username) return false
  return owner !== user.username
}

/**
 * Which rows the menu shows, in order: 'report', then 'block' or 'unblock'.
 * No target → nothing to report; no owner (anonymous) or the root account →
 * no block row.
 */
export function blockItems({ target, owner, blocked }) {
  const rows = []
  if (target?.type && target.id != null && target.id !== '') rows.push('report')
  if (owner && owner !== ROOT) rows.push(blocked ? 'unblock' : 'block')
  return rows
}

const REPORT_ERRORS = ['SELF_REPORT', 'TARGET_NOT_FOUND', 'INVALID_REPORT']
const BLOCK_ERRORS = ['SELF_BLOCK', 'ROOT_ACCOUNT', 'USER_NOT_FOUND']
const RESOLVE_ERRORS = ['REPORT_CLOSED', 'REPORT_NOT_FOUND', 'ROOT_ACCOUNT', 'TARGET_NOT_FOUND', 'INVALID_DAYS', 'INVALID_ACTION']

/** Dictionary key for a failed call; an unknown code falls back to `generic`. */
export function errorKey(kind, code) {
  const known = { report: REPORT_ERRORS, block: BLOCK_ERRORS, resolve: RESOLVE_ERRORS }[kind] || []
  const prefix = { report: 'moderation.report.errors', block: 'moderation.block.errors', resolve: 'admin.reports.errors' }[kind]
  return `${prefix}.${known.includes(code) ? code : 'generic'}`
}

/** Whole hours a report has waited, for "just now" / "3 hours ago" / "2 days ago" in the admin list. */
export function reportAge(ageHours) {
  const h = Math.max(0, Math.floor(Number(ageHours) || 0))
  if (h < 1) return { unit: 'now', count: 0 }
  return h < 48 ? { unit: 'hours', count: h } : { unit: 'days', count: Math.floor(h / 24) }
}

/**
 * Who is blocked in a chat. The server only says the pair is blocked
 * (`blocked: true`); my own block list says whether I did it.
 * → 'mine' (I can undo it), 'theirs', or null.
 */
export function chatBlockState(blocked, username, myBlocks) {
  if (!blocked) return null
  return (myBlocks || []).some(b => b.username === username) ? 'mine' : 'theirs'
}
