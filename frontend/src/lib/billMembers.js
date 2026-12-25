import { guestAvatar } from './guestAvatar.js'

/* The rows of the member table.

   The server sends `members_view`, which is the authority: only it knows
   which participant name belongs to which account, because the link is a
   column and not a guess from the label. This module exists for the payloads
   that do not carry it — a tab served by an older build, or a cached
   response — where the table would otherwise be blank while the page clearly
   knows there are people on the bill.

   The fallback matches a participant to an account by label, which is the
   guess the server no longer has to make, so it may put a guest and an
   account with the same name on one row. It never grants anything: the only
   thing a `kind` decides here is which controls the row offers, and every
   one of those is checked again by the server. */

const MEMBER_FALLBACK = 'Member'

function accountRow(m, participantName) {
  return {
    kind: 'account',
    username: m.username,
    display_name: (m.display_name || '').trim() || MEMBER_FALLBACK,
    avatar_url: m.avatar_url || '/avatars/fox.svg',
    is_owner: !!m.is_owner,
    participant_name: participantName ?? null,
    can_rename: false,
    can_delete: !m.is_owner,
  }
}

function guestRow(name) {
  return {
    kind: 'guest',
    username: null,
    display_name: name,
    avatar_url: guestAvatar(name),
    is_owner: false,
    participant_name: name,
    can_rename: true,
    can_delete: true,
  }
}

const byName = (a, b) =>
  (a.display_name || '').localeCompare(b.display_name || '', undefined, { sensitivity: 'base' })

export function memberRows(bill) {
  if (!bill) return []
  if (Array.isArray(bill.members_view)) return bill.members_view
  const participants = bill.participants || []
  const claimed = new Set()
  const accounts = (bill.members || []).map(m => {
    const label = ((m.display_name || '').trim() || MEMBER_FALLBACK).toLowerCase()
    const match = participants.find(p => p.toLowerCase() === label && !claimed.has(p))
    if (match) claimed.add(match)
    return accountRow(m, match)
  })
  const guests = participants.filter(p => !claimed.has(p)).map(guestRow)
  accounts.sort((a, b) => Number(b.is_owner) - Number(a.is_owner) || byName(a, b))
  guests.sort(byName)
  return [...accounts, ...guests]
}

/** True when an expense still points at this name, so removing it would
    re-split that money between the people left. */
export function isInUse(bill, name) {
  if (!name) return false
  return (bill.expenses || []).some(e =>
    e.paidBy === name || (e.splitAmong || []).includes(name))
}
