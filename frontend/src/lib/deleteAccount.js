/* Delete my account: the parts with no React in them. */

/** The confirm button wakes only with a password and the exact word typed. */
export function canDeleteAccount({ password, typed, word }) {
  return Boolean(password) && Boolean(word) && String(typed).trim().toLowerCase() === String(word).toLowerCase()
}

const KNOWN = ['INVALID_PASSWORD', 'ROOT_ACCOUNT', 'TOO_MANY']

/** Dictionary key for a failed DELETE /api/auth/account. */
export function deleteErrorKey(code) {
  return `profile.deleteAccount.errors.${KNOWN.includes(code) ? code : 'generic'}`
}
