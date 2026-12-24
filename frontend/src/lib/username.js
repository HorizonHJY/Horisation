/* The username rule for a NEW account, mirrored from
   Backend/Service/username.py so the signup form can say what is wrong
   while the name is being typed. The server decides; this only saves a
   round trip. Change the two together.

   A username is the account id (unique, used to sign in). The display name
   is the free one and has no rule here. */

export const USERNAME_MIN = 3
export const USERNAME_MAX = 20

const ALLOWED = /^[A-Za-z0-9_]+$/

/* null when the name may be registered, else { code, params } with the same
   codes the server sends (errors.<code> in the dictionary). */
export function usernameProblem(name) {
  if (typeof name !== 'string' || !name) return { code: 'USERNAME_REQUIRED' }
  if (!ALLOWED.test(name)) return { code: 'USERNAME_INVALID_CHARS' }
  if (name.length < USERNAME_MIN) return { code: 'USERNAME_TOO_SHORT', params: { min: USERNAME_MIN } }
  if (name.length > USERNAME_MAX) return { code: 'USERNAME_TOO_LONG', params: { max: USERNAME_MAX } }
  return null
}

/* What the line under the username field says. Pure, so it is unit-tested.

   name    the trimmed username
   invite  the trimmed invite code
   check   the last answer for exactly this name + invite, or null:
           { state: 'checking' } | { state: 'available' } |
           { state: 'unavailable', code, params } | { state: 'invite' } |
           { state: 'limited' } | { state: 'offline' }

   Returns { tone, key, params } — tone is 'hint' | 'ok' | 'bad' | 'wait'. */
export function usernameStatus(name, invite, check) {
  const limits = { min: USERNAME_MIN, max: USERNAME_MAX }
  if (!name) return { tone: 'hint', key: 'auth.usernameRule', params: limits }
  const problem = usernameProblem(name)
  if (problem) return { tone: 'bad', key: `errors.${problem.code}`, params: problem.params }
  if (!invite) return { tone: 'hint', key: 'auth.usernameNeedsInvite' }
  if (!check || check.state === 'checking') return { tone: 'wait', key: 'auth.usernameChecking' }
  if (check.state === 'available') return { tone: 'ok', key: 'auth.usernameAvailable' }
  if (check.state === 'unavailable') return { tone: 'bad', key: `errors.${check.code}`, params: check.params }
  if (check.state === 'limited') return { tone: 'hint', key: 'auth.usernameCheckLimited' }
  if (check.state === 'invite') return { tone: 'hint', key: 'auth.usernameNeedsValidInvite' }
  return { tone: 'hint', key: 'auth.usernameCheckOffline' }
}

/* Turn the /api/auth/username-available answer into a `check` value. */
export function checkFromResponse(d) {
  if (d && d.ok) {
    return d.available
      ? { state: 'available' }
      : { state: 'unavailable', code: d.code, params: d.params }
  }
  if (d && d.code === 'RATE_LIMITED') return { state: 'limited' }
  if (d && (d.code === 'INVITE_INVALID' || d.code === 'INVITE_REQUIRED')) return { state: 'invite' }
  return { state: 'offline' }
}
