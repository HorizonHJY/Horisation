/* Which i18n key the login page shows for a failed `api.post('/api/auth/login')`.

   The server's `error` is an English sentence; showing it as-is left a
   Chinese reader with English (or, for a 500, a raw exception). The page
   translates the stable `code` instead, and falls back on the HTTP status
   for an older server that sends no code. No status at all means the
   request never got an answer (api.js resolves network failures that way). */
const BY_CODE = {
  INVALID_CREDENTIALS: 'auth.invalidCredentials',
  CREDENTIALS_REQUIRED: 'auth.credentialsRequired',
  INVALID_JSON: 'auth.loginFailed',
  LOGIN_FAILED: 'auth.loginFailed',
}

export function loginErrorKey(result) {
  if (result && BY_CODE[result.code]) return BY_CODE[result.code]
  const status = result && result.status
  if (!status) return 'auth.connectionError'
  if (status === 401) return 'auth.invalidCredentials'
  if (status === 400) return 'auth.credentialsRequired'
  return 'auth.loginFailed'
}
