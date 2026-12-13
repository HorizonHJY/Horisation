/* When to send the app to the maintenance page, and how to come back.

   During a deploy nginx answers 503 with public/maintenance.html. Flask also
   answers 503 on its own — AI quota cap / disabled / no key, push not
   configured — as JSON. Only the first means "the site is updating"; the
   second is an ordinary error the caller shows in place.

   The app used to go to /maintenance.html?from=app on any 503 and the page
   retried with location.reload(), which reloads the maintenance page itself,
   so once the site was back it still never returned (reported 2026-12-13).
   The page now carries `next` and goes back there once the shell answers.
   maintenance.html repeats safeNext() inline: it must work with the
   backend down, so it cannot import anything. */

export const MAINTENANCE_PATH = '/maintenance.html'

/* nginx's maintenance answer is HTML; Flask's 503s are JSON. */
export function isMaintenanceResponse(status, contentType) {
  if (status !== 503) return false
  return !/json/i.test(String(contentType || ''))
}

/* A same-origin path to return to. Anything else — another origin, a
   protocol-relative //host, the maintenance page itself — falls back to /. */
export function safeNext(raw) {
  if (typeof raw !== 'string' || !raw.startsWith('/') || raw.startsWith('//') || raw.startsWith('/\\')) return '/'
  if (raw.split('?')[0].endsWith(MAINTENANCE_PATH)) return '/'
  return raw
}

/* Where the app goes when the site is updating: the maintenance page, with
   the page the person was on so it can bring them back. */
export function maintenanceHref(pathname, search = '', hash = '') {
  const next = safeNext(`${pathname || '/'}${search || ''}${hash || ''}`)
  return `${MAINTENANCE_PATH}?from=app&next=${encodeURIComponent(next)}`
}
