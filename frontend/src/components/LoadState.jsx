import React, { useCallback, useRef, useState } from 'react'
import { api } from '../api'
import { errText, useI18n } from '../i18n'
import HandLoader from './HandLoader'

/** One thing a page reads from the server. `data` is null until an answer
 *  arrives, so "nothing here yet" is only said about an answer that was empty.
 *  Loading the same `key` again is a refresh: what is on screen stays, and a
 *  failure is a toast. Another key is other content, so the loader comes back.
 *  `reload` loads the last key again, whatever that is by now.
 *  `pick` takes the data out of the answer; `get` replaces a plain GET of `key`. */
export function useLoad(pick, showToast) {
  const { t } = useI18n()
  const [state, setState] = useState({ data: null })
  const now = useRef()
  now.current = { pick, showToast, t, data: state.data }
  const last = useRef([])

  const load = useCallback(async (key, get = () => api.get(key)) => {
    const same = last.current[0] === key
    const mine = last.current = [key, get]
    setState(s => ({ data: same ? s.data : null }))
    const d = await get()
    if (mine !== last.current) return   // a newer load took over
    const { pick, showToast, t, data } = now.current
    if (d.ok) setState({ data: pick(d) })
    else if (data === null) setState({ data, failed: d })
    else showToast?.(t('common.refreshFailed'), 'danger')
  }, [])

  const setData = useCallback(next => setState(s => ({ ...s, data: (typeof next === 'function' ? next(s.data) : next) ?? null })), [])
  return { ...state, load, setData, reload: () => last.current.length && load(...last.current) }
}

/** Stands where the content will be: the loader, or "didn't load" with Retry. */
export default function LoadState({ of: { failed, reload } }) {
  const { t } = useI18n()
  return (
    <div className="text-center py-5">
      {failed ? (
        <div role="alert">
          <p className="text-muted">{[403, 404].includes(failed.status) ? errText(failed, t, 'common.loadFailed') : t('common.loadFailed')}</p>
          <button type="button" className="btn btn-outline-secondary" onClick={reload}>{t('common.retry')}</button>
        </div>
      ) : <HandLoader />}
    </div>
  )
}
