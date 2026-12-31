import React, { useEffect, useRef, useState } from 'react'
import { api } from '../api'
import { useI18n, errText } from '../i18n'
import Modal from './Modal'
import './PlacesImport.css'

// Before saving, what needs the curator comes first; after, what was added.
const PREVIEW = ['error', 'skipped', 'new'], RESULT = ['new', 'error', 'skipped']

/** Paste text, preview it, add the shops: one dialog, three steps. The server
 *  reads the text both times. `onClose(added)`: whether the list changed. */
export default function PlacesImport({ onClose }) {
  const { t, fmt } = useI18n()
  const [text, setText] = useState('')
  const [results, setResults] = useState(null)   // null: writing the text
  const [saved, setSaved] = useState(false)      // these results are in the list now
  const [added, setAdded] = useState(false)      // anything added since the dialog opened
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const stepRef = useRef(null)
  const rows = status => (results || []).filter(row => row.status === status)
  const count = rows('new').length
  const wrong = rows('error')
  // Each step starts at its own top, with the focus in it; so does a failed one, under its error.
  useEffect(() => {
    if (busy) return
    stepRef.current.focus({ preventScroll: true })
    stepRef.current.closest('.modal-body').scrollTop = 0
  }, [results, busy])

  const send = async save => {
    if (busy) return
    setBusy(true); setError('')
    const result = await api.post('/api/places/import', { text, save })
    setBusy(false)
    if (!result.ok) { setError(errText(result, t)); return }
    setResults(result.results); setSaved(save)
    if (save) setAdded(true)
  }
  const edit = () => {
    if (saved) setText(wrong.map(row => row.text).join('\n'))   // the rest is done
    setResults(null); setSaved(false); setError('')
  }
  const close = () => { if (!busy) onClose(added) }

  return <Modal title={t('places.import.open')} size="modal-lg" onClose={close} dismissOnBackdrop={false}>
    {({ titleId }) => <>
      <div className="modal-header"><h2 id={titleId} className="modal-title">{t('places.import.open')}</h2>
        <button type="button" className="btn-close" aria-label={t('common.close')} disabled={busy} onClick={close} />
      </div>
      <div className="modal-body pl-import">
        {error && <div className="alert alert-danger" role="alert">{error}</div>}
        {!results
          ? <textarea ref={stepRef} className="form-control" rows={12} aria-label={t('places.import.text')}
              value={text} onChange={e => setText(e.target.value)} disabled={busy} />
          : <div ref={stepRef} tabIndex={-1} className="pl-import__groups">
            {(saved ? RESULT : PREVIEW).filter(status => rows(status).length).map(status => <section key={status} data-status={status}>
              <h3>{t(`places.import.group.${status === 'new' && saved ? 'added' : status}`)} <span>{fmt.number(rows(status).length)}</span></h3>
              <ul>
                {rows(status).map(row => <li key={row.line}>
                  <strong>{row.title ?? row.text}</strong>
                  {status === 'error'
                    ? <span className="pl-import__problem">{t('places.import.line', { n: row.line })} · {t(`places.import.problem.${row.code}`)}</span>
                    : <span>{[t(`places.cuisine.${row.cuisine}`), row.address].filter(Boolean).join(' · ')}</span>}
                </li>)}
              </ul>
            </section>)}
          </div>}
      </div>
      <div className="modal-footer">
        {results && (!saved || wrong.length > 0)
          && <button type="button" className="btn btn-outline-secondary" disabled={busy} onClick={edit}>{t('places.import.edit')}</button>}
        {!results
          ? <button type="button" className="btn btn-primary" disabled={busy || !text.trim()} onClick={() => send(false)}>{t('places.import.preview')}</button>
          : saved
            ? <button type="button" className="btn btn-primary" onClick={close}>{t('places.import.done')}</button>
            : <button type="button" className="btn btn-primary" disabled={busy || !count} onClick={() => send(true)}>
              {t(busy ? 'common.saving' : 'places.import.create', { n: fmt.number(count) })}
            </button>}
      </div>
    </>}
  </Modal>
}
