import React, { useEffect, useState } from 'react'
import { api } from '../api'
import { useI18n } from '../i18n'
import Modal from './Modal'
import { summaryOf, dateOf, isNewRelease, sortReleasesDesc } from '../lib/release.js'

/* What's new — a dismissible card on Home that shows the running version's
   summary once per upgrade. Remembers the last version the user dismissed in
   localStorage under `archbay.release.seen`, so a visit on the same build
   stays quiet. Fetch failures render nothing: the Home page must never
   break just because /api/version is slow or down. */

const SEEN_KEY = 'archbay.release.seen'

function readSeen() {
  try { return window.localStorage.getItem(SEEN_KEY) || '' }
  catch { return '' }
}

function writeSeen(version) {
  try { window.localStorage.setItem(SEEN_KEY, version) } catch { /* ignore */ }
}

export default function ReleaseNotes() {
  const { lang, t } = useI18n()
  const [current, setCurrent] = useState(null)
  const [visible, setVisible] = useState(false)
  const [showHistory, setShowHistory] = useState(false)
  const [history, setHistory] = useState(null)
  const [historyLoading, setHistoryLoading] = useState(false)

  useEffect(() => {
    let cancelled = false
    api.get('/api/version').then(res => {
      if (cancelled) return
      if (!res?.ok || !res.release) return
      const rel = res.release
      if (isNewRelease(rel.version, readSeen())) {
        setCurrent(rel)
        setVisible(true)
      }
    }).catch(() => { /* render nothing on failure */ })
    return () => { cancelled = true }
  }, [])

  function dismiss() {
    if (current?.version) writeSeen(current.version)
    setVisible(false)
  }

  function openHistory() {
    setShowHistory(true)
  }

  useEffect(() => {
    if (!showHistory || history !== null) return undefined
    let cancelled = false
    setHistoryLoading(true)
    api.get('/api/version/history?limit=5').then(res => {
      if (cancelled) return
      setHistory(res?.ok ? sortReleasesDesc(res.releases || []) : [])
    }).catch(() => {
      if (!cancelled) setHistory([])
    }).finally(() => {
      if (!cancelled) setHistoryLoading(false)
    })
    return () => { cancelled = true }
  }, [showHistory, history])

  if (!visible || !current) return null

  const summary = summaryOf(current, lang)
  const released = dateOf(current.released_at)

  return (
    <>
      <div
        className="card mb-3"
        data-testid="release-notes"
        style={{
          background: 'var(--bg-surface)',
          border: '1px solid var(--border-soft)',
          borderLeft: '4px solid var(--accent, #d97706)',
        }}
      >
        <div className="card-body p-3">
          <div className="d-flex align-items-start gap-2">
            <div style={{ flex: 1, minWidth: 0 }}>
              <div
                className="fw-semibold"
                style={{
                  fontFamily: "'Playfair Display', serif",
                  fontSize: '1.05rem',
                  letterSpacing: '-0.01em',
                  color: 'var(--text-primary)',
                }}
              >
                {t('releaseNotes.title', { version: current.version })}
              </div>
              <div className="small text-muted mt-1">{released}</div>
              {summary ? (
                <p
                  className="mb-0 mt-2 small"
                  style={{ lineHeight: 1.55, color: 'var(--text-primary)', whiteSpace: 'pre-wrap' }}
                >
                  {summary}
                </p>
              ) : null}
              <div className="d-flex flex-wrap gap-2 mt-3">
                <button
                  type="button"
                  className="btn btn-sm btn-outline-primary"
                  style={{ minHeight: 44 }}
                  onClick={openHistory}
                >
                  <i className="fas fa-list me-1" aria-hidden="true" />
                  {t('releaseNotes.viewAll')}
                </button>
                <button
                  type="button"
                  className="btn btn-sm btn-primary"
                  style={{ minHeight: 44 }}
                  onClick={dismiss}
                >
                  {t('releaseNotes.dismiss')}
                </button>
              </div>
            </div>
            <button
              type="button"
              className="btn-close"
              style={{ minHeight: 44, minWidth: 44 }}
              aria-label={t('releaseNotes.dismissAria')}
              onClick={dismiss}
            />
          </div>
        </div>
      </div>

      {showHistory && (
        <Modal onClose={() => setShowHistory(false)} title={t('releaseNotes.historyTitle')}>
          {({ titleId }) => (
            <>
              <div className="modal-header">
                <h5 className="modal-title fw-semibold" id={titleId} style={{ fontSize: '1rem' }}>
                  {t('releaseNotes.historyTitle')}
                </h5>
                <button
                  type="button"
                  className="btn-close"
                  style={{ minHeight: 44, minWidth: 44 }}
                  aria-label={t('releaseNotes.closeAria')}
                  onClick={() => setShowHistory(false)}
                />
              </div>
              <div className="modal-body">
                {historyLoading ? (
                  <div className="text-muted small">
                    <span className="spinner-border spinner-border-sm me-1" />
                    {t('system.version.loading')}
                  </div>
                ) : !history || history.length === 0 ? (
                  <div className="text-muted small">{t('releaseNotes.empty')}</div>
                ) : (
                  <ul className="list-unstyled mb-0" data-testid="release-history">
                    {history.map(r => (
                      <li key={r.version} className="py-2 border-top">
                        <div className="d-flex flex-wrap align-items-baseline gap-2">
                          <span className="fw-semibold font-monospace">v{r.version}</span>
                          <span className="small text-muted">{dateOf(r.released_at)}</span>
                        </div>
                        {summaryOf(r, lang) ? (
                          <p className="small mb-0 mt-1" style={{ whiteSpace: 'pre-wrap' }}>
                            {summaryOf(r, lang)}
                          </p>
                        ) : null}
                      </li>
                    ))}
                  </ul>
                )}
              </div>
              <div className="modal-footer">
                <button
                  type="button"
                  className="btn btn-secondary"
                  style={{ minHeight: 44 }}
                  onClick={() => setShowHistory(false)}
                >
                  {t('releaseNotes.close')}
                </button>
              </div>
            </>
          )}
        </Modal>
      )}
    </>
  )
}
