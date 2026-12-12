import React from 'react'
import { translate } from '../i18n/dict.js'

/* Last line of defence for the routed app. A render error anywhere below
   (the tarot `pick` shadow was one: the whole page went blank with nothing
   on screen but a white rectangle) lands here instead of unmounting the
   tree. The fallback is deliberately plain: it sits above LangProvider and
   the theme, so it reads <html lang> itself and uses inline styles that
   work in light and dark without the app's CSS having loaded.

   REPORT_CLIENT_ERRORS: Flask has no /api/client-errors route today (grep
   Backend/Controller for 'client-errors'). The POST is wired and behind this
   constant so the day the endpoint exists the switch is one line; until
   then nothing leaves the browser. The payload shape the endpoint should
   accept is `report()` below. */
export const REPORT_CLIENT_ERRORS = false
export const CLIENT_ERRORS_PATH = '/api/client-errors'

/* Strings live in the dict (errorBoundary.*) like everything else; this
   reads <html lang> and calls translate() directly because the boundary is
   mounted above LangProvider and must work when the provider itself threw. */
function strings() {
  const lang = typeof document !== 'undefined' && document.documentElement.lang === 'zh' ? 'zh' : 'en'
  return {
    title: translate(lang, 'errorBoundary.title'),
    body: translate(lang, 'errorBoundary.body'),
    reload: translate(lang, 'errorBoundary.reload'),
    id: translate(lang, 'errorBoundary.id'),
  }
}

/* Short, readable, unique enough to find one report in a log or a screenshot
   a user sends over: time (base36) + 4 random chars, e.g. `mj3k2a9x-7q1z`. */
export function makeErrorId() {
  const rand = Math.random().toString(36).slice(2, 6).padEnd(4, '0')
  return `${Date.now().toString(36)}-${rand}`
}

function report(id, error, info) {
  if (!REPORT_CLIENT_ERRORS || typeof fetch !== 'function') return
  const body = {
    id,
    message: String(error?.message || error),
    stack: String(error?.stack || '').slice(0, 4000),
    component_stack: String(info?.componentStack || '').slice(0, 4000),
    url: typeof location !== 'undefined' ? location.href : '',
    user_agent: typeof navigator !== 'undefined' ? navigator.userAgent : '',
    version: typeof __APP_VERSION__ !== 'undefined' ? __APP_VERSION__ : '',
    at: new Date().toISOString(),
  }
  try {
    fetch(CLIENT_ERRORS_PATH, {
      method: 'POST', credentials: 'include', keepalive: true,
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    }).catch(() => {})
  } catch { /* reporting must never throw */ }
}

export default class ErrorBoundary extends React.Component {
  constructor(props) {
    super(props)
    this.state = { error: null, errorId: null }
  }

  static getDerivedStateFromError(error) {
    return { error, errorId: makeErrorId() }
  }

  componentDidCatch(error, info) {
    const id = this.state.errorId || makeErrorId()
    console.error(`[ErrorBoundary ${id}]`, error, info?.componentStack || '')
    report(id, error, info)
  }

  render() {
    const { error, errorId } = this.state
    if (!error) return this.props.children
    return <ErrorFallback error={error} errorId={errorId} />
  }
}

export function ErrorFallback({ error, errorId }) {
  const s = strings()
  const message = String(error?.message || error || '')
  return (
    <div role="alert" data-testid="error-boundary" className="error-boundary" style={styles.wrap}>
      <div style={styles.card}>
        <h1 style={styles.title}>{s.title}</h1>
        <p style={styles.body}>{s.body}</p>
        {message && <pre style={styles.pre}>{message.slice(0, 300)}</pre>}
        <button
          type="button"
          className="error-boundary__reload"
          style={styles.button}
          onClick={() => window.location.reload()}
        >
          {s.reload}
        </button>
        <p style={styles.id} data-testid="error-boundary-id">
          {s.id}: <code>{errorId}</code>
        </p>
      </div>
    </div>
  )
}

const styles = {
  wrap: {
    minHeight: '100vh', display: 'flex', alignItems: 'center', justifyContent: 'center',
    padding: '24px', boxSizing: 'border-box', background: '#f6f7f9', color: '#1f2937',
    fontFamily: 'system-ui, -apple-system, "Segoe UI", Roboto, sans-serif',
  },
  card: { maxWidth: 480, width: '100%', background: '#fff', borderRadius: 12, padding: '28px 24px', boxShadow: '0 4px 24px rgba(0,0,0,.08)' },
  title: { fontSize: 20, margin: '0 0 8px', fontWeight: 600 },
  body: { margin: '0 0 16px', lineHeight: 1.5 },
  pre: { margin: '0 0 16px', padding: '10px 12px', background: '#f3f4f6', borderRadius: 8, fontSize: 12, whiteSpace: 'pre-wrap', wordBreak: 'break-word', color: '#6b7280' },
  button: { appearance: 'none', border: 0, borderRadius: 8, padding: '10px 18px', fontSize: 15, cursor: 'pointer', background: '#2563eb', color: '#fff', minHeight: 44 },
  id: { margin: '16px 0 0', fontSize: 12, color: '#6b7280' },
}
