import React, { useRef, useState } from 'react'
import { useNavigate, Link, useLocation } from 'react-router-dom'
import { useAuth } from '../App'
import { api } from '../api'
import FlowerCanvas from '../components/FlowerCanvas'
import { useI18n, LangSwitch } from '../i18n'
import { loginErrorKey } from '../lib/loginError'
import LegalLinks from '../components/LegalText'
import HolidayDecor from '../holiday/HolidayDecor'

export default function Login() {
  const [form, setForm] = useState({ username: '', password: '' })
  // The error is a key, not text, so switching language re-renders it.
  // `failures` counts wrong tries: each one must look different from the
  // last, or a repeat reads as "nothing happens" (todo.md, 2026-09-07).
  const [errorKey, setErrorKey] = useState('')
  const [failures, setFailures] = useState(0)
  const [loading, setLoading] = useState(false)
  const passwordRef = useRef(null)
  const { login, continueAsGuest } = useAuth()
  const { t } = useI18n()
  const navigate = useNavigate()
  const location = useLocation()
  // A shared link (a bill, a room, a profile) puts the destination here before
  // bouncing to login. Going back to /home throws that link away.
  const from = location.state?.from
  const nextParam = new URLSearchParams(location.search).get('next')
  const goAfterAuth = () => {
    const target = nextParam || (from ? `${from.pathname || ''}${from.search || ''}${from.hash || ''}` : '')
    navigate(target || '/home', { replace: true })
  }

  const handleGuest = () => {
    continueAsGuest()
    goAfterAuth()
  }

  const handleSubmit = async (e) => {
    e.preventDefault()
    // The old message stays up while the request runs; clearing it first made
    // a second wrong try flash the same box back, which looked like nothing.
    setLoading(true)
    try {
      const data = await api.post('/api/auth/login', form)
      if (data.ok) {
        login(data.user)
        goAfterAuth()
      } else {
        const key = loginErrorKey(data)
        setErrorKey(key)
        if (key === 'auth.invalidCredentials') {
          setFailures(n => n + 1)
          setForm(f => ({ ...f, password: '' }))
          requestAnimationFrame(() => passwordRef.current?.focus())
        }
      }
    } catch {
      setErrorKey('auth.connectionError')
    } finally {
      setLoading(false)
    }
  }

  return (
    /* Outer shell - fixed fullscreen background */
    <div style={{ position: 'fixed', top: 0, left: 0, right: 0, bottom: 0, backgroundColor: '#f5f4f0' }}>
      <div style={{ position: 'absolute', top: '0.75rem', right: '1rem', zIndex: 10 }}>
        <LangSwitch />
      </div>

      {/* Canvas background - behind everything */}
      <div style={{ position: 'absolute', top: 0, left: 0, right: 0, bottom: 0, zIndex: 0, pointerEvents: 'none' }}>
        <FlowerCanvas origin="right" />
      </div>

      {/* Scrollable container - full width, scrollbar on the very right */}
      <div
        style={{
          position: 'absolute',
          top: 0, left: 0, right: 0, bottom: 0,
          zIndex: 2,
          overflowY: 'auto',
          WebkitOverflowScrolling: 'touch',
        }}
      >
        {/* Content wrapper - flex column, min-height to push footer down when needed */}
        <div
          className="login-page-overlay"
          style={{
            display: 'flex',
            flexDirection: 'column',
            minHeight: '100%',
            width: '100%',
            maxWidth: '650px',
            padding: 'clamp(0.8rem, 3vw, 2rem)',
            boxSizing: 'border-box',
          }}
        >
          {/* Top spacer */}
          <div style={{ flex: '0 1 min(1.5rem, 3vh)', minHeight: '0.5rem' }} />

          {/* Logo + Title */}
          <div
            className="login-header"
            style={{ display: 'flex', flexDirection: 'column', alignItems: 'center', width: '100%' }}
          >
            <svg viewBox="0 0 160 130" fill="none" xmlns="http://www.w3.org/2000/svg"
                 style={{ width: 'clamp(64px, 10vw, 96px)', height: 'auto', marginBottom: 'clamp(0.5rem, 2vh, 1.25rem)', color: 'var(--brand-arch, #304E42)' }}>
              <path d="M14 118 C14 118 14 34 80 16 C146 34 146 118 146 118 L128 118 C128 118 128 50 80 34 C32 50 32 118 32 118 Z" fill="currentColor"/>
              <path d="M48 118 C48 92 112 92 112 118 Z" fill="currentColor"/>
              <ellipse cx="80" cy="120" rx="66" ry="6" fill="currentColor" opacity="0.15"/>
            </svg>
            <h1 style={{
              fontFamily: "'Playfair Display', serif",
              fontWeight: 800,
              fontSize: 'clamp(1.8rem, 4vw, 2.8rem)',
              color: '#1a1a1a',
              letterSpacing: '-0.02em',
              margin: '0 0 clamp(1rem, 4vh, 2rem)',
            }}>
              Arch Bay
            </h1>
          </div>

          {/* Form Card */}
          <div className="login-form-wrap" style={{ position: 'relative', width: '100%', margin: '0 auto', maxWidth: 600 }}>
            {/* Holiday decoration, standing on the card's top edge. Nothing on an ordinary day. */}
            <HolidayDecor slot="login" />
            <div style={{
              background: 'rgba(255,255,255,0.80)',
              backdropFilter: 'blur(14px)',
              WebkitBackdropFilter: 'blur(14px)',
              borderRadius: 16,
              padding: 'clamp(1rem, 4vw, 2rem) clamp(1rem, 4vw, 2rem) clamp(0.8rem, 3vw, 1.75rem)',
              boxShadow: '0 8px 32px rgba(0,0,0,0.10)',
              border: '1px solid rgba(255,255,255,0.65)',
            }}>
              <h2 style={{ fontWeight: 700, marginBottom: 4, fontSize: '1.3rem', textAlign: 'center' }}>{t('auth.welcome')}</h2>
              <p style={{ color: '#666', marginBottom: '1.4rem', fontSize: '.875rem', textAlign: 'center' }}>
                {t('auth.signInAccount')}
              </p>

              <form onSubmit={handleSubmit}>
                <div className="mb-3">
                  <label className="form-label fw-semibold" style={{ fontSize: '.875rem' }}>{t('auth.username')}</label>
                  <div className="login-group">
                    <i className="fas fa-user login-icon" />
                    <input
                      className="login-input"
                      placeholder={t('auth.enterUsername')}
                      value={form.username}
                      onChange={e => setForm(f => ({ ...f, username: e.target.value }))}
                      autoComplete="username"
                      autoFocus
                      required
                    />
                  </div>
                </div>
                <div className={errorKey ? 'mb-3' : 'mb-4'}>
                  <label className="form-label fw-semibold" style={{ fontSize: '.875rem' }}>{t('auth.password')}</label>
                  <div className="login-group">
                    <i className="fas fa-lock login-icon" />
                    <input
                      type="password"
                      className="login-input"
                      placeholder={t('auth.enterPassword')}
                      value={form.password}
                      onChange={e => setForm(f => ({ ...f, password: e.target.value }))}
                      autoComplete="current-password"
                      ref={passwordRef}
                      aria-invalid={errorKey === 'auth.invalidCredentials' || undefined}
                      aria-describedby={errorKey ? 'login-error' : undefined}
                      required
                    />
                  </div>
                </div>
                {/* Next to the button, not above the form: on a phone with the
                    keyboard up, the top of the card is off screen. The key
                    remounts the box on every failure so it replays its shake
                    and screen readers announce it again. */}
                {location.state?.deleted && !errorKey && (
                  <div role="status" className="alert alert-secondary py-2 small mb-3" data-account-deleted>
                    {t('auth.accountDeleted')}
                  </div>
                )}
                {errorKey && (
                  <div
                    key={failures}
                    id="login-error"
                    role="alert"
                    className="alert alert-danger py-2 small mb-3 login-error"
                  >
                    <div>{t(errorKey)}</div>
                    {errorKey === 'auth.invalidCredentials' && failures >= 2 && (
                      <div className="login-error__hint">{t('auth.attemptCount', { n: failures })}</div>
                    )}
                  </div>
                )}
                <button
                  type="submit"
                  className="btn btn-primary w-100"
                  style={{ height: 44, fontSize: '1rem' }}
                  disabled={loading}
                >
                  {loading ? <span className="spinner-border spinner-border-sm" /> : t('auth.signIn')}
                </button>
              </form>

              <p className="text-center mt-3 mb-0" style={{ fontSize: '.85rem', color: 'var(--text-muted)' }}>
                {t('auth.newHere')}{' '}
                <Link to="/register" style={{ color: 'var(--accent-text)', fontWeight: 600, textDecoration: 'underline' }}>{t('auth.registerInvite')}</Link>
              </p>

              {/* #aaa on this card was 2.32:1. The palette tokens are pinned to
                  their light values on .login-form-wrap, because the card stays
                  white in dark mode; both themes measure 5.74:1 here. */}
              <div style={{ display: 'flex', alignItems: 'center', gap: 8, margin: '1rem 0 0.75rem', color: 'var(--text-muted)', fontSize: '.75rem' }}>
                <span style={{ flex: 1, height: 1, background: 'var(--border-medium)' }} />
                <span>{t('auth.or')}</span>
                <span style={{ flex: 1, height: 1, background: 'var(--border-medium)' }} />
              </div>

              <button
                type="button"
                onClick={handleGuest}
                className="btn btn-outline-secondary w-100"
                style={{ height: 44, fontSize: '.95rem' }}
              >
                {t('auth.guest')}
              </button>
              <LegalLinks className="mt-3" />
            </div>
          </div>

          {/* Dynamic spacer */}
          <div style={{ flex: '1 1 0', minHeight: '1rem' }} />

        </div>
      </div>
    </div>
  )
}
