import React, { useEffect, useRef, useState } from 'react'
import { useNavigate, Link, useLocation } from 'react-router-dom'
import { useAuth } from '../App'
import { api } from '../api'
import FlowerCanvas from '../components/FlowerCanvas'
import { validatePassword } from '../utils'
import { useI18n, LangSwitch, errText } from '../i18n'
import { AgreeSentence, LegalDialog } from '../components/LegalText'
import { USERNAME_MIN, USERNAME_MAX, usernameProblem, usernameStatus, checkFromResponse } from '../lib/username'

// The register card is a frosted white panel in both themes (like the sign-in
// card), so its colours are pinned to the light palette values.
const CARD_TOKENS = { color: '#1a1a1a', '--accent-text': '#304E42', '--text-muted': '#666666', '--danger-text': '#c0392b', '--success-text': '#1e7e3c' }
const TONE_COLOR = { hint: 'var(--text-muted)', wait: 'var(--text-muted)', ok: 'var(--success-text)', bad: 'var(--danger-text)' }
const TONE_ICON = { ok: 'fa-check-circle', bad: 'fa-exclamation-circle' }
const HINT_STYLE = { fontSize: '.8rem', lineHeight: 1.45, marginTop: '.35rem', overflowWrap: 'anywhere' }
const CHECK_DELAY_MS = 500

export default function Register() {
  const [form, setForm] = useState({
    username: '', display_name: '', password: '', confirm: '', invite_code: '',
  })
  // The error is { key, params } (or { text } for a server sentence with no
  // code), not a string, so switching language re-renders it.
  const [error, setError]     = useState(null)
  const [loading, setLoading] = useState(false)
  const [agreed, setAgreed]   = useState(false)
  const [reading, setReading] = useState(null)   // 'terms' | 'privacy'
  // The last answer from /api/auth/username-available, with the exact
  // name + invite code it was asked for; an answer for anything else is stale.
  const [check, setCheck]     = useState(null)
  const usernameRef = useRef(null)
  const { login }  = useAuth()
  const { t } = useI18n()
  const navigate   = useNavigate()
  const location   = useLocation()
  // A shared link (bill, room, profile) is waiting in state.from; a plain
  // signup has none and still lands on /home.
  const from = location.state?.from
  const nextParam = new URLSearchParams(location.search).get('next')

  const set = (key) => (e) => {
    // An error about the old value would contradict the line under the field.
    setError(null)
    setForm(f => ({ ...f, [key]: e.target.value }))
  }

  const name = form.username.trim()
  const invite = form.invite_code.trim()
  const checkFor = `${invite}\n${name}`
  const liveCheck = check && check.for === checkFor ? check : null
  const status = usernameStatus(name, invite, liveCheck)
  const hasVerdict = status.key !== 'auth.usernameRule'

  // Ask whether the name is free once typing pauses. Only for a name that
  // already fits the rule, and only with an invite code: the server answers
  // nothing about existing accounts without one.
  useEffect(() => {
    if (!invite || usernameProblem(name)) return undefined
    let stale = false
    const timer = setTimeout(async () => {
      const d = await api.post('/api/auth/username-available', { username: name, invite_code: invite })
      // A submit may have answered for this exact name meanwhile; it wins.
      if (!stale) setCheck(prev => (prev && prev.for === checkFor && prev.fromSubmit) ? prev : { for: checkFor, ...checkFromResponse(d) })
    }, CHECK_DELAY_MS)
    return () => { stale = true; clearTimeout(timer) }
  }, [name, invite, checkFor])

  const handleSubmit = async (e) => {
    e.preventDefault()
    setError(null)
    const problem = usernameProblem(name)
    if (problem) {
      usernameRef.current?.focus()
      return setError({ key: `errors.${problem.code}`, params: problem.params })
    }
    if (form.password !== form.confirm) return setError({ key: 'auth.passwordMismatch' })
    if (!agreed) return setError({ key: 'errors.TERMS_REQUIRED' })
    const pwErr = validatePassword(form.password)
    if (pwErr) return setError({ key: pwErr })
    setLoading(true)
    try {
      const data = await api.post('/api/auth/signup', {
        username:     form.username.trim(),
        display_name: form.display_name.trim(),
        password:     form.password,
        invite_code:  form.invite_code.trim(),
        accepted_terms: agreed,
      })
      if (data.ok) {
        login(data.user)
        const target = nextParam || (from ? `${from.pathname || ''}${from.search || ''}${from.hash || ''}` : '')
        navigate(target || '/home', { replace: true })
      } else {
        if (data.code === 'USERNAME_TAKEN') {
          // Someone took it between the check and the submit.
          setCheck({ for: checkFor, state: 'unavailable', code: data.code, fromSubmit: true })
          usernameRef.current?.focus()
        }
        setError(!data.status ? { key: 'auth.connectionError' } : { response: data })
      }
    } catch {
      setError({ key: 'auth.connectionError' })
    } finally {
      setLoading(false)
    }
  }

  return (
    <div data-theme="light" data-bs-theme="light">
      {/* Fixed background canvas */}
      <div style={{ position: 'fixed', inset: 0, zIndex: 0 }}>
        <FlowerCanvas origin="right" />
      </div>
      <div style={{ position: 'fixed', top: '0.75rem', right: '1rem', zIndex: 10 }}>
        <LangSwitch />
      </div>

      {/* Scrollable content */}
      <div className="login-page-overlay" style={{
        position: 'relative',
        zIndex: 1,
        minHeight: '100vh',
        width: '100%',
        maxWidth: 650,
        padding: 'clamp(1.2rem, 4vh, 2rem)',
        paddingBottom: 'calc(clamp(1.2rem, 4vh, 2rem) + env(safe-area-inset-bottom, 16px))',
        boxSizing: 'border-box',
        pointerEvents: 'none',
      }}>
        {/* Top spacer */}
        <div style={{ flex: '0 1 min(1.5rem, 3vh)', minHeight: '0.5rem' }} />

        <div style={{
          display: 'flex', flexDirection: 'column',
          alignItems: 'center', width: '100%',
          pointerEvents: 'auto',
        }}>
          <svg viewBox="0 0 160 130" fill="none" xmlns="http://www.w3.org/2000/svg"
               style={{ width: 'clamp(64px, 10vw, 96px)', height: 'auto', marginBottom: 'clamp(0.5rem, 2vh, 1.25rem)', color: 'var(--brand-arch, #304E42)' }}>
            <path d="M14 118 C14 118 14 34 80 16 C146 34 146 118 146 118 L128 118 C128 118 128 50 80 34 C32 50 32 118 32 118 Z" fill="currentColor"/>
            <path d="M48 118 C48 92 112 92 112 118 Z" fill="currentColor"/>
            <ellipse cx="80" cy="120" rx="66" ry="6" fill="currentColor" opacity="0.15"/>
          </svg>
          <h1 style={{
            fontFamily: "'Playfair Display', serif",
            fontWeight: 800, fontSize: 'clamp(1.6rem, 4vw, 2.8rem)',
            color: '#1a1a1a', letterSpacing: '-0.02em', margin: '0 0 clamp(1rem, 4vh, 2rem)',
          }}>
            Arch Bay
          </h1>
        </div>

        <div style={{ pointerEvents: 'auto', width: '100%', maxWidth: 600 }}>
          <div style={{
            background: 'rgba(255,255,255,0.80)',
            backdropFilter: 'blur(14px)', WebkitBackdropFilter: 'blur(14px)',
            borderRadius: 16, padding: 'clamp(1rem, 4vw, 2rem) clamp(1rem, 4vw, 2rem) clamp(0.8rem, 3vw, 1.75rem)',
            boxShadow: '0 8px 32px rgba(0,0,0,0.10)',
            border: '1px solid rgba(255,255,255,0.65)',
            ...CARD_TOKENS,
          }}>
            <h2 style={{ fontWeight: 700, marginBottom: 4, fontSize: '1.3rem', textAlign: 'center' }}>{t('auth.createAccount')}</h2>
            <div style={{ marginBottom: '1.4rem' }} />

            <form onSubmit={handleSubmit}>
              {[
                // The invite code comes first: a username can only be checked with one.
                { key: 'invite_code',  label: t('auth.inviteCode'),  type: 'text',     icon: 'fa-ticket-alt',  placeholder: t('auth.enterInviteCode') },
                { key: 'username',     label: t('auth.username'),    type: 'text',     icon: 'fa-user',        placeholder: t('auth.chooseUsername') },
                { key: 'display_name', label: t('auth.displayName'), type: 'text',     icon: 'fa-id-badge',    placeholder: t('auth.optionalName') },
                { key: 'password',     label: t('auth.password'),    type: 'password', icon: 'fa-lock',        placeholder: t('auth.passwordHint') },
                { key: 'confirm',      label: t('auth.confirm'),     type: 'password', icon: 'fa-lock',        placeholder: t('auth.confirmPassword') },
              ].map(({ key, label, type, icon, placeholder }) => (
                <div className="mb-3" key={key}>
                  <label htmlFor={`reg-${key}`} className="form-label fw-semibold" style={{ fontSize: '.875rem' }}>{label}</label>
                  <div className="login-group">
                    <i className={`fas ${icon} login-icon`} aria-hidden="true" />
                    <input
                      id={`reg-${key}`}
                      ref={key === 'username' ? usernameRef : undefined}
                      type={type}
                      className="login-input"
                      placeholder={placeholder}
                      value={form[key]}
                      onChange={set(key)}
                      // Locked while a submit is in flight, so its answer is
                      // always about what the fields still say.
                      readOnly={loading}
                      required={key !== 'display_name'}
                      autoComplete={type === 'password' ? 'new-password' : key === 'username' ? 'username' : 'off'}
                      {...(key === 'username' ? {
                        autoCapitalize: 'none', autoCorrect: 'off', spellCheck: false,
                        'aria-invalid': status.tone === 'bad' ? 'true' : undefined,
                        'aria-describedby': 'reg-username-rule reg-username-status',
                      } : null)}
                      {...(key === 'display_name' ? { 'aria-describedby': 'reg-display_name-hint' } : null)}
                    />
                  </div>
                  {key === 'username' && (
                    <>
                      {/* The rule is always there; the verdict appears under it. */}
                      <div id="reg-username-rule" style={{ ...HINT_STYLE, color: TONE_COLOR.hint }}>
                        {t('auth.usernameRule', { min: USERNAME_MIN, max: USERNAME_MAX })}
                      </div>
                      <div
                        id="reg-username-status"
                        role="status"
                        data-tone={hasVerdict ? status.tone : undefined}
                        style={hasVerdict
                          ? { ...HINT_STYLE, color: TONE_COLOR[status.tone], fontWeight: TONE_ICON[status.tone] ? 600 : 400 }
                          : undefined}
                      >
                        {hasVerdict && TONE_ICON[status.tone] && <i className={`fas ${TONE_ICON[status.tone]}`} aria-hidden="true" style={{ marginRight: '.35rem' }} />}
                        {hasVerdict && t(status.key, status.params)}
                      </div>
                    </>
                  )}
                  {key === 'display_name' && (
                    <div id="reg-display_name-hint" style={{ ...HINT_STYLE, color: TONE_COLOR.hint }}>
                      {t('auth.displayNameHint')}
                    </div>
                  )}
                </div>
              ))}

              <div className="form-check legal-agree mb-3">
                <input id="reg-agree" type="checkbox" className="form-check-input"
                       checked={agreed} onChange={e => setAgreed(e.target.checked)}
                       aria-invalid={error?.key === 'errors.TERMS_REQUIRED' || undefined}
                       aria-describedby={error ? 'reg-error' : undefined} />
                <label htmlFor="reg-agree" className="form-check-label"><AgreeSentence onOpen={setReading} /></label>
              </div>

              {/* Next to the button, as on the sign-in page: the form is taller
                  than a phone screen, and an error at the top would be off it. */}
              {error && (
                <div id="reg-error" className="alert alert-danger py-2 small mb-3" role="alert">
                  {error.response ? errText(error.response, t, 'auth.registrationFailed') : t(error.key, error.params)}
                </div>
              )}

              <button
                type="submit"
                className="btn btn-primary w-100 mt-1"
                style={{ height: 44, fontSize: '1rem' }}
                disabled={loading}
              >
                {loading ? <span className="spinner-border spinner-border-sm" /> : t('auth.createAccount')}
              </button>
            </form>

            <p className="text-center mt-3 mb-0" style={{ fontSize: '.85rem', color: '#666' }}>
              {t('auth.haveAccount')}{' '}
              <Link to={{ pathname: '/login', search: location.search }} state={location.state} style={{ color: 'var(--accent-text)', fontWeight: 600 }}>{t('auth.signIn')}</Link>
            </p>
          </div>
        </div>
      </div>

      {reading && <LegalDialog doc={reading} onClose={() => setReading(null)} />}
    </div>
  )
}
