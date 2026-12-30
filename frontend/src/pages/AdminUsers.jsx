import React, { useState, useEffect, useRef } from 'react'
import { pageIcon } from '../nav'
import PageShell, { PageIcon } from '../components/PageShell'
import { SearchBox, SortToggle } from '../components/ModuleShell'
import { useAuth } from '../App'
import { useNavigate } from 'react-router-dom'
import HandLoader from '../components/HandLoader'
import { api } from '../api'
import { useI18n, errText } from '../i18n/index.jsx'
import { parseTs } from '../i18n/fmt'
import { validatePassword } from '../utils'
import { EXTEND_DAYS, addDays, codeStatus, utcToday } from '../lib/inviteDates'
import InviteExtendModal from '../components/InviteExtendModal'
import { USERNAME_MIN, USERNAME_MAX, usernameProblem } from '../lib/username'

const ROLES = ['horizon', 'admin', 'svip', 'vip', 'user']
const ROLE_COLORS = {
  horizon: 'role-horizon', admin: 'role-horizonadmin',
  svip: 'role-vip1', vip: 'role-vip2', user: 'role-user',
}

// User list columns: [class suffix, header icon, accessible-name key]. The
// header is icons only; the name is what a screen reader announces.
const ULIST_COLS = [
  ['who',     'fa-user',          'admin.col.who'],
  ['handle',  'fa-at',            'admin.col.handle'],
  ['email',   'fa-envelope',      'admin.col.email'],
  ['role',    'fa-shield-halved', 'admin.col.role'],
  ['status',  'fa-circle-check',  'admin.col.status'],
  ['date',    'fa-calendar',      'admin.col.date'],
  ['actions', 'fa-sliders',       'admin.col.actions'],
]

const EMPTY_NEW       = { username: '', password: '', role: 'user', email: '', display_name: '' }
const EMPTY_CODE_FORM = { code: '', valid_from: '', valid_to: '' }

// Invite code dates are UTC days, on the server too.
const newCodeForm = () => ({ ...EMPTY_CODE_FORM, valid_from: utcToday(), valid_to: addDays(utcToday(), EXTEND_DAYS) })

export default function AdminUsers() {
  const { user } = useAuth()
  const navigate  = useNavigate()
  const { t, fmt } = useI18n()

  const [users, setUsers]     = useState([])
  const [loading, setLoading] = useState(true)
  const [search, setSearch]   = useState('')
  const [sort, setSort]       = useState('newest')
  const [msg, setMsg]         = useState(null)

  // Create user modal state
  const [newUser, setNewUser]   = useState(EMPTY_NEW)
  const [creating, setCreating] = useState(false)

  // Edit modal state
  const [editTarget, setEditTarget] = useState(null)
  const [editForm, setEditForm]     = useState({ display_name: '', email: '', password: '' })
  const [saving, setSaving]         = useState(false)
  const [editErr, setEditErr]       = useState(null)

  // Invite codes state (horizon only)
  const [codes, setCodes]           = useState([])
  const [codesLoading, setCodesLoading] = useState(false)
  const [codeForm, setCodeForm]     = useState(newCodeForm)
  const [creatingCode, setCreatingCode] = useState(false)
  // Shown INSIDE the invite modal. The page flash sits behind the Bootstrap
  // modal backdrop, so a server rejection (duplicate code, bad dates) used to
  // look like the Create button did nothing.
  const [codeErr, setCodeErr]       = useState(null)
  const [extendTarget, setExtendTarget] = useState(null)
  // Same reason, for the Create user modal. Kept as { key, params } or
  // { response } so it follows a language switch.
  const [createErr, setCreateErr]   = useState(null)
  const createNameRef = useRef(null)

  const isAdmin   = user?.role_info?.permissions?.includes('admin')
  const isHorizon = user?.username === 'horizon'

  useEffect(() => {
    if (!isAdmin) { navigate('/home'); return }
    load()
    if (isHorizon) loadCodes()
  }, [])

  const load = () =>
    api.get('/api/auth/users')
       .then(d => { if (d.ok) setUsers(d.users) })
       .finally(() => setLoading(false))

  const loadCodes = () => {
    setCodesLoading(true)
    return api.get('/api/auth/invite-codes')
       .then(d => { if (d.ok) setCodes(d.codes) })
       .finally(() => setCodesLoading(false))
  }

  // Close a Bootstrap modal by id through its JS instance (the way the
  // backdrop and body class get cleaned up), falling back to the dismiss
  // button when the bundle is not on window.
  const hideBsModal = (id) => {
    const el = document.getElementById(id)
    if (!el) return
    const Bs = window.bootstrap?.Modal
    if (Bs?.getOrCreateInstance) { Bs.getOrCreateInstance(el).hide(); return }
    el.querySelector('[data-bs-dismiss="modal"]')?.click()
  }

  const scrollToCodes = () =>
    document.getElementById('invite-codes')?.scrollIntoView({ behavior: 'smooth', block: 'start' })

  const resetCodeForm = () => {
    setCodeForm(newCodeForm())
    setCodeErr(null)
  }

  const createCode = async (e) => {
    e.preventDefault()
    // Validate here and say so inside the modal: the browser's own "required"
    // bubble is easy to miss on a phone under a scrolled dialog.
    const code = codeForm.code.trim()
    if (!code) { setCodeErr(t('admin.codes.enterCode')); return }
    if (!codeForm.valid_from || !codeForm.valid_to) { setCodeErr(t('admin.codes.datesRequired')); return }
    if (codeForm.valid_to < codeForm.valid_from) { setCodeErr(t('admin.codes.dateOrder')); return }
    setCodeErr(null)
    setCreatingCode(true)
    const d = await api.post('/api/auth/invite-codes', { ...codeForm, code })
    setCreatingCode(false)
    if (d.ok) {
      hideBsModal('codeModal')
      resetCodeForm()
      flash(t('admin.codes.created'))
      await loadCodes()
      scrollToCodes()
    } else {
      // Keep the modal open so the message is read where the mistake was made.
      setCodeErr(errText(d, t, 'admin.codes.createFailed'))
    }
  }

  const codeExtended = (updated) => {
    // The answer may arrive after another code's dialog was opened.
    setExtendTarget(open => (open?.id === updated.id ? null : open))
    setCodes(list => list.map(c => (c.id === updated.id ? updated : c)))
    flash(t('admin.codes.extended', { code: updated.code, date: updated.valid_to }))
  }

  const deleteCode = async (id) => {
    if (!window.confirm(t('admin.codes.confirmDelete'))) return
    const d = await api.delete(`/api/auth/invite-codes/${id}`)
    if (d.ok) { flash(t('admin.codes.deleted')); loadCodes() }
    else flash(errText(d, t), 'danger')
  }

  const flash = (text, type = 'success', ms = 3000) => {
    setMsg({ type, text })
    if (ms > 0) setTimeout(() => setMsg(null), ms)
  }

  // ── Role ──────────────────────────────────────────────────────────
  const updateRole = async (username, role) => {
    const d = await api.put(`/api/auth/users/${username}/role`, { role })
    if (d.ok) { flash(t('admin.roleUpdated', { name: username })); load() }
    else flash(errText(d, t), 'danger')
  }

  // ── Activate / Deactivate ─────────────────────────────────────────
  const toggleStatus = async (username, is_active) => {
    const d = await api.put(`/api/auth/users/${username}/status`, { is_active })
    if (d.ok) load()
    else flash(errText(d, t), 'danger')
  }

  // ── Delete ────────────────────────────────────────────────────────
  const toggleFx = async (username, qualified) => {
    const d = await api.put(`/api/auth/users/${username}/fx`, { qualified })
    if (d.ok) { flash(t(qualified ? 'admin.fxQualified' : 'admin.fxRevoked', { name: username })); load() }
    else flash(errText(d, t), 'danger')
  }

  const deleteUser = async (username) => {
    if (!window.confirm(t('admin.confirmDeleteUser', { name: username }))) return
    const d = await api.delete(`/api/auth/users/${username}`)
    if (d.ok) { flash(t('admin.userDeleted', { name: username })); load() }
    else flash(errText(d, t), 'danger')
  }

  // ── Create ────────────────────────────────────────────────────────
  const createUser = async (e) => {
    e.preventDefault()
    // Same rule as the signup page; the server checks it again.
    const username = newUser.username.trim()
    setCreateErr(null)
    const problem = usernameProblem(username)
    if (problem) {
      setCreateErr({ key: `errors.${problem.code}`, params: problem.params, field: 'username' })
      createNameRef.current?.focus()
      return
    }
    const pwErr = validatePassword(newUser.password)
    if (pwErr) { setCreateErr({ key: pwErr }); return }
    setCreating(true)
    const d = await api.post('/api/auth/register', { ...newUser, username })
    if (d.ok) {
      flash(t('admin.create.created'))
      setNewUser(EMPTY_NEW)
      document.getElementById('createModal').querySelector('[data-bs-dismiss="modal"]').click()
      load()
    } else {
      const aboutName = String(d.code || '').startsWith('USERNAME_')
      setCreateErr({ response: d, field: aboutName ? 'username' : undefined })
      if (aboutName) createNameRef.current?.focus()
    }
    setCreating(false)
  }

  // ── Edit (open modal) ─────────────────────────────────────────────
  const openEdit = (u) => {
    setEditTarget(u)
    setEditErr(null)
    setEditForm({ display_name: u.display_name, email: u.email, password: '' })
  }

  // ── Edit (save) ───────────────────────────────────────────────────
  const saveEdit = async (e) => {
    e.preventDefault()
    if (!editTarget) return
    setEditErr(null)

    // Validate locally and surface the message INSIDE the modal. Page-level
    // flash() sits behind the Bootstrap modal z-index, so earlier failures
    // rendered invisibly => "Save changes does nothing".
    if (!editForm.display_name.trim()) {
      setEditErr(t('admin.edit.nameRequired'))
      return
    }
    const emailVal = editForm.email.trim()
    if (emailVal && !/^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(emailVal)) {
      setEditErr(t('admin.edit.badEmail'))
      return
    }
    setSaving(true)

    const username = editTarget.username
    let ok = true

    // Update profile (display_name + email)
    const profileChanged =
      editForm.display_name !== editTarget.display_name ||
      editForm.email        !== editTarget.email

    if (profileChanged) {
      const d = await api.put(`/api/auth/users/${username}/profile`, {
        display_name: editForm.display_name.trim(),
        email:        emailVal,
      })
      if (!d.ok) { setEditErr(errText(d, t, 'admin.edit.profileFailed')); ok = false }
    }

    // Reset password (only if filled in)
    if (ok && editForm.password) {
      const pwErr = validatePassword(editForm.password)
      if (pwErr) { setEditErr(t(pwErr)); setSaving(false); return }
      const d = await api.put(`/api/auth/users/${username}/password`, {
        password: editForm.password,
      })
      if (!d.ok) { setEditErr(errText(d, t, 'admin.edit.passwordFailed')); ok = false }
    }

    setSaving(false)
    if (ok) {
      document.getElementById('editModal').querySelector('[data-bs-dismiss="modal"]').click()
      setEditForm({ display_name: '', email: '', password: '' })
      setEditTarget(null)
      setEditErr(null)
      flash(t('admin.userUpdated', { name: username }))
      load()
    }
  }

  const q = search.trim().toLowerCase()
  const dir = sort === 'oldest' ? 1 : -1
  // By join date; an account without one stays at the end in both orders.
  const filtered = users
    .filter(u => `${u.username}\n${u.display_name}`.toLowerCase().includes(q))
    .sort((a, b) => !a.created_at - !b.created_at || dir * (parseTs(a.created_at) - parseTs(b.created_at)) || 0)

  return (
    <PageShell>
      <div className="page-head">
        <h1 className="page-title"><PageIcon icon={pageIcon('/admin')} /><span>{t('nav.userManagement')}</span></h1>
        <div className="page-head__actions">
          {/* The Invite Codes section sits under a long user table; this
              link is how horizon gets there without scrolling past everyone. */}
          {isHorizon && (
            <button type="button" className="btn btn-outline-secondary btn-sm" onClick={scrollToCodes}
                    data-invite-quick-link>
              <i className="fas fa-ticket-alt me-1" />{t('admin.inviteCodesLink')}
            </button>
          )}
          <button className="btn btn-primary btn-sm" data-bs-toggle="modal" data-bs-target="#createModal">
            <i className="fas fa-plus me-1" />{t('admin.addUser')}
          </button>
        </div>
      </div>

      {msg && (
        <div className={`alert alert-${msg.type} alert-dismissible py-2`}>
          {msg.text}
          <button type="button" className="btn-close" onClick={() => setMsg(null)} />
        </div>
      )}

      {/* Stats */}
      <div className="row g-3 mb-4">
        {[
          ['admin.stats.total',  users.length,                                                      'fa-users',      'primary'],
          ['admin.stats.active', users.filter(u => u.is_active).length,                             'fa-user-check', 'success'],
          ['admin.stats.admins', users.filter(u => ['horizon','admin'].includes(u.role)).length,    'fa-user-shield','warning'],
        ].map(([labelKey, val, icon, color]) => (
          <div key={labelKey} className="col-4">
            <div className="stat-card">
              <i className={`fas ${icon} text-${color} mb-2`} style={{ fontSize: '1.4rem' }} />
              <div className="stat-number">{val}</div>
              <div className="stat-label">{t(labelKey)}</div>
            </div>
          </div>
        ))}
      </div>

      <div className="d-flex gap-2 mb-3">
        <SearchBox value={search} onChange={setSearch} placeholder={t('admin.searchPlaceholder')} />
        <SortToggle value={sort} onChange={setSort} />
      </div>

      {/* User list — one set of rows, three layouts. The card is a size
          container; .ulist CSS picks compact / split / wide from the card's own
          width, so the sidebar opening or closing is what makes it snap. */}
      <div className="card ulist">
        {loading ? (
          <div className="text-center p-5"><HandLoader /></div>
        ) : (
          <div className="ulist__table" role="table" aria-label={t('admin.usersTable')}>
            <div className="ulist__head" role="row" style={{ '--i': 0 }}>
              {ULIST_COLS.map(([key, icon, labelKey]) => (
                <span key={key} className={`ulist__th ulist__${key}`} role="columnheader" aria-label={t(labelKey)} title={t(labelKey)}>
                  <i className={`fas ${icon}`} aria-hidden="true" />
                </span>
              ))}
            </div>

            {filtered.map((u, i) => (
              // --i drives the top-to-bottom stagger; capped so a long list
              // does not leave the bottom rows waiting.
              <div key={u.username} className={`ulist__row${u.is_active ? '' : ' is-inactive'}`} role="row" style={{ '--i': Math.min(i + 1, 12) }}>
                <div className="ulist__who" role="cell">
                  <span className="ulist__avatar" aria-hidden="true">{u.display_name?.[0]?.toUpperCase()}</span>
                  {/* @handle and the join date sit with the name until each
                      gets a column of its own (split, then wide) */}
                  <div className="ulist__id">
                    <span className="ulist__name">{u.display_name}</span>
                    <span className="ulist__handle-inline">@{u.username}</span>
                    {u.created_at && (
                      <time className="ulist__date-inline" dateTime={u.created_at}>
                        {t('admin.joined', { date: fmt.date(u.created_at, 'short') })}
                      </time>
                    )}
                  </div>
                </div>

                <div className="ulist__handle" role="cell">@{u.username}</div>

                <div className="ulist__email" role="cell">
                  {u.email || <span className="ulist__none" aria-label={t('admin.noEmail')}>—</span>}
                </div>

                <div className="ulist__role" role="cell">
                  {/* The badge is the control: one pill shows the role and changes it */}
                  <span className={`ulist__pill role-badge ${ROLE_COLORS[u.role] ?? 'role-user'}`}>
                    <select
                      className="ulist__select"
                      aria-label={t('admin.roleFor', { name: u.username })}
                      value={u.role}
                      onChange={e => updateRole(u.username, e.target.value)}
                    >
                      {ROLES.map(r => <option key={r} value={r}>{t(`admin.role.${r}`)}</option>)}
                    </select>
                    <i className="fas fa-chevron-down" aria-hidden="true" />
                  </span>
                </div>

                <div className="ulist__status" role="cell">
                  <span className="ulist__dot" aria-hidden="true" />
                  <span className="ulist__status-text">{u.is_active ? t('admin.statusActive') : t('admin.statusInactive')}</span>
                </div>

                <div className="ulist__date tnum" role="cell">
                  {u.created_at
                    ? <time dateTime={u.created_at} title={u.created_at}>{fmt.date(u.created_at)}</time>
                    : <span className="ulist__none">—</span>}
                </div>

                <div className="ulist__actions" role="cell">
                  {/* Split / wide: every action inline */}
                  <span className="ulist__inline">
                    <button
                      type="button"
                      className="ulist__btn"
                      data-bs-toggle="modal"
                      data-bs-target="#editModal"
                      onClick={() => openEdit(u)}
                      aria-label={t('admin.editUser', { name: u.username })}
                      title={t('common.edit')}
                    >
                      <i className="fas fa-pen" aria-hidden="true" />
                    </button>
                    <button
                      type="button"
                      className={`ulist__btn ${u.is_active ? 'ulist__btn--warn' : 'ulist__btn--ok'}`}
                      onClick={() => toggleStatus(u.username, !u.is_active)}
                      aria-label={t(u.is_active ? 'admin.deactivateUser' : 'admin.activateUser', { name: u.username })}
                      title={u.is_active ? t('admin.deactivate') : t('admin.activate')}
                    >
                      <i className={`fas ${u.is_active ? 'fa-user-slash' : 'fa-user-check'}`} aria-hidden="true" />
                    </button>
                    {(() => {
                      const builtIn = u.role === 'horizon' || u.role === 'admin'
                      const qualified = builtIn || !!u.fx_qualified
                      return (
                        <button
                          type="button"
                          className={`ulist__btn ${qualified ? 'ulist__btn--ok' : ''}`}
                          onClick={() => !builtIn && toggleFx(u.username, !u.fx_qualified)}
                          disabled={builtIn}
                          aria-label={t(qualified ? 'admin.fxRevokeFor' : 'admin.fxGrantFor', { name: u.username })}
                          title={builtIn
                            ? t('admin.fxAlwaysOn')
                            : (u.fx_qualified ? t('admin.fxRevoke') : t('admin.fxGrant'))}
                        >
                          <i className="fas fa-money-bill-transfer" aria-hidden="true" />
                        </button>
                      )
                    })()}
                    {/* Delete (hide for root admin) — the slot stays so columns line up */}
                    {u.username !== 'horizon' ? (
                      <button
                        type="button"
                        className="ulist__btn ulist__btn--danger"
                        onClick={() => deleteUser(u.username)}
                        aria-label={t('admin.deleteUser', { name: u.username })}
                        title={t('common.delete')}
                      >
                        <i className="fas fa-trash" aria-hidden="true" />
                      </button>
                    ) : <span className="ulist__btn ulist__btn--void" aria-hidden="true" />}
                  </span>

                  {/* Compact: the same actions behind ··· */}
                  <div className="dropdown ulist__more">
                    <button
                      type="button"
                      className="ulist__btn"
                      data-bs-toggle="dropdown"
                      aria-expanded="false"
                      aria-label={t('admin.actionsFor', { name: u.username })}
                    >
                      <i className="fas fa-ellipsis" aria-hidden="true" />
                    </button>
                    <ul className="dropdown-menu dropdown-menu-end">
                      <li>
                        <button
                          type="button"
                          className="dropdown-item"
                          data-bs-toggle="modal"
                          data-bs-target="#editModal"
                          onClick={() => openEdit(u)}
                        >
                          <i className="fas fa-pen me-2" aria-hidden="true" />{t('common.edit')}
                        </button>
                      </li>
                      <li>
                        <button type="button" className="dropdown-item" onClick={() => toggleStatus(u.username, !u.is_active)}>
                          <i className={`fas ${u.is_active ? 'fa-user-slash' : 'fa-user-check'} me-2`} aria-hidden="true" />
                          {u.is_active ? t('admin.deactivate') : t('admin.activate')}
                        </button>
                      </li>
                      {u.role !== 'horizon' && u.role !== 'admin' && (
                        <li>
                          <button type="button" className="dropdown-item" onClick={() => toggleFx(u.username, !u.fx_qualified)}>
                            <i className="fas fa-money-bill-transfer me-2" aria-hidden="true" />
                            {u.fx_qualified ? t('admin.fxRevoke') : t('admin.fxGrant')}
                          </button>
                        </li>
                      )}
                      {u.username !== 'horizon' && (
                        <li>
                          <button type="button" className="dropdown-item text-danger" onClick={() => deleteUser(u.username)}>
                            <i className="fas fa-trash me-2" aria-hidden="true" />{t('common.delete')}
                          </button>
                        </li>
                      )}
                    </ul>
                  </div>
                </div>
              </div>
            ))}
          </div>
        )}
        {!loading && filtered.length === 0 && (
          <div className="text-center py-4 text-muted small">{t('admin.noMatch')}</div>
        )}
      </div>

      {/* ── Invite Codes Section (horizon only) ── */}
      {isHorizon && (
        <div className="mt-5" id="invite-codes" style={{ scrollMarginTop: 72 }}>
          <div className="d-flex justify-content-between align-items-center mb-3">
            <h5 className="fw-bold mb-0">
              <i className="fas fa-ticket-alt me-2 text-primary" />{t('admin.codes.heading')}
            </h5>
            <button className="btn btn-primary btn-sm" data-bs-toggle="modal" data-bs-target="#codeModal"
                    onClick={() => setCodeErr(null)}>
              <i className="fas fa-plus me-1" />{t('admin.codes.new')}
            </button>
          </div>

          <div className="card">
            {codesLoading ? (
              <div className="text-center p-4"><HandLoader /></div>
            ) : codes.length === 0 ? (
              <div className="text-center py-4 text-muted small">{t('admin.codes.empty')}</div>
            ) : (
              <div className="table-responsive">
                <table className="table table-sm mb-0">
                  <thead className="table-light">
                    <tr>
                      <th>{t('admin.codes.code')}</th>
                      <th>{t('admin.codes.validFrom')}</th>
                      <th>{t('admin.codes.validTo')}</th>
                      <th>{t('admin.codes.status')}</th>
                      <th></th>
                    </tr>
                  </thead>
                  <tbody>
                    {codes.map(c => {
                      const status = codeStatus(c)
                      return (
                        <tr key={c.id}>
                          <td><code className="fw-bold">{c.code}</code></td>
                          <td>{c.valid_from}</td>
                          <td>{c.valid_to}</td>
                          <td>
                            {status === 'active'
                              ? <span className="badge bg-success">{t('admin.codes.statusActive')}</span>
                              : status === 'expired'
                              ? <span className="badge bg-secondary">{t('admin.codes.statusExpired')}</span>
                              : <span className="badge bg-warning text-dark">{t('admin.codes.statusUpcoming')}</span>
                            }
                          </td>
                          <td>
                            {/* Stacked on a phone, so both stay on screen. */}
                            <div className="d-flex flex-column flex-sm-row justify-content-end gap-2">
                              <button
                                type="button"
                                className="btn btn-sm btn-outline-primary text-nowrap"
                                aria-label={t('admin.codes.extendLabel', { code: c.code })}
                                onClick={() => setExtendTarget(c)}
                              >
                                {t('admin.codes.extend')}
                              </button>
                              <button
                                type="button"
                                className="btn btn-sm btn-outline-danger"
                                aria-label={t('admin.codes.deleteLabel', { code: c.code })}
                                onClick={() => deleteCode(c.id)}
                              >
                                <i className="fas fa-trash" />
                              </button>
                            </div>
                          </td>
                        </tr>
                      )
                    })}
                  </tbody>
                </table>
              </div>
            )}
          </div>
        </div>
      )}

      {/* ── Create User Modal ── */}
      <div className="modal fade" id="createModal" tabIndex="-1">
        <div className="modal-dialog">
          <div className="modal-content">
            <form onSubmit={createUser}>
              <div className="modal-header">
                <h5 className="modal-title">{t('admin.create.title')}</h5>
                <button type="button" className="btn-close" data-bs-dismiss="modal" onClick={() => setCreateErr(null)} />
              </div>
              <div className="modal-body">
                {createErr && (
                  <div className="alert alert-danger py-2 small mb-3" role="alert" data-create-error>
                    {createErr.response ? errText(createErr.response, t) : t(createErr.key, createErr.params)}
                  </div>
                )}
                {[
                  ['auth.username',    'username',     'text',     'admin.create.usernamePlaceholder'],
                  ['auth.password',    'password',     'password', 'auth.passwordHint'],
                  ['auth.displayName', 'display_name', 'text',     'admin.create.displayNamePlaceholder'],
                  ['admin.col.email',  'email',        'email',    'admin.create.emailPlaceholder'],
                ].map(([labelKey, key, type, placeholderKey]) => (
                  <div className="mb-3" key={key}>
                    <label className="form-label">{t(labelKey)}</label>
                    <input
                      type={type}
                      className="form-control"
                      placeholder={t(placeholderKey)}
                      value={newUser[key]}
                      onChange={e => { setCreateErr(null); setNewUser(u => ({ ...u, [key]: e.target.value })) }}
                      required={key !== 'email'}
                      {...(key === 'username' ? {
                        ref: createNameRef,
                        autoCapitalize: 'none', autoCorrect: 'off', spellCheck: false,
                        'aria-describedby': 'create-username-hint',
                        'aria-invalid': createErr?.field === 'username' ? 'true' : undefined,
                      } : null)}
                    />
                    {key === 'username' && (
                      <div id="create-username-hint" className="form-text">
                        {t('admin.create.usernameHint', { min: USERNAME_MIN, max: USERNAME_MAX })}
                      </div>
                    )}
                  </div>
                ))}
                <div className="mb-3">
                  <label className="form-label">{t('admin.col.role')}</label>
                  <select
                    className="form-select"
                    value={newUser.role}
                    onChange={e => setNewUser(u => ({ ...u, role: e.target.value }))}
                  >
                    {ROLES.map(r => <option key={r} value={r}>{t(`admin.role.${r}`)}</option>)}
                  </select>
                </div>
              </div>
              <div className="modal-footer">
                <button type="button" className="btn btn-secondary" data-bs-dismiss="modal" onClick={() => setCreateErr(null)}>{t('common.cancel')}</button>
                <button type="submit" className="btn btn-primary" disabled={creating}>
                  {creating ? <span className="spinner-border spinner-border-sm" /> : t('admin.create.submit')}
                </button>
              </div>
            </form>
          </div>
        </div>
      </div>

      {/* ── Edit User Modal ── */}
      <div className="modal fade" id="editModal" tabIndex="-1">
        <div className="modal-dialog">
          <div className="modal-content">
            <form onSubmit={saveEdit} noValidate>
              <div className="modal-header">
                <h5 className="modal-title">
                  {t('admin.edit.title')} — <span className="text-muted fw-normal">@{editTarget?.username}</span>
                </h5>
                <button type="button" className="btn-close" data-bs-dismiss="modal" />
              </div>
              <div className="modal-body">
                {editErr && (
                  <div className="alert alert-danger py-2">{editErr}</div>
                )}
                <div className="mb-3">
                  <label className="form-label">{t('auth.displayName')}</label>
                  <input
                    type="text"
                    className="form-control"
                    value={editForm.display_name}
                    onChange={e => setEditForm(f => ({ ...f, display_name: e.target.value }))}
                    required
                  />
                </div>
                <div className="mb-3">
                  <label className="form-label">{t('admin.col.email')}</label>
                  <input
                    type="email"
                    className="form-control"
                    value={editForm.email}
                    onChange={e => setEditForm(f => ({ ...f, email: e.target.value }))}
                  />
                </div>
                <div className="mb-3">
                  <label className="form-label">
                    {t('admin.edit.newPassword')} <span className="text-muted fw-normal">{t('admin.edit.keepBlank')}</span>
                  </label>
                  <input
                    type="password"
                    className="form-control"
                    placeholder={t('auth.passwordHint')}
                    autoComplete="new-password"
                    value={editForm.password}
                    onChange={e => setEditForm(f => ({ ...f, password: e.target.value }))}
                  />
                </div>
              </div>
              <div className="modal-footer">
                <button type="button" className="btn btn-secondary" data-bs-dismiss="modal">{t('common.cancel')}</button>
                <button type="submit" className="btn btn-primary" disabled={saving}>
                  {saving ? <span className="spinner-border spinner-border-sm" /> : t('admin.edit.save')}
                </button>
              </div>
            </form>
          </div>
        </div>
      </div>
      {extendTarget && (
        <InviteExtendModal invite={extendTarget} onClose={() => setExtendTarget(null)} onSaved={codeExtended} />
      )}

      {/* ── New Invite Code Modal ── */}
      <div className="modal fade" id="codeModal" tabIndex="-1" aria-labelledby="codeModalTitle">
        {/* Scrollable so the footer (Create) stays reachable on a phone when the
            keyboard or the date pickers take the height. */}
        <div className="modal-dialog modal-dialog-scrollable">
          <div className="modal-content">
            <form onSubmit={createCode} noValidate>
              <div className="modal-header">
                <h5 className="modal-title" id="codeModalTitle">{t('admin.codes.newTitle')}</h5>
                <button type="button" className="btn-close" data-bs-dismiss="modal" aria-label={t('common.close')} />
              </div>
              <div className="modal-body">
                {codeErr && (
                  <div className="alert alert-danger py-2 small mb-3" role="alert" data-code-error>
                    {codeErr}
                  </div>
                )}
                <div className="mb-3">
                  <label className="form-label" htmlFor="codeModalCode">{t('admin.codes.code')}</label>
                  <input
                    id="codeModalCode"
                    type="text"
                    className="form-control"
                    placeholder={t('admin.codes.codePlaceholder')}
                    autoComplete="off"
                    autoCapitalize="off"
                    spellCheck={false}
                    value={codeForm.code}
                    onChange={e => { setCodeErr(null); setCodeForm(f => ({ ...f, code: e.target.value })) }}
                    onBlur={e => setCodeForm(f => ({ ...f, code: e.target.value.trim() }))}
                    required
                  />
                </div>
                <div className="row g-2">
                  <div className="col-6">
                    <label className="form-label">{t('admin.codes.validFrom')}</label>
                    <input
                      type="date"
                      className="form-control"
                      value={codeForm.valid_from}
                      onChange={e => setCodeForm(f => ({ ...f, valid_from: e.target.value }))}
                      required
                    />
                  </div>
                  <div className="col-6">
                    <label className="form-label">{t('admin.codes.validTo')}</label>
                    <input
                      type="date"
                      className="form-control"
                      value={codeForm.valid_to}
                      onChange={e => setCodeForm(f => ({ ...f, valid_to: e.target.value }))}
                      required
                    />
                  </div>
                </div>
              </div>
              <div className="modal-footer">
                <button type="button" className="btn btn-secondary" data-bs-dismiss="modal" onClick={resetCodeForm}>{t('common.cancel')}</button>
                <button type="submit" className="btn btn-primary" disabled={creatingCode}>
                  {creatingCode ? <span className="spinner-border spinner-border-sm" /> : t('admin.codes.create')}
                </button>
              </div>
            </form>
          </div>
        </div>
      </div>
    </PageShell>
  )
}
