import React, { useState, useEffect } from 'react'
import { useAuth } from '../App'
import { useNavigate } from 'react-router-dom'
import HandLoader from '../components/HandLoader'
import { api } from '../api'
import { validatePassword } from '../utils'

const ROLES = ['horizon', 'admin', 'svip', 'vip', 'user']
const ROLE_COLORS = {
  horizon: 'role-horizon', admin: 'role-horizonadmin',
  svip: 'role-vip1', vip: 'role-vip2', user: 'role-user',
}

// User list columns: [class suffix, header icon, accessible name]. The header
// is icons only; the name is what a screen reader announces.
const ULIST_COLS = [
  ['who',     'fa-user',          'Name'],
  ['handle',  'fa-at',            'Username'],
  ['email',   'fa-envelope',      'Email'],
  ['role',    'fa-shield-halved', 'Role'],
  ['status',  'fa-circle-check',  'Status'],
  ['date',    'fa-calendar',      'Joined'],
  ['actions', 'fa-sliders',       'Actions'],
]

// created_at arrives as a naive ISO string ("2025-03-14T09:21:33.1"); show the day.
function fmtDate(iso) {
  const d = new Date(iso)
  return isNaN(d) ? iso : d.toLocaleDateString('en-GB', { day: 'numeric', month: 'short', year: 'numeric' })
}

const EMPTY_NEW       = { username: '', password: '', role: 'user', email: '', display_name: '' }
const EMPTY_CODE_FORM = { code: '', valid_from: '', valid_to: '' }

function todayStr() {
  return new Date().toISOString().slice(0, 10)
}
function plusDaysStr(n) {
  const d = new Date(); d.setDate(d.getDate() + n)
  return d.toISOString().slice(0, 10)
}

export default function AdminUsers() {
  const { user } = useAuth()
  const navigate  = useNavigate()

  const [users, setUsers]     = useState([])
  const [loading, setLoading] = useState(true)
  const [search, setSearch]   = useState('')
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
  const [codeForm, setCodeForm]     = useState({ ...EMPTY_CODE_FORM, valid_from: todayStr(), valid_to: plusDaysStr(30) })
  const [creatingCode, setCreatingCode] = useState(false)
  // Shown INSIDE the invite modal. The page flash sits behind the Bootstrap
  // modal backdrop, so a server rejection (duplicate code, bad dates) used to
  // look like the Create button did nothing.
  const [codeErr, setCodeErr]       = useState(null)

  // Password reveal cache (horizon only): { username: password }
  const [revealed, setRevealed] = useState({})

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
    setCodeForm({ ...EMPTY_CODE_FORM, valid_from: todayStr(), valid_to: plusDaysStr(30) })
    setCodeErr(null)
  }

  const createCode = async (e) => {
    e.preventDefault()
    // Validate here and say so inside the modal: the browser's own "required"
    // bubble is easy to miss on a phone under a scrolled dialog.
    const code = codeForm.code.trim()
    if (!code) { setCodeErr('Enter a code.'); return }
    if (!codeForm.valid_from || !codeForm.valid_to) { setCodeErr('Both dates are required.'); return }
    if (codeForm.valid_to < codeForm.valid_from) { setCodeErr('Valid To must be on or after Valid From.'); return }
    setCodeErr(null)
    setCreatingCode(true)
    const d = await api.post('/api/auth/invite-codes', { ...codeForm, code })
    setCreatingCode(false)
    if (d.ok) {
      hideBsModal('codeModal')
      resetCodeForm()
      flash('Invite code created.')
      await loadCodes()
      scrollToCodes()
    } else {
      // Keep the modal open so the message is read where the mistake was made.
      setCodeErr(d.error || 'Could not create the invite code.')
    }
  }

  const deleteCode = async (id) => {
    if (!window.confirm('Delete this invite code?')) return
    const d = await api.delete(`/api/auth/invite-codes/${id}`)
    if (d.ok) { flash('Invite code deleted.'); loadCodes() }
    else flash(d.error, 'danger')
  }

  const flash = (text, type = 'success', ms = 3000) => {
    setMsg({ type, text })
    if (ms > 0) setTimeout(() => setMsg(null), ms)
  }

  // ── Role ──────────────────────────────────────────────────────────
  const updateRole = async (username, role) => {
    const d = await api.put(`/api/auth/users/${username}/role`, { role })
    if (d.ok) { flash(`${username} role updated.`); load() }
    else flash(d.error, 'danger')
  }

  // ── Activate / Deactivate ─────────────────────────────────────────
  const toggleStatus = async (username, is_active) => {
    const d = await api.put(`/api/auth/users/${username}/status`, { is_active })
    if (d.ok) load()
    else flash(d.error, 'danger')
  }

  // ── Delete ────────────────────────────────────────────────────────
  const toggleFx = async (username, qualified) => {
    const d = await api.put(`/api/auth/users/${username}/fx`, { qualified })
    if (d.ok) { flash(`${username} FX ${qualified ? 'qualified' : 'revoked'}.`); load() }
    else flash(d.error, 'danger')
  }

  const deleteUser = async (username) => {
    if (!window.confirm(`Delete user "${username}"? This cannot be undone.`)) return
    const d = await api.delete(`/api/auth/users/${username}`)
    if (d.ok) { flash(`${username} deleted.`); load() }
    else flash(d.error, 'danger')
  }

  // ── Reveal password (horizon only) ────────────────────────────────
  // The server rejects anyone but horizon, but the button is only rendered
  // for horizon so the ordinary admin never sees an action that will 403.
  // Keep the stored value in state so the key button can show/hide; copy to
  // clipboard right away so the usual flow (switch to another test account)
  // is a single click.
  const revealPassword = async (username) => {
    if (revealed[username]) {
      setRevealed(r => {
        const n = { ...r }; delete n[username]; return n
      })
      return
    }
    const d = await api.get(`/api/auth/users/${username}/password`)
    if (!d.ok) { flash(d.error || 'Could not fetch password.', 'danger'); return }
    setRevealed(r => ({ ...r, [username]: d.password }))
    // 15 s is enough time to paste it into another window without burying
    // the horizon operator in a sticky banner.
    try {
      await navigator.clipboard.writeText(d.password)
      flash(`Password for @${username} copied: ${d.password}`, 'success', 15000)
    } catch (_) {
      flash(`Password for @${username}: ${d.password}`, 'success', 15000)
    }
  }

  // ── Create ────────────────────────────────────────────────────────
  const createUser = async (e) => {
    e.preventDefault()
    const pwErr = validatePassword(newUser.password)
    if (pwErr) { flash(pwErr, 'danger'); return }
    setCreating(true)
    const d = await api.post('/api/auth/register', newUser)
    if (d.ok) {
      flash('User created.')
      setNewUser(EMPTY_NEW)
      document.getElementById('createModal').querySelector('[data-bs-dismiss="modal"]').click()
      load()
    } else {
      flash(d.error, 'danger')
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
      setEditErr('Display name cannot be empty.')
      return
    }
    const emailVal = editForm.email.trim()
    if (emailVal && !/^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(emailVal)) {
      setEditErr('Please enter a valid email address (or leave it blank).')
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
      if (!d.ok) { setEditErr(d.error || 'Could not update profile.'); ok = false }
    }

    // Reset password (only if filled in)
    if (ok && editForm.password) {
      const pwErr = validatePassword(editForm.password)
      if (pwErr) { setEditErr(pwErr); setSaving(false); return }
      const d = await api.put(`/api/auth/users/${username}/password`, {
        password: editForm.password,
      })
      if (!d.ok) { setEditErr(d.error || 'Could not reset password.'); ok = false }
    }

    setSaving(false)
    if (ok) {
      document.getElementById('editModal').querySelector('[data-bs-dismiss="modal"]').click()
      setEditForm({ display_name: '', email: '', password: '' })
      setEditTarget(null)
      setEditErr(null)
      flash(`${username} updated.`)
      load()
    }
  }

  const filtered = users.filter(u =>
    u.username.toLowerCase().includes(search.toLowerCase()) ||
    u.display_name.toLowerCase().includes(search.toLowerCase())
  )

  return (
    <>
      <div className="d-flex justify-content-between align-items-center mb-4 gap-2 flex-wrap">
        <h4 className="fw-bold mb-0">User Management</h4>
        <div className="d-flex gap-2">
          {/* The Invite Codes section sits under a long user table; this
              link is how horizon gets there without scrolling past everyone. */}
          {isHorizon && (
            <button type="button" className="btn btn-outline-secondary btn-sm" onClick={scrollToCodes}
                    data-invite-quick-link>
              <i className="fas fa-ticket-alt me-1" />Invite Codes
            </button>
          )}
          <button className="btn btn-primary btn-sm" data-bs-toggle="modal" data-bs-target="#createModal">
            <i className="fas fa-plus me-1" />Add User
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
          ['Total Users', users.length,                                                             'fa-users',      'primary'],
          ['Active',      users.filter(u => u.is_active).length,                                    'fa-user-check', 'success'],
          ['Admins',      users.filter(u => ['horizon','admin'].includes(u.role)).length,     'fa-user-shield','warning'],
        ].map(([label, val, icon, color]) => (
          <div key={label} className="col-4">
            <div className="stat-card">
              <i className={`fas ${icon} text-${color} mb-2`} style={{ fontSize: '1.4rem' }} />
              <div className="stat-number">{val}</div>
              <div className="stat-label">{label}</div>
            </div>
          </div>
        ))}
      </div>

      {/* Search */}
      <div className="mb-3">
        <input
          className="form-control"
          placeholder="Search users…"
          value={search}
          onChange={e => setSearch(e.target.value)}
        />
      </div>

      {/* User list — one set of rows, three layouts. The card is a size
          container; .ulist CSS picks compact / split / wide from the card's own
          width, so the sidebar opening or closing is what makes it snap. */}
      <div className="card ulist">
        {loading ? (
          <div className="text-center p-5"><HandLoader /></div>
        ) : (
          <div className="ulist__table" role="table" aria-label="Users">
            <div className="ulist__head" role="row" style={{ '--i': 0 }}>
              {ULIST_COLS.map(([key, icon, label]) => (
                <span key={key} className={`ulist__th ulist__${key}`} role="columnheader" aria-label={label} title={label}>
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
                  <span className="ulist__name">{u.display_name}</span>
                  {/* Inline in compact; splits out into its own column when wide */}
                  <span className="ulist__handle-inline">@{u.username}</span>
                </div>

                <div className="ulist__handle" role="cell">@{u.username}</div>

                <div className="ulist__email" role="cell">
                  {u.email || <span className="ulist__none" aria-label="No email">—</span>}
                </div>

                <div className="ulist__role" role="cell">
                  {/* The badge is the control: one pill shows the role and changes it */}
                  <span className={`ulist__pill role-badge ${ROLE_COLORS[u.role] ?? 'role-user'}`}>
                    <select
                      className="ulist__select"
                      aria-label={`Role for ${u.username}`}
                      value={u.role}
                      onChange={e => updateRole(u.username, e.target.value)}
                    >
                      {ROLES.map(r => <option key={r} value={r}>{r}</option>)}
                    </select>
                    <i className="fas fa-chevron-down" aria-hidden="true" />
                  </span>
                </div>

                <div className="ulist__status" role="cell">
                  <span className="ulist__dot" aria-hidden="true" />
                  <span className="ulist__status-text">{u.is_active ? 'Active' : 'Inactive'}</span>
                </div>

                <div className="ulist__date tnum" role="cell">
                  {u.created_at
                    ? <time dateTime={u.created_at} title={u.created_at}>{fmtDate(u.created_at)}</time>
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
                      aria-label={`Edit ${u.username}`}
                      title="Edit"
                    >
                      <i className="fas fa-pen" aria-hidden="true" />
                    </button>
                    <button
                      type="button"
                      className={`ulist__btn ${u.is_active ? 'ulist__btn--warn' : 'ulist__btn--ok'}`}
                      onClick={() => toggleStatus(u.username, !u.is_active)}
                      aria-label={`${u.is_active ? 'Deactivate' : 'Activate'} ${u.username}`}
                      title={u.is_active ? 'Deactivate' : 'Activate'}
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
                          aria-label={`${qualified ? 'Revoke' : 'Grant'} FX posting for ${u.username}`}
                          title={builtIn
                            ? 'FX posting always on (admin/horizon)'
                            : (u.fx_qualified ? 'Revoke FX posting' : 'Grant FX posting')}
                        >
                          <i className="fas fa-money-bill-transfer" aria-hidden="true" />
                        </button>
                      )
                    })()}
                    {/* Reveal password (horizon only): shows the stored
                        plaintext so I can copy-paste into Login as someone
                        else for testing. Clicking again hides it. */}
                    {isHorizon && (
                      <button
                        type="button"
                        className="ulist__btn"
                        onClick={() => revealPassword(u.username)}
                        aria-label={`${revealed[u.username] ? 'Hide' : 'Show'} password for ${u.username}`}
                        title={revealed[u.username] ? `Hide password (currently: ${revealed[u.username]})` : 'Show password'}
                      >
                        <i className={`fas ${revealed[u.username] ? 'fa-eye-slash' : 'fa-key'}`} aria-hidden="true" />
                      </button>
                    )}
                    {/* Delete (hide for root admin) — the slot stays so columns line up */}
                    {u.username !== 'horizon' ? (
                      <button
                        type="button"
                        className="ulist__btn ulist__btn--danger"
                        onClick={() => deleteUser(u.username)}
                        aria-label={`Delete ${u.username}`}
                        title="Delete"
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
                      aria-label={`Actions for ${u.username}`}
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
                          <i className="fas fa-pen me-2" aria-hidden="true" />Edit
                        </button>
                      </li>
                      <li>
                        <button type="button" className="dropdown-item" onClick={() => toggleStatus(u.username, !u.is_active)}>
                          <i className={`fas ${u.is_active ? 'fa-user-slash' : 'fa-user-check'} me-2`} aria-hidden="true" />
                          {u.is_active ? 'Deactivate' : 'Activate'}
                        </button>
                      </li>
                      {u.role !== 'horizon' && u.role !== 'admin' && (
                        <li>
                          <button type="button" className="dropdown-item" onClick={() => toggleFx(u.username, !u.fx_qualified)}>
                            <i className="fas fa-money-bill-transfer me-2" aria-hidden="true" />
                            {u.fx_qualified ? 'Revoke FX posting' : 'Grant FX posting'}
                          </button>
                        </li>
                      )}
                      {isHorizon && (
                        <li>
                          <button type="button" className="dropdown-item" onClick={() => revealPassword(u.username)}>
                            <i className={`fas ${revealed[u.username] ? 'fa-eye-slash' : 'fa-key'} me-2`} aria-hidden="true" />
                            {revealed[u.username] ? 'Hide password' : 'Show password'}
                          </button>
                        </li>
                      )}
                      {u.username !== 'horizon' && (
                        <li>
                          <button type="button" className="dropdown-item text-danger" onClick={() => deleteUser(u.username)}>
                            <i className="fas fa-trash me-2" aria-hidden="true" />Delete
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
          <div className="text-center py-4 text-muted small">No users match.</div>
        )}
      </div>

      {/* ── Invite Codes Section (horizon only) ── */}
      {isHorizon && (
        <div className="mt-5" id="invite-codes" style={{ scrollMarginTop: 72 }}>
          <div className="d-flex justify-content-between align-items-center mb-3">
            <h5 className="fw-bold mb-0">
              <i className="fas fa-ticket-alt me-2 text-primary" />Invite Codes
            </h5>
            <button className="btn btn-primary btn-sm" data-bs-toggle="modal" data-bs-target="#codeModal"
                    onClick={() => setCodeErr(null)}>
              <i className="fas fa-plus me-1" />New Code
            </button>
          </div>

          <div className="card">
            {codesLoading ? (
              <div className="text-center p-4"><HandLoader /></div>
            ) : codes.length === 0 ? (
              <div className="text-center py-4 text-muted small">No invite codes yet.</div>
            ) : (
              <div className="table-responsive">
                <table className="table table-sm mb-0">
                  <thead className="table-light">
                    <tr>
                      <th>Code</th>
                      <th>Valid From</th>
                      <th>Valid To</th>
                      <th>Status</th>
                      <th></th>
                    </tr>
                  </thead>
                  <tbody>
                    {codes.map(c => {
                      const now   = new Date().toISOString().slice(0, 10)
                      const live  = c.valid_from <= now && now <= c.valid_to
                      const past  = now > c.valid_to
                      return (
                        <tr key={c.id}>
                          <td><code className="fw-bold">{c.code}</code></td>
                          <td>{c.valid_from}</td>
                          <td>{c.valid_to}</td>
                          <td>
                            {live
                              ? <span className="badge bg-success">Active</span>
                              : past
                              ? <span className="badge bg-secondary">Expired</span>
                              : <span className="badge bg-warning text-dark">Upcoming</span>
                            }
                          </td>
                          <td className="text-end">
                            <button
                              className="btn btn-sm btn-outline-danger"
                              onClick={() => deleteCode(c.id)}
                            >
                              <i className="fas fa-trash" />
                            </button>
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
                <h5 className="modal-title">Add New User</h5>
                <button type="button" className="btn-close" data-bs-dismiss="modal" />
              </div>
              <div className="modal-body">
                {[
                  ['Username',     'username',     'text',     'Username'],
                  ['Password',     'password',     'password', 'Min 6 characters'],
                  ['Display Name', 'display_name', 'text',     'Display name'],
                  ['Email',        'email',        'email',    'Email (optional)'],
                ].map(([label, key, type, placeholder]) => (
                  <div className="mb-3" key={key}>
                    <label className="form-label">{label}</label>
                    <input
                      type={type}
                      className="form-control"
                      placeholder={placeholder}
                      value={newUser[key]}
                      onChange={e => setNewUser(u => ({ ...u, [key]: e.target.value }))}
                      required={key !== 'email'}
                    />
                  </div>
                ))}
                <div className="mb-3">
                  <label className="form-label">Role</label>
                  <select
                    className="form-select"
                    value={newUser.role}
                    onChange={e => setNewUser(u => ({ ...u, role: e.target.value }))}
                  >
                    {ROLES.map(r => <option key={r} value={r}>{r}</option>)}
                  </select>
                </div>
              </div>
              <div className="modal-footer">
                <button type="button" className="btn btn-secondary" data-bs-dismiss="modal">Cancel</button>
                <button type="submit" className="btn btn-primary" disabled={creating}>
                  {creating ? <span className="spinner-border spinner-border-sm" /> : 'Create User'}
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
                  Edit User — <span className="text-muted fw-normal">@{editTarget?.username}</span>
                </h5>
                <button type="button" className="btn-close" data-bs-dismiss="modal" />
              </div>
              <div className="modal-body">
                {editErr && (
                  <div className="alert alert-danger py-2">{editErr}</div>
                )}
                <div className="mb-3">
                  <label className="form-label">Display Name</label>
                  <input
                    type="text"
                    className="form-control"
                    value={editForm.display_name}
                    onChange={e => setEditForm(f => ({ ...f, display_name: e.target.value }))}
                    required
                  />
                </div>
                <div className="mb-3">
                  <label className="form-label">Email</label>
                  <input
                    type="email"
                    className="form-control"
                    value={editForm.email}
                    onChange={e => setEditForm(f => ({ ...f, email: e.target.value }))}
                  />
                </div>
                <div className="mb-3">
                  <label className="form-label">
                    New Password <span className="text-muted fw-normal">(leave blank to keep current)</span>
                  </label>
                  <input
                    type="password"
                    className="form-control"
                    placeholder="Min 6 characters"
                    autoComplete="new-password"
                    value={editForm.password}
                    onChange={e => setEditForm(f => ({ ...f, password: e.target.value }))}
                  />
                </div>
              </div>
              <div className="modal-footer">
                <button type="button" className="btn btn-secondary" data-bs-dismiss="modal">Cancel</button>
                <button type="submit" className="btn btn-primary" disabled={saving}>
                  {saving ? <span className="spinner-border spinner-border-sm" /> : 'Save Changes'}
                </button>
              </div>
            </form>
          </div>
        </div>
      </div>
      {/* ── New Invite Code Modal ── */}
      <div className="modal fade" id="codeModal" tabIndex="-1" aria-labelledby="codeModalTitle">
        {/* Scrollable so the footer (Create) stays reachable on a phone when the
            keyboard or the date pickers take the height. */}
        <div className="modal-dialog modal-dialog-scrollable">
          <div className="modal-content">
            <form onSubmit={createCode} noValidate>
              <div className="modal-header">
                <h5 className="modal-title" id="codeModalTitle">New Invite Code</h5>
                <button type="button" className="btn-close" data-bs-dismiss="modal" aria-label="Close" />
              </div>
              <div className="modal-body">
                {codeErr && (
                  <div className="alert alert-danger py-2 small mb-3" role="alert" data-code-error>
                    {codeErr}
                  </div>
                )}
                <div className="mb-3">
                  <label className="form-label" htmlFor="codeModalCode">Code</label>
                  <input
                    id="codeModalCode"
                    type="text"
                    className="form-control"
                    placeholder="e.g. summer2025"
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
                    <label className="form-label">Valid From</label>
                    <input
                      type="date"
                      className="form-control"
                      value={codeForm.valid_from}
                      onChange={e => setCodeForm(f => ({ ...f, valid_from: e.target.value }))}
                      required
                    />
                  </div>
                  <div className="col-6">
                    <label className="form-label">Valid To</label>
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
                <button type="button" className="btn btn-secondary" data-bs-dismiss="modal" onClick={resetCodeForm}>Cancel</button>
                <button type="submit" className="btn btn-primary" disabled={creatingCode}>
                  {creatingCode ? <span className="spinner-border spinner-border-sm" /> : 'Create'}
                </button>
              </div>
            </form>
          </div>
        </div>
      </div>
    </>
  )
}
