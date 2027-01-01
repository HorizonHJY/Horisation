import React, { useState, useEffect, useRef } from 'react'
import { useLocation, useNavigate } from 'react-router-dom'
import { PageHead } from '../components/PageShell'
import { useAuth } from '../App'
import { useI18n, errText } from '../i18n/index.jsx'
import { summaryOf, dateOf, sortReleasesDesc } from '../lib/release.js'
import { api } from '../api'
import { ConfirmDialog } from '../components/Modal'
import { TabBar } from '../components/ModuleShell'
import { HOLIDAYS } from '../holiday/config'

// Predefined icon options for category picker. The label is a dictionary key
// so the picker reads in the active language.
const ICON_OPTIONS = [
  { value: 'fa-tag',            labelKey: 'system.icons.default' },
  { value: 'fa-tshirt',         labelKey: 'system.icons.clothing' },
  { value: 'fa-couch',          labelKey: 'system.icons.furniture' },
  { value: 'fa-utensils',       labelKey: 'system.icons.kitchen' },
  { value: 'fa-laptop',         labelKey: 'system.icons.electronics' },
  { value: 'fa-spa',            labelKey: 'system.icons.beauty' },
  { value: 'fa-book',           labelKey: 'system.icons.books' },
  { value: 'fa-box',            labelKey: 'system.icons.other' },
  { value: 'fa-home',           labelKey: 'system.icons.homeGoods' },
  { value: 'fa-baby',           labelKey: 'system.icons.babyKids' },
  { value: 'fa-dumbbell',       labelKey: 'system.icons.sports' },
  { value: 'fa-car',            labelKey: 'system.icons.automotive' },
  { value: 'fa-camera',         labelKey: 'system.icons.camera' },
  { value: 'fa-gamepad',        labelKey: 'system.icons.gaming' },
  { value: 'fa-paw',            labelKey: 'system.icons.pets' },
  { value: 'fa-tools',          labelKey: 'system.icons.tools' },
  { value: 'fa-graduation-cap', labelKey: 'system.icons.education' },
  { value: 'fa-music',          labelKey: 'system.icons.music' },
]

function IconSelect({ value, onChange, id }) {
  const { t } = useI18n()
  return (
    <select
      className="form-select form-select-sm"
      value={value}
      onChange={e => onChange(e.target.value)}
      id={id}
    >
      {ICON_OPTIONS.map(opt => (
        <option key={opt.value} value={opt.value}>
          {t(opt.labelKey)}
        </option>
      ))}
    </select>
  )
}

function Toast({ toast }) {
  if (!toast) return null
  return (
    <div className={`alert alert-${toast.type} position-fixed top-0 end-0 m-3`} style={{ zIndex: 9999 }}>
      {toast.msg}
    </div>
  )
}

export default function SystemManagement() {
  const { user } = useAuth()
  const { t } = useI18n()
  const navigate = useNavigate()
  const { hash } = useLocation()
  const [toast, setToast] = useState(null)
  const isHorizon = user?.role === 'horizon'
  // A tab with nothing in it for this role is left out. The tab lives in the address, as in Settings.
  const tabs = ['info', ...(isHorizon ? ['notices'] : []), 'config']
  const tab = tabs.find(key => '#' + key === hash) ?? 'info'

  function showToast(msg, type = 'success') {
    setToast({ msg, type })
    setTimeout(() => setToast(null), 2800)
  }

  return (
    <div className="page-shell page-shell--narrow" style={{ '--page-body-max': '900px' }}>
      <Toast toast={toast} />

      <PageHead title={t('system.heading')} />

      <TabBar name="system-tab" label={t('system.heading')} value={tab}
              onChange={key => navigate({ hash: key }, { replace: true })}
              tabs={tabs.map(key => ({ key, label: t(`system.tabs.${key}`) }))} />

      {tab === 'info' && <>
        <div className="card shadow-sm mb-4" data-testid="version-section">
          <div className="card-header py-2">
            <SystemVersionHeading />
          </div>
          <div className="card-body">
            <ReleasesSection />
          </div>
        </div>
        {/* Admin + horizon; the server gates the route. */}
        {(user?.role === 'admin' || isHorizon) && <ActivitySection />}
      </>}

      {tab === 'notices' && <>
        <PollsSection showToast={showToast} />
        <AnnouncementsSection showToast={showToast} />
      </>}

      {tab === 'config' && <>
        {isHorizon && <ThemeSection showToast={showToast} />}
        <CategoriesSection showToast={showToast} />
        <div className="card shadow-sm mt-4">
          <div className="card-header py-2">
            <span className="fw-semibold">
              <i className="fas fa-database me-2 text-success" />{t('system.db.heading')}
            </span>
          </div>
          <div className="card-body">
            <DatabaseSection />
          </div>
        </div>
      </>}
    </div>
  )
}

/** The holiday theme everyone sees from their next visit on. Horizon only, here
 *  and on the server. A holiday added to holiday/config.js shows up by itself. */
function ThemeSection({ showToast }) {
  const { siteTheme, setSiteTheme } = useAuth()
  const { t } = useI18n()
  const [busy, setBusy] = useState(false)

  async function choose(theme) {
    setBusy(true)
    const d = await api.put('/api/auth/site-theme', { theme })
    setBusy(false)
    if (d.ok) setSiteTheme(theme)
    else showToast(errText(d, t), 'danger')
  }

  return (
    <section className="card shadow-sm mb-4" data-testid="theme-section">
      <div className="card-header py-2">
        <span className="fw-semibold">
          <i className="fas fa-palette me-2 text-primary" aria-hidden="true" />
          {t('system.theme.heading')}
        </span>
      </div>
      <div className="card-body">
        <TabBar name="site-theme" label={t('system.theme.heading')} className="" disabled={busy}
                value={siteTheme} onChange={choose}
                tabs={['auto', 'none', ...HOLIDAYS.map(h => h.id)].map(key => ({ key, label: t(`system.theme.${key}`) }))} />
      </div>
    </section>
  )
}

function CategoriesSection({ showToast }) {
  const { t } = useI18n()
  const [categories, setCategories]   = useState([])
  const [loading, setLoading]         = useState(true)
  const [saving, setSaving]           = useState(null)
  const [deleting, setDeleting]       = useState(null)
  const [newRow, setNewRow]           = useState({ slug: '', label: '', label_zh: '', order: 0, active: true, icon: 'fa-tag' })
  const [addingNew, setAddingNew]     = useState(false)

  async function loadCategories() {
    setLoading(true)
    const d = await api.get('/api/market/categories/all')
    if (d.ok) setCategories(d.categories)
    setLoading(false)
  }

  useEffect(() => { loadCategories() }, [])

  function updateLocal(slug, field, value) {
    setCategories(prev => prev.map(c => c.slug === slug ? { ...c, [field]: value } : c))
  }

  async function handleSave(cat) {
    if (!(cat.label_zh || '').trim()) { showToast(t('errors.LABEL_ZH_REQUIRED'), 'warning'); return }
    setSaving(cat.slug)
    const d = await api.put(`/api/market/categories/${cat.slug}`, {
      label: cat.label, label_zh: cat.label_zh || '',
      order: Number(cat.order), active: cat.active, icon: cat.icon || 'fa-tag',
    })
    setSaving(null)
    if (d.ok) showToast(t('system.categories.saved', { name: cat.label }))
    else showToast(errText(d, t, 'system.categories.saveFailed'), 'danger')
  }

  async function handleDelete(cat) {
    if (!window.confirm(t('system.categories.confirmDelete', { name: cat.label, slug: cat.slug }))) return
    setDeleting(cat.slug)
    const d = await api.delete(`/api/market/categories/${cat.slug}`)
    setDeleting(null)
    if (d.ok) { showToast(t('system.categories.deleted', { name: cat.label })); loadCategories() }
    else showToast(errText(d, t, 'system.categories.deleteFailed'), 'danger')
  }

  async function handleAddNew() {
    const { slug, label, label_zh, order, active, icon } = newRow
    if (!slug.trim() || !label.trim() || !(label_zh || '').trim()) { showToast(t('system.categories.allRequired'), 'warning'); return }
    const d = await api.post('/api/market/categories', {
      slug: slug.trim(), label: label.trim(), label_zh: (label_zh || '').trim(),
      order: Number(order), active, icon: icon || 'fa-tag',
    })
    if (d.ok) {
      showToast(t('system.categories.created', { name: label }))
      setNewRow({ slug: '', label: '', label_zh: '', order: 0, active: true, icon: 'fa-tag' })
      setAddingNew(false)
      loadCategories()
    } else {
      showToast(errText(d, t, 'system.categories.createFailed'), 'danger')
    }
  }

  return (
    <div className="card shadow-sm">
      <div className="card-header d-flex align-items-center justify-content-between py-2">
        <span className="fw-semibold">
          <i className="fas fa-tags me-2 text-primary" />{t('system.categories.heading')}
        </span>
        <button
          className="btn btn-sm btn-primary"
          onClick={() => setAddingNew(v => !v)}
        >
          <i className={`fas ${addingNew ? 'fa-times' : 'fa-plus'} me-1`} />
          {addingNew ? t('common.cancel') : t('system.categories.add')}
        </button>
      </div>

      <div className="card-body p-0">
        {/* New row form */}
        {addingNew && (
          <div className="p-3 border-bottom bg-light">
            <div className="row g-2 align-items-end">
              <div className="col-12 col-sm-3">
                <label className="form-label small fw-medium mb-1">{t('system.categories.slug')} <span className="text-danger">*</span></label>
                <input
                  className="form-control form-control-sm font-monospace"
                  placeholder={t('system.categories.slugPlaceholder')}
                  value={newRow.slug}
                  onChange={e => setNewRow(r => ({ ...r, slug: e.target.value.toLowerCase().replace(/\s/g, '_') }))}
                />
              </div>
              <div className="col-12 col-sm-2">
                <label className="form-label small fw-medium mb-1">{t('system.categories.labelEn')} <span className="text-danger">*</span></label>
                <input
                  className="form-control form-control-sm"
                  placeholder={t('system.categories.labelEnPlaceholder')}
                  value={newRow.label}
                  onChange={e => setNewRow(r => ({ ...r, label: e.target.value }))}
                />
              </div>
              <div className="col-12 col-sm-2">
                <label className="form-label small fw-medium mb-1">{t('system.categories.labelZh')} <span className="text-muted">({t('common.optional')})</span></label>
                <input
                  className="form-control form-control-sm"
                  placeholder={t('system.categories.labelZhPlaceholder')}
                  value={newRow.label_zh}
                  onChange={e => setNewRow(r => ({ ...r, label_zh: e.target.value }))}
                />
              </div>
              <div className="col-12 col-sm-3">
                <label className="form-label small fw-medium mb-1">{t('system.categories.icon')}</label>
                <div className="d-flex align-items-center gap-2">
                  <i className={`fas ${newRow.icon || 'fa-tag'} text-muted`} style={{ width: 16, textAlign: 'center' }} />
                  <div className="flex-grow-1">
                    <IconSelect
                      value={newRow.icon || 'fa-tag'}
                      onChange={v => setNewRow(r => ({ ...r, icon: v }))}
                      id="new-icon"
                    />
                  </div>
                </div>
              </div>
              <div className="col-4 col-sm-1">
                <label className="form-label small fw-medium mb-1">{t('system.categories.order')}</label>
                <input
                  type="number" className="form-control form-control-sm"
                  value={newRow.order}
                  onChange={e => setNewRow(r => ({ ...r, order: e.target.value }))}
                />
              </div>
              <div className="col-4 col-sm-1 d-flex align-items-center pt-3">
                <div className="form-check form-switch mb-0">
                  <input
                    className="form-check-input" type="checkbox"
                    checked={newRow.active}
                    onChange={e => setNewRow(r => ({ ...r, active: e.target.checked }))}
                    id="new-active"
                  />
                  <label className="form-check-label small" htmlFor="new-active">{t('system.categories.active')}</label>
                </div>
              </div>
              <div className="col-4 col-sm-1">
                <button className="btn btn-sm btn-success w-100" onClick={handleAddNew}>
                  <i className="fas fa-check me-1" />{t('common.save')}
                </button>
              </div>
            </div>
          </div>
        )}

        {loading ? (
          <div className="text-center py-5 text-muted">{t('common.loading')}</div>
        ) : (
          <div className="table-responsive">
            <table className="table table-hover mb-0" style={{ fontSize: '.85rem' }}>
              <thead className="table-light">
                <tr>
                  <th style={{ width: 36 }}></th>
                  <th style={{ width: 120 }}>{t('system.categories.slug')}</th>
                  <th style={{ minWidth: 110 }}>{t('system.categories.labelEn')}</th>
                  <th style={{ minWidth: 100 }}>{t('system.categories.labelZh')}</th>
                  <th style={{ minWidth: 160 }}>{t('system.categories.icon')}</th>
                  <th style={{ width: 72 }}>{t('system.categories.order')}</th>
                  <th style={{ width: 72 }}>{t('system.categories.active')}</th>
                  <th style={{ width: 96 }}></th>
                </tr>
              </thead>
              <tbody>
                {categories.map(cat => (
                  <tr key={cat.slug} style={{ opacity: cat.active ? 1 : 0.5 }}>
                    <td className="text-center align-middle text-muted">
                      <i className={`fas ${cat.icon || 'fa-tag'}`} />
                    </td>
                    <td className="align-middle">
                      <code style={{ fontSize: '.78rem' }}>{cat.slug}</code>
                    </td>
                    <td className="align-middle">
                      <input
                        className="form-control form-control-sm"
                        aria-label={t('system.categories.labelEnFor', { slug: cat.slug })}
                        value={cat.label}
                        onChange={e => updateLocal(cat.slug, 'label', e.target.value)}
                      />
                    </td>
                    <td className="align-middle">
                      <input
                        className="form-control form-control-sm"
                        aria-label={t('system.categories.labelZhFor', { slug: cat.slug })}
                        placeholder="—"
                        value={cat.label_zh || ''}
                        onChange={e => updateLocal(cat.slug, 'label_zh', e.target.value)}
                      />
                    </td>
                    <td className="align-middle">
                      <IconSelect
                        value={cat.icon || 'fa-tag'}
                        onChange={v => updateLocal(cat.slug, 'icon', v)}
                        id={`icon-${cat.slug}`}
                      />
                    </td>
                    <td className="align-middle">
                      <input
                        type="number"
                        className="form-control form-control-sm"
                        value={cat.order}
                        onChange={e => updateLocal(cat.slug, 'order', e.target.value)}
                        style={{ width: 56 }}
                      />
                    </td>
                    <td className="align-middle">
                      <div className="form-check form-switch mb-0">
                        <input
                          className="form-check-input" type="checkbox"
                          checked={cat.active}
                          onChange={e => updateLocal(cat.slug, 'active', e.target.checked)}
                          id={`active-${cat.slug}`}
                        />
                        <label className="form-check-label" htmlFor={`active-${cat.slug}`} />
                      </div>
                    </td>
                    <td className="align-middle">
                      <div className="d-flex gap-1">
                        <button
                          className="btn btn-xs btn-primary"
                          style={{ fontSize: '.72rem', padding: '2px 8px' }}
                          disabled={saving === cat.slug}
                          onClick={() => handleSave(cat)}
                        >
                          {saving === cat.slug
                            ? <span className="spinner-border spinner-border-sm" />
                            : <><i className="fas fa-save me-1" />{t('common.save')}</>
                          }
                        </button>
                        <button
                          className="btn btn-xs btn-outline-danger"
                          style={{ fontSize: '.72rem', padding: '2px 8px' }}
                          disabled={deleting === cat.slug}
                          onClick={() => handleDelete(cat)}
                        >
                          {deleting === cat.slug
                            ? <span className="spinner-border spinner-border-sm" />
                            : <i className="fas fa-trash" />
                          }
                        </button>
                      </div>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>

      <div className="card-footer text-muted small">
        <i className="fas fa-info-circle me-1" />
        {t('system.categories.footer')}
      </div>
    </div>
  )
}

function SystemVersionHeading() {
  const { t } = useI18n()
  return (
    <span className="fw-semibold">
      <i className="fas fa-code-branch me-2 text-primary" />
      <span>{t('system.version.heading')}</span>
    </span>
  )
}

function ReleasesSection() {
  const { lang, t } = useI18n()
  const [current, setCurrent]   = useState(null)
  const [history, setHistory]   = useState([])
  const [loading, setLoading]   = useState(true)
  const [error, setError]       = useState(null)
  const [open, setOpen]         = useState(false)

  useEffect(() => {
    let cancelled = false
    async function load() {
      setLoading(true); setError(null)
      try {
        const [cur, hist] = await Promise.all([
          api.get('/api/version'),
          api.get('/api/version/history?limit=50'),
        ])
        if (cancelled) return
        if (cur?.ok) setCurrent(cur.release)
        if (hist?.ok) setHistory(sortReleasesDesc(hist.releases || []))
        if (!cur?.ok || !hist?.ok) setError(hist?.error || cur?.error || t('system.version.loadError'))
      } catch (e) {
        if (!cancelled) setError(t('system.version.loadError'))
      }
      if (!cancelled) setLoading(false)
    }
    load()
    return () => { cancelled = true }
  }, [])

  if (loading) {
    return (
      <div className="text-muted small" data-testid="version-loading">
        <span className="spinner-border spinner-border-sm me-1" />
        {t('system.version.loading')}
      </div>
    )
  }
  if (error) {
    return (
      <div className="text-muted small" data-testid="version-error">
        <i className="fas fa-exclamation-triangle text-warning me-1" />
        {error}
      </div>
    )
  }

  return (
    <>
      <div className="mb-3" data-testid="version-current">
        <div className="small text-muted mb-1">
          {t('system.version.current')}
        </div>
        {current ? (
          <div className="d-flex flex-wrap align-items-baseline gap-2">
            <span className="fs-5 fw-bold" data-testid="version-current-value">
              v{current.version}
            </span>
            <span className="small text-muted">
              {dateOf(current.released_at)}
            </span>
            {current.git_sha ? (
              <code className="small text-muted">#{current.git_sha}</code>
            ) : null}
          </div>
        ) : (
          <div className="text-muted small">—</div>
        )}
        {current && summaryOf(current, lang) ? (
          <div className="mt-1 small">{summaryOf(current, lang)}</div>
        ) : null}
      </div>

      <button
        type="button"
        className="btn btn-link p-0 text-decoration-none d-flex align-items-center justify-content-between w-100 small text-muted mb-2"
        aria-expanded={open}
        aria-controls="version-history"
        onClick={() => setOpen(v => !v)}
      >
        <span>
          {t('system.version.history')}
          {history.length > 0 ? <span className="ms-1">({history.length})</span> : null}
        </span>
        <i className={`fas ${open ? 'fa-chevron-up' : 'fa-chevron-down'} ms-2`} aria-hidden="true" />
      </button>
      {!open ? null : (
        <div id="version-history">
          {history.length === 0 ? (
            <div className="text-muted small" data-testid="version-empty">
              {t('system.version.empty')}
            </div>
          ) : (
            <ul className="list-unstyled mb-0" data-testid="version-history">
              {history.map(r => (
                <li key={r.version} className="py-2 border-top">
                  <div className="d-flex flex-wrap align-items-baseline gap-2">
                    <span className="fw-semibold font-monospace">v{r.version}</span>
                    <span className="small text-muted">{dateOf(r.released_at)}</span>
                    {r.git_sha ? (
                      <code className="small text-muted">#{r.git_sha}</code>
                    ) : null}
                  </div>
                  {summaryOf(r, lang) ? (
                    <div className="small mt-1">{summaryOf(r, lang)}</div>
                  ) : null}
                </li>
              ))}
            </ul>
          )}
        </div>
      )}
    </>
  )
}

/** Duration choices offered when creating a poll, in hours (server: 1–720). */
const POLL_DURATIONS = [1, 6, 12, 24, 72, 168, 336]

/** Fixed options per poll (server: 2–6); the form opens with three. */
const POLL_OPTIONS_MIN = 2
const POLL_OPTIONS_MAX = 6
const EMPTY_POLL = { question: '', options: ['', '', ''], multiple: false, hours: 168 }

/** Feature voting admin: create the one active poll, close it, delete any,
 *  read every poll with counts. Horizon only — the parent gates the render
 *  and the server gates the routes. */
function AnnouncementsSection({ showToast }) {
  const { t, lang, fmt } = useI18n()
  const [rows, setRows] = useState([])
  const [error, setError] = useState('')
  const [form, setForm] = useState(null)
  const [busy, setBusy] = useState(false)
  const [deleting, setDeleting] = useState(null)
  const text = row => row[`title_${lang}`] || row[`title_${lang === 'zh' ? 'en' : 'zh'}`]
  async function load() {
    const data = await api.get('/api/admin/announcements')
    if (data.ok) { setRows(data.announcements || []); setError('') }
    else setError(errText(data, t))
  }
  useEffect(() => { load() }, [])
  const edit = row => setForm(row ? { ...row, hours: 'keep', link: row.link || '' } : {
    title_zh: '', title_en: '', body_zh: '', body_en: '', tone: 'info', link: '', hours: '',
  })
  const setField = (key, value) => setForm(current => ({ ...current, [key]: value }))
  async function save(event) {
    event.preventDefault()
    if (busy) return
    setBusy(true)
    const payload = Object.fromEntries(['title_zh', 'title_en', 'body_zh', 'body_en', 'tone', 'link'].map(key => [key, form[key]]))
    if (form.hours !== 'keep') payload.duration_hours = form.hours === '' ? null : Number(form.hours)
    const data = form.id
      ? await api.put(`/api/admin/announcements/${form.id}`, payload)
      : await api.post('/api/admin/announcements', payload)
    setBusy(false)
    if (data.ok) { setForm(null); showToast(t('system.announcements.saved')); load() }
    else showToast(errText(data, t), 'danger')
  }
  async function act(row, action) {
    if (busy) return
    setBusy(true)
    const data = action === 'delete'
      ? await api.delete(`/api/admin/announcements/${row.id}`)
      : await api.post(`/api/admin/announcements/${row.id}/archive`)
    setBusy(false)
    if (data.ok) {
      setDeleting(null)
      if (form?.id === row.id) setForm(null)
      showToast(t(`system.announcements.${action === 'delete' ? 'deleted' : 'archivedToast'}`))
      load()
    } else showToast(errText(data, t), 'danger')
  }
  const state = row => row.status === 'archived' ? 'archived' : row.visible ? 'visible'
    : Date.parse(row.starts_at) > Date.now() ? 'scheduled' : 'expired'
  return <section className="card shadow-sm mb-4" data-testid="announcements-section">
    <div className="card-header d-flex justify-content-between align-items-center gap-2">
      <h5 className="mb-0">{t('system.announcements.heading')}</h5>
      <button type="button" className="btn btn-sm btn-primary" disabled={busy} onClick={() => form ? setForm(null) : edit()}>
        {form ? t('common.cancel') : t('system.announcements.create')}
      </button>
    </div>
    {form && <form className="card-body border-bottom" onSubmit={save} data-testid="announcement-form">
      <div className="row g-3">
        {['title_zh', 'title_en', 'body_zh', 'body_en'].map(key => <div className="col-12 col-sm-6" key={key}>
          <label className="form-label" htmlFor={`ann-${key}`}>{t(`system.announcements.${key}`)}</label>
          {key.startsWith('body')
            ? <textarea id={`ann-${key}`} className="form-control" rows={3} maxLength={1000} value={form[key]} onChange={e => setField(key, e.target.value)} />
            : <input id={`ann-${key}`} className="form-control" maxLength={120} value={form[key]} onChange={e => setField(key, e.target.value)} />}
        </div>)}
        <div className="col-12 col-sm-6">
          <fieldset><legend className="form-label fs-6">{t('system.announcements.tone')}</legend>
            {['info', 'warning'].map(tone => <label key={tone} className="me-3">
              <input className="form-check-input me-1" type="radio" name="announcement-tone" value={tone} checked={form.tone === tone} onChange={() => setField('tone', tone)} />
              {t(`system.announcements.${tone}`)}
            </label>)}
          </fieldset>
        </div>
        <div className="col-12 col-sm-6">
          <label className="form-label" htmlFor="ann-duration">{t('system.announcements.duration')}</label>
          <select id="ann-duration" className="form-select" value={form.hours} onChange={e => setField('hours', e.target.value)}>
            {form.id && <option value="keep">{t('system.announcements.keepDuration')}</option>}
            <option value="">{t('system.announcements.noEnd')}</option>
            {[...POLL_DURATIONS, 720].map(h => <option key={h} value={h}>{h % 24 === 0
              ? t('system.polls.days', { n: h / 24, count: h / 24 })
              : t('system.polls.hours', { n: h, count: h })}</option>)}
          </select>
        </div>
        <div className="col-12">
          <label className="form-label" htmlFor="ann-link">{t('system.announcements.link')}</label>
          <input id="ann-link" className="form-control" maxLength={200} value={form.link} onChange={e => setField('link', e.target.value)} />
        </div>
        <div className="col-12 d-flex justify-content-end">
          <button className="btn btn-primary" type="submit" disabled={busy || !(form.title_zh.trim() || form.title_en.trim()) || !(form.body_zh.trim() || form.body_en.trim())}>
            {form.id ? t('common.save') : t('system.announcements.publish')}
          </button>
        </div>
      </div>
    </form>}
    <div className="card-body">
      {error && <p role="alert">{error}</p>}
      {!error && !rows.length && <p className="text-muted mb-0">{t('system.announcements.empty')}</p>}
      {rows.map(row => <div key={row.id} className="border-bottom py-3" data-announcement-id={row.id}>
        <div className="d-flex flex-wrap align-items-start justify-content-between gap-2">
          <div className="min-w-0" style={{ flex: '1 1 240px' }}>
            <span className={`badge ${row.visible ? 'bg-success' : 'bg-secondary'}`}>{t(`system.announcements.${state(row)}`)}</span>
            <div className="fw-semibold ann-text mt-1">{text(row)}</div>
            <div className="small text-muted">{fmt.datetime(row.created_at)}{row.ends_at ? ` · ${fmt.datetime(row.ends_at)}` : ''}</div>
          </div>
          <div className="d-flex flex-wrap gap-1">
            <button type="button" className="btn btn-sm btn-outline-primary" disabled={busy} onClick={() => edit(row)}>{t('common.edit')}</button>
            {row.status !== 'archived' && <button type="button" className="btn btn-sm btn-outline-secondary" disabled={busy} onClick={() => act(row, 'archive')}>{t('system.announcements.archive')}</button>}
            <button type="button" className="btn btn-sm btn-outline-danger" disabled={busy} onClick={() => setDeleting(row)}>{t('common.delete')}</button>
          </div>
        </div>
      </div>)}
    </div>
    <div className="card-footer small text-muted">{t('system.announcements.editHint')}</div>
    {deleting && <ConfirmDialog title={t('system.announcements.deleteTitle')} itemName={text(deleting)}
      message={t('system.announcements.deleteMessage')} busy={busy} onConfirm={() => act(deleting, 'delete')} onClose={() => setDeleting(null)} />}
  </section>
}

function PollsSection({ showToast }) {
  const { t, fmt } = useI18n()
  const [polls, setPolls]       = useState(null)      // null = loading
  const [error, setError]       = useState(null)
  const [creating, setCreating] = useState(false)
  const [form, setForm]         = useState(EMPTY_POLL)
  const [busy, setBusy]         = useState(null)      // 'create' | poll id
  const [confirmId, setConfirmId] = useState(null)

  async function load() {
    setError(null)
    const d = await api.get('/api/admin/polls')
    if (d.ok) setPolls(d.polls || [])
    else { setPolls([]); setError(errText(d, t, 'system.polls.loadError')) }
  }
  useEffect(() => { load() }, [])

  const hasActive = (polls || []).some(p => p.status === 'active')
  const canSubmit = form.question.trim() && form.options.every(o => o.trim())

  async function create(e) {
    e.preventDefault()
    if (busy || !canSubmit) return
    setBusy('create')
    const d = await api.post('/api/admin/polls', {
      question: form.question.trim(),
      options: form.options.map(o => o.trim()),
      multiple: form.multiple,
      duration_hours: Number(form.hours),
    })
    setBusy(null)
    if (d.ok) {
      showToast(t('system.polls.created'))
      setForm(EMPTY_POLL)
      setCreating(false)
      load()
    } else {
      showToast(errText(d, t), 'danger')
    }
  }

  async function close(id) {
    if (busy) return
    setBusy(id)
    const d = await api.post(`/api/admin/polls/${id}/close`)
    setBusy(null)
    if (d.ok) { showToast(t('system.polls.closedToast')); load() }
    else showToast(errText(d, t), 'danger')
  }

  async function remove() {
    const id = confirmId
    if (!id || busy) return
    setBusy(id)
    const d = await api.delete(`/api/admin/polls/${id}`)
    setBusy(null)
    setConfirmId(null)
    if (d.ok) { showToast(t('system.polls.deleted')); load() }
    else showToast(errText(d, t), 'danger')
  }

  return (
    <div className="card shadow-sm mb-4" data-testid="polls-section">
      <div className="card-header d-flex align-items-center justify-content-between py-2">
        <span className="fw-semibold">
          <i className="fas fa-check-to-slot me-2 text-primary" aria-hidden="true" />
          {t('system.polls.heading')}
        </span>
        <button
          type="button"
          className="btn btn-sm btn-primary"
          disabled={!creating && hasActive}
          title={!creating && hasActive ? t('system.polls.activeBlocked') : undefined}
          onClick={() => setCreating(v => !v)}
        >
          <i className={`fas ${creating ? 'fa-times' : 'fa-plus'} me-1`} aria-hidden="true" />
          {creating ? t('system.polls.cancel') : t('system.polls.newPoll')}
        </button>
      </div>

      {creating && (
        <form className="p-3 border-bottom bg-light" onSubmit={create}>
          <div className="row g-2">
            <div className="col-12">
              <label className="form-label small fw-medium mb-1" htmlFor="poll-q">
                {t('system.polls.question')} <span className="text-danger">*</span>
              </label>
              <input
                id="poll-q"
                className="form-control form-control-sm"
                maxLength={200}
                placeholder={t('system.polls.questionPlaceholder')}
                value={form.question}
                onChange={e => setForm(f => ({ ...f, question: e.target.value }))}
              />
            </div>
            <fieldset className="col-12">
              <legend className="form-label small fw-medium mb-1">{t('system.polls.mode')}</legend>
              <div className="d-flex flex-wrap column-gap-4">
                {[false, true].map(m => (
                  <div className="form-check" key={String(m)}>
                    <input
                      type="radio"
                      className="form-check-input"
                      name="poll-mode"
                      id={`poll-mode-${m ? 'multi' : 'single'}`}
                      checked={form.multiple === m}
                      onChange={() => setForm(f => ({ ...f, multiple: m }))}
                    />
                    <label className="form-check-label small" htmlFor={`poll-mode-${m ? 'multi' : 'single'}`}>
                      {t(m ? 'system.polls.modeMulti' : 'system.polls.modeSingle')}
                    </label>
                  </div>
                ))}
              </div>
            </fieldset>
            {form.options.map((o, i) => (
              <div className="col-12 col-sm-6 col-lg-4" key={i}>
                <label className="form-label small fw-medium mb-1" htmlFor={`poll-o${i}`}>
                  {t('system.polls.option', { n: i + 1 })} <span className="text-danger">*</span>
                </label>
                <div className="d-flex gap-1">
                  <input
                    id={`poll-o${i}`}
                    className="form-control form-control-sm"
                    maxLength={120}
                    placeholder={t('system.polls.optionPlaceholder')}
                    value={o}
                    onChange={e => setForm(f => {
                      const options = [...f.options]; options[i] = e.target.value
                      return { ...f, options }
                    })}
                  />
                  {form.options.length > POLL_OPTIONS_MIN && (
                    <button
                      type="button"
                      className="btn btn-sm btn-outline-secondary flex-shrink-0"
                      aria-label={t('system.polls.removeOption', { n: i + 1 })}
                      title={t('system.polls.removeOption', { n: i + 1 })}
                      onClick={() => setForm(f => ({ ...f, options: f.options.filter((_, j) => j !== i) }))}
                    >
                      <i className="fas fa-times" aria-hidden="true" />
                    </button>
                  )}
                </div>
              </div>
            ))}
            <div className="col-12 d-flex flex-wrap align-items-center gap-2">
              <button
                type="button"
                className="btn btn-sm btn-outline-secondary"
                disabled={form.options.length >= POLL_OPTIONS_MAX}
                onClick={() => setForm(f => ({ ...f, options: [...f.options, ''] }))}
              >
                <i className="fas fa-plus me-1" aria-hidden="true" />
                {t('system.polls.addOption')}
              </button>
              <span className="small text-muted">
                {t('system.polls.optionsHint', { min: POLL_OPTIONS_MIN, max: POLL_OPTIONS_MAX })}
              </span>
            </div>
            <div className="col-12 col-sm-4">
              <label className="form-label small fw-medium mb-1" htmlFor="poll-dur">
                {t('system.polls.duration')}
              </label>
              <select
                id="poll-dur"
                className="form-select form-select-sm"
                value={form.hours}
                onChange={e => setForm(f => ({ ...f, hours: Number(e.target.value) }))}
              >
                {POLL_DURATIONS.map(h => (
                  <option key={h} value={h}>
                    {h % 24 === 0
                      ? t('system.polls.days', { n: h / 24, count: h / 24 })
                      : t('system.polls.hours', { n: h, count: h })}
                  </option>
                ))}
              </select>
            </div>
            <div className="col-12 col-sm-8 d-flex justify-content-end align-items-end">
              <button type="submit" className="btn btn-sm btn-success" disabled={!canSubmit || busy === 'create'}>
                <i className="fas fa-check me-1" aria-hidden="true" />
                {busy === 'create' ? t('system.polls.creating') : t('system.polls.create')}
              </button>
            </div>
          </div>
        </form>
      )}

      <div className="card-body p-0">
        {polls === null ? (
          <div className="text-muted small p-3">
            <span className="spinner-border spinner-border-sm me-1" />
            {t('system.polls.loading')}
          </div>
        ) : error ? (
          <div className="text-muted small p-3">
            <i className="fas fa-exclamation-triangle text-warning me-1" aria-hidden="true" />
            {error}
          </div>
        ) : polls.length === 0 ? (
          <div className="text-muted small p-3">{t('system.polls.empty')}</div>
        ) : (
          <ul className="list-unstyled mb-0">
            {polls.map(p => (
              <li key={p.id} className="p-3 border-bottom">
                <div className="d-flex flex-wrap align-items-start justify-content-between gap-2">
                  <div className="min-w-0" style={{ flex: '1 1 240px' }}>
                    <div className="d-flex flex-wrap align-items-center gap-2 mb-1">
                      <span className={`badge ${p.status === 'active' ? 'bg-success' : 'bg-secondary'}`}>
                        {p.status === 'active' ? t('system.polls.active') : t('system.polls.closed')}
                      </span>
                      <span className="badge text-muted border">
                        {t(p.multiple ? 'system.polls.modeMulti' : 'system.polls.modeSingle')}
                      </span>
                      <span className="small text-muted">
                        {t(p.multiple ? 'system.polls.totalVoters' : 'system.polls.totalVotes', { count: p.total_votes })}
                      </span>
                    </div>
                    <div className="fw-semibold" style={{ overflowWrap: 'anywhere' }}>{p.question}</div>
                    <div className="small text-muted">
                      {t('system.polls.createdAt', { date: fmt.datetime(p.created_at) })}
                      {p.closed_at
                        ? ` · ${t('system.polls.closedAt', { date: fmt.datetime(p.closed_at) })}`
                        : p.ends_at ? ` · ${t('system.polls.endsAt', { date: fmt.datetime(p.ends_at) })}` : ''}
                    </div>
                  </div>
                  <div className="d-flex gap-1 flex-shrink-0">
                    {p.status === 'active' && (
                      <button
                        type="button"
                        className="btn btn-sm btn-outline-secondary"
                        disabled={busy === p.id}
                        onClick={() => close(p.id)}
                      >
                        {busy === p.id ? t('system.polls.closing') : t('system.polls.close')}
                      </button>
                    )}
                    <button
                      type="button"
                      className="btn btn-sm btn-outline-danger"
                      disabled={busy === p.id}
                      onClick={() => setConfirmId(p.id)}
                    >
                      <i className="fas fa-trash me-1" aria-hidden="true" />
                      {t('system.polls.delete')}
                    </button>
                  </div>
                </div>
                <ul className="list-unstyled mb-0 mt-2 small">
                  {p.options.map(o => (
                    <li key={o.id} className="d-flex justify-content-between gap-2 py-1">
                      <span className="min-w-0" style={{ overflowWrap: 'anywhere' }}>
                        {o.text}
                        {o.is_custom && (
                          <span className="badge bg-light text-muted border ms-2">{t('system.polls.custom')}</span>
                        )}
                      </span>
                      <span className="text-muted flex-shrink-0">{t('system.polls.totalVotes', { count: o.votes })}</span>
                    </li>
                  ))}
                </ul>
              </li>
            ))}
          </ul>
        )}
      </div>

      <div className="card-footer text-muted small">
        <i className="fas fa-info-circle me-1" aria-hidden="true" />
        {t('system.polls.footer')}
      </div>

      {confirmId && (
        <ConfirmDialog
          title={t('system.polls.deleteTitle')}
          message={t('system.polls.deleteMessage')}
          confirmLabel={t('system.polls.delete')}
          busy={busy === confirmId}
          onConfirm={remove}
          onClose={() => setConfirmId(null)}
        />
      )}
    </div>
  )
}

/** Someone seen within this many ms counts as online now. */
const ONLINE_WINDOW_MS = 5 * 60 * 1000

/** Who has been around and whether the daily card gets turned: the recent
 *  people by last authenticated request, today's draws vs turns and the
 *  7-day turn rate, all from GET /api/admin/activity. The only place
 *  `last_seen_at` is ever shown; the parent gates the render by role and the
 *  server gates the route with admin_required. */
function ActivitySection() {
  const { t, fmt } = useI18n()
  const [data, setData]       = useState(null)      // null = loading
  const [error, setError]     = useState(null)
  const [busy, setBusy]       = useState(false)

  async function load() {
    setBusy(true); setError(null)
    const d = await api.get('/api/admin/activity?limit=10&days=7')
    if (d.ok) setData(d)
    else { setData(d => d || {}); setError(errText(d, t, 'system.activity.loadError')) }
    setBusy(false)
  }
  useEffect(() => { load() }, [])

  const now = Date.now()
  const rate = data?.reveal_rate
  const rateText = rate && rate.rate != null ? `${fmt.number(Math.round(rate.rate * 100))}%` : '—'

  return (
    <div className="card shadow-sm mb-4" data-testid="activity-section">
      <div className="card-header d-flex align-items-center justify-content-between py-2">
        <span className="fw-semibold">
          <i className="fas fa-chart-line me-2 text-primary" aria-hidden="true" />
          {t('system.activity.heading')}
        </span>
        <button
          type="button"
          className="btn btn-sm btn-outline-secondary"
          disabled={busy}
          onClick={load}
          aria-label={t('system.activity.refresh')}
        >
          <i className={`fas fa-sync-alt${busy ? ' fa-spin' : ''}`} aria-hidden="true" />
        </button>
      </div>

      <div className="card-body">
        {data === null ? (
          <div className="text-muted small" data-testid="activity-loading">
            <span className="spinner-border spinner-border-sm me-1" />
            {t('system.activity.loading')}
          </div>
        ) : error ? (
          <div className="text-muted small" data-testid="activity-error">
            <i className="fas fa-exclamation-triangle text-warning me-1" aria-hidden="true" />
            {error}
          </div>
        ) : (
          <>
            {/* Each stat is a column with the label pushed up and the number
                at the bottom, so a label that wraps at 390 (the rate one does)
                does not drop its number below the other two. */}
            <div className="row g-2 mb-1" data-testid="activity-stats">
              <div className="col-4 d-flex flex-column justify-content-end">
                <div className="small text-muted">{t('system.activity.todayDraws')}</div>
                <div className="fs-5 fw-bold" data-testid="activity-stat-draws">{fmt.number(data.today?.draws ?? 0)}</div>
              </div>
              <div className="col-4 d-flex flex-column justify-content-end">
                <div className="small text-muted">{t('system.activity.todayReveals')}</div>
                <div className="fs-5 fw-bold" data-testid="activity-stat-reveals">{fmt.number(data.today?.reveals ?? 0)}</div>
              </div>
              <div className="col-4 d-flex flex-column justify-content-end">
                <div className="small text-muted">{t('system.activity.revealRate', { days: rate?.days ?? 7 })}</div>
                <div className="fs-5 fw-bold" data-testid="activity-stat-rate">{rateText}</div>
              </div>
            </div>
            <div className="small text-muted mb-3">
              {rate && rate.draws > 0
                ? t('system.activity.revealRateDetail', { reveals: rate.reveals, draws: rate.draws })
                : t('system.activity.noDraws')}
            </div>

            <div className="small text-muted mb-1">{t('system.activity.recent')}</div>
            {!data.online || data.online.length === 0 ? (
              <div className="text-muted small" data-testid="activity-empty">{t('system.activity.recentEmpty')}</div>
            ) : (
              <ul className="list-unstyled mb-0" data-testid="activity-online">
                {data.online.map(u => {
                  const seen = Date.parse(u.last_seen_at)
                  const isNow = Number.isFinite(seen) && now - seen < ONLINE_WINDOW_MS
                  return (
                    <li key={u.username} className="d-flex align-items-center gap-2 py-1 border-top small">
                      <span
                        aria-hidden="true"
                        style={{
                          width: 8, height: 8, borderRadius: '50%', flex: '0 0 auto',
                          background: isNow ? 'var(--bs-success, #198754)' : 'var(--border-soft, #ccc)',
                        }}
                      />
                      <span className="fw-semibold text-truncate" style={{ minWidth: 0 }}>{u.display_name}</span>
                      <span className="text-muted text-truncate" style={{ minWidth: 0 }}>@{u.username}</span>
                      <span className="ms-auto text-muted text-nowrap" title={fmt.datetime(u.last_seen_at)}>
                        {isNow ? t('system.activity.onlineNow')
                          : Number.isFinite(seen) ? fmt.relative(seen - now) : fmt.datetime(u.last_seen_at)}
                      </span>
                    </li>
                  )
                })}
              </ul>
            )}
          </>
        )}
      </div>

      <div className="card-footer text-muted small">
        <i className="fas fa-info-circle me-1" aria-hidden="true" />
        {t('system.activity.footer')}
      </div>
    </div>
  )
}

// The hidden download frame needs an accessible name; it is a technical
// identifier, not copy, so it stays out of the dictionary.
const DL_FRAME_TITLE = 'db-download'

function DatabaseSection() {
  const { user } = useAuth()
  const { t } = useI18n()
  const iframeRef = useRef(null)
  const [downloading, setDownloading] = useState(false)
  const [dbInfo, setDbInfo] = useState(null)
  const [infoLoading, setInfoLoading] = useState(true)
  const [dbError, setDbError] = useState(null)

  // A full database dump is horizon-only, so the button is hidden from an
  // ordinary admin. The backend check in /api/auth/download-db is the real gate.
  const isHorizon = user?.role === 'horizon'

  useEffect(() => {
    loadDbInfo()
  }, [])

  async function loadDbInfo() {
    setInfoLoading(true)
    setDbError(null)
    try {
      const d = await api.get('/api/auth/db-info')
      if (d.ok) {
        setDbInfo(d)
      } else {
        setDbError(errText(d, t, 'system.db.infoFailed'))
      }
    } catch (e) {
      setDbError(t('common.networkRetry'))
    }
    setInfoLoading(false)
  }

  function formatSize(bytes) {
    if (!bytes && bytes !== 0) return '—'
    if (bytes < 1024) return bytes + ' B'
    if (bytes < 1024 * 1024) return (bytes / 1024).toFixed(1) + ' KB'
    return (bytes / 1024 / 1024).toFixed(2) + ' MB'
  }

  function handleDownload() {
    if (!isHorizon) return
    setDownloading(true)

    // Use an iframe trick to trigger the file download without leaving the page
    const iframe = iframeRef.current
    if (iframe) {
      iframe.src = '/api/auth/download-db'
    }

    setTimeout(() => setDownloading(false), 3000)
  }

  return (
    <>
      {/* Hidden iframe for download trigger */}
      <iframe ref={iframeRef} style={{ display: 'none' }} title={DL_FRAME_TITLE} />

      <div className="row g-3 align-items-end">
        <div className="col-12 col-md-7">
          <p className="mb-1">
            <i className="fas fa-info-circle me-1 text-muted" />
            {t('system.db.intro')}
          </p>

          {infoLoading ? (
            <div className="text-muted small">
              <span className="spinner-border spinner-border-sm me-1" />
              {t('system.db.loading')}
            </div>
          ) : dbError ? (
            <div className="text-muted small">
              <i className="fas fa-exclamation-triangle text-warning me-1" />
              {dbError}
            </div>
          ) : dbInfo ? (
            <div className="d-flex gap-3 small text-muted flex-wrap">
              {dbInfo.files?.length > 0 ? (
                dbInfo.files.map((f, i) => (
                  <span key={i}>
                    <i className="fas fa-file-code me-1" />
                    {f.name} ({formatSize(f.size)})
                  </span>
                ))
              ) : (
                <span>{t('system.db.noFiles')}</span>
              )}
            </div>
          ) : null}
        </div>

        <div className="col-12 col-md-5 text-md-end">
          {!isHorizon ? (
            <span className="small text-muted">
              <i className="fas fa-lock me-1" aria-hidden="true" />
              {t('system.db.restricted')}
            </span>
          ) : (
          <button
            className="btn btn-success"
            disabled={downloading}
            onClick={handleDownload}
          >
            {downloading ? (
              <>
                <span className="spinner-border spinner-border-sm me-1" />
                {t('system.db.downloading')}
              </>
            ) : (
              <>
                <i className="fas fa-download me-1" />
                {t('system.db.download')}
              </>
            )}
          </button>
          )}
        </div>
      </div>
    </>
  )
}
