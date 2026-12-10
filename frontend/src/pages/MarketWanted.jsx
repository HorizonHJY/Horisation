import React, { useState, useEffect, useCallback, useMemo } from 'react'
import { Link, useNavigate } from 'react-router-dom'
import { api } from '../api'
import { useLoading } from '../components/LoadingOverlay'
import { ConfirmDialog } from '../components/Modal'
import FilterSheet, { FilterTrigger, FilterChips } from '../components/FilterSheet'
import { useI18n, errText } from '../i18n'
import { WANTED_CONDITION_CODES, enumLabel, categoryName } from '../lib/marketEnums'
import { wantedBrowseSchema, wantedMatches } from '../lib/marketFilters'
import { emptyValue, countActive } from '../lib/filterState'

/**
 * Market → Wanted sub-panel.
 *
 * The reverse of a listing: the buyer posts what they're looking for, sellers
 * see it in the Wanted feed and DM the buyer directly (via Friends). When the
 * buyer finds what they wanted, they mark it fulfilled and it drops out of the
 * open feed. Three sub-tabs: Browse / My Wanted / Post.
 *
 * Reach Out opens the Friends DM thread with the buyer — no trade_intent is
 * created (wanted posts don't reserve anything).
 *
 * Browse filters (category, wanted condition) use the shared FilterSheet:
 * one Filters button plus chips, the same surface Market Browse has. The
 * server filters by category; the condition is applied here.
 *
 * Every UI string comes from market.wanted.* / common.*; the post's title,
 * description and contact line are the buyer's own words and stay as typed.
 */

// Condition codes; text comes from market.enum.wantedCondition.<code>.
const conditionLabel = (t, code) =>
  enumLabel(t, 'wantedCondition', WANTED_CONDITION_CODES.includes(code) ? code : 'any')

const SUB_TABS = (user, t) => [
  { key: 'browse', label: t('market.wanted.tabBrowse') },
  user && { key: 'mine',   label: t('market.wanted.tabMine') },
  user && { key: 'create', label: t('market.wanted.tabPost') },
].filter(Boolean)

function priceRangeText(w, t, fmt) {
  const lo = w.price_min, hi = w.price_max
  if (lo == null && hi == null) return t('market.wanted.openBudget')
  if (lo != null && hi != null) return t('market.wanted.range', { lo: fmt.money(lo), hi: fmt.money(hi) })
  if (lo != null) return t('market.wanted.atLeast', { lo: fmt.money(lo) })
  return t('market.wanted.atMost', { hi: fmt.money(hi) })
}

function categoryLabel(categories, slug, lang, t) {
  const c = categories.find(c => c.slug === slug)
  return c ? { name: categoryName(c, lang, t), icon: c.icon || 'fa-tag' }
           : { name: slug, icon: 'fa-tag' }
}

// ── Card ──────────────────────────────────────────────────────────
function WantedCard({ w, categories, me, onReachOut, onFulfill, onReopen, onDelete }) {
  const { t, lang, fmt } = useI18n()
  const cat = categoryLabel(categories, w.category, lang, t)
  const isMine = me && me === w.buyer
  const fulfilled = w.status === 'fulfilled'

  return (
    <article className={`wanted-card${fulfilled ? ' wanted-card--fulfilled' : ''}`}>
      <header className="wanted-card__head">
        <h3 className="wanted-card__title">{w.title}</h3>
        <span className="badge-pill">
          <i className={`fas ${cat.icon} me-1`} aria-hidden="true" />
          {cat.name}
        </span>
      </header>

      <div className="wanted-card__meta">
        <span className="wanted-card__price">{priceRangeText(w, t, fmt)}</span>
        <span>{conditionLabel(t, w.condition)}</span>
        <Link to={`/u/${w.buyer}`} className="wanted-card__buyer">{w.buyer_display || t('common.member')}</Link>
        <span className="text-muted small">{fmt.date(w.created_at)}</span>
      </div>

      <p className="wanted-card__desc">{w.description}</p>

      {w.contact && (
        <p className="wanted-card__contact small text-muted">
          <i className="fas fa-phone me-1" aria-hidden="true" />{w.contact}
        </p>
      )}

      <footer className="wanted-card__foot">
        {fulfilled && <span className="badge badge-success">{t('market.wanted.fulfilled')}</span>}
        {!isMine && !fulfilled && me && (
          <button className="btn btn-primary btn-sm" onClick={() => onReachOut(w)}>
            <i className="fas fa-paper-plane me-1" aria-hidden="true" />{t('market.wanted.reachOut')}
          </button>
        )}
        {!me && !fulfilled && (
          <Link to="/login" className="btn btn-outline-primary btn-sm">{t('market.wanted.signInReachOut')}</Link>
        )}
        {isMine && !fulfilled && (
          <>
            <button className="btn btn-outline-success btn-sm" onClick={() => onFulfill(w)}>
              <i className="fas fa-check me-1" aria-hidden="true" />{t('market.wanted.markFound')}
            </button>
            <button className="btn btn-outline-danger btn-sm" onClick={() => onDelete(w)}>
              <i className="fas fa-trash me-1" aria-hidden="true" />{t('common.delete')}
            </button>
          </>
        )}
        {isMine && fulfilled && (
          <button className="btn btn-outline-secondary btn-sm" onClick={() => onReopen(w)}>
            <i className="fas fa-undo me-1" aria-hidden="true" />{t('market.wanted.reopen')}
          </button>
        )}
      </footer>
    </article>
  )
}

// ── Post form ─────────────────────────────────────────────────────
function WantedPostForm({ categories, initial, onSubmit, onCancel, busy }) {
  const { t, lang } = useI18n()
  const [f, setF] = useState(initial || {
    title: '', description: '', category: categories[0]?.slug || 'other',
    contact: '', price_min: '', price_max: '', condition: 'any',
  })
  const set = k => e => setF(p => ({ ...p, [k]: e.target.value }))

  const submit = (e) => {
    e.preventDefault()
    onSubmit({
      title: f.title, description: f.description, category: f.category,
      contact: f.contact,
      price_min: f.price_min === '' ? null : f.price_min,
      price_max: f.price_max === '' ? null : f.price_max,
      condition: f.condition,
    })
  }

  return (
    <form className="wanted-form" onSubmit={submit}>
      <div className="mb-3">
        <label className="form-label" htmlFor="wanted-title">{t('market.wanted.title')}</label>
        <input id="wanted-title" className="form-control" required maxLength={100}
               value={f.title} onChange={set('title')}
               placeholder={t('market.wanted.titlePlaceholder')} />
      </div>

      <div className="row g-3">
        <div className="col-md-6">
          <label className="form-label" htmlFor="wanted-category">{t('market.wanted.category')}</label>
          <select id="wanted-category" className="form-select" value={f.category} onChange={set('category')}>
            {categories.map(c => (
              <option key={c.slug} value={c.slug}>
                {categoryName(c, lang, t)}
              </option>
            ))}
          </select>
        </div>
        <div className="col-md-6">
          <label className="form-label" htmlFor="wanted-condition">{t('market.wanted.condition')}</label>
          <select id="wanted-condition" className="form-select" value={f.condition} onChange={set('condition')}>
            {WANTED_CONDITION_CODES.map(code => (
              <option key={code} value={code}>{conditionLabel(t, code)}</option>
            ))}
          </select>
        </div>
      </div>

      <div className="row g-3 mt-1">
        <div className="col-6">
          <label className="form-label" htmlFor="wanted-min">{t('market.wanted.minPrice')}</label>
          <input id="wanted-min" className="form-control" type="number" step="0.01" min="0"
                 value={f.price_min} onChange={set('price_min')}
                 placeholder={t('common.optional')} />
        </div>
        <div className="col-6">
          <label className="form-label" htmlFor="wanted-max">{t('market.wanted.maxPrice')}</label>
          <input id="wanted-max" className="form-control" type="number" step="0.01" min="0"
                 value={f.price_max} onChange={set('price_max')}
                 placeholder={t('common.optional')} />
        </div>
      </div>

      <div className="mb-3 mt-3">
        <label className="form-label" htmlFor="wanted-desc">{t('market.wanted.description')}</label>
        <textarea id="wanted-desc" className="form-control" rows={4} required
                  value={f.description} onChange={set('description')}
                  placeholder={t('market.wanted.descPlaceholder')} />
      </div>

      <div className="mb-3">
        <label className="form-label" htmlFor="wanted-contact">
          {t('market.wanted.contact')} <small className="text-muted">{t('market.wanted.contactHint')}</small>
        </label>
        <input id="wanted-contact" className="form-control" maxLength={200}
               value={f.contact} onChange={set('contact')}
               placeholder={t('market.wanted.contactPlaceholder')} />
      </div>

      <div className="d-flex gap-2 justify-content-end">
        {onCancel && (
          <button type="button" className="btn btn-outline-secondary" onClick={onCancel} disabled={busy}>
            {t('common.cancel')}
          </button>
        )}
        <button type="submit" className="btn btn-primary" disabled={busy}>
          {busy ? t('market.wanted.posting') : t('market.wanted.tabPost')}
        </button>
      </div>
    </form>
  )
}

// ── Main panel ────────────────────────────────────────────────────
export default function MarketWanted({ categories, user }) {
  const { t, lang } = useI18n()
  const { withLoading } = useLoading()
  const navigate = useNavigate()
  const [subTab, setSubTab] = useState('browse')
  const [loading, setLoading] = useState(true)
  const [items, setItems] = useState([])
  const [myItems, setMyItems] = useState([])
  const [error, setError] = useState('')
  const [posting, setPosting] = useState(false)
  const [confirmDelete, setConfirmDelete] = useState(null)
  const filterSchema = useMemo(() => wantedBrowseSchema({ t, lang, categories }), [t, lang, categories])
  const [filters, setFilters] = useState(() => emptyValue(filterSchema))
  const [filterOpen, setFilterOpen] = useState(false)
  const filterCount = countActive(filterSchema, filters)
  const categoryFilter = filters.category

  const loadBrowse = useCallback(async () => {
    setLoading(true); setError('')
    const q = categoryFilter ? `?category=${encodeURIComponent(categoryFilter)}` : ''
    const d = await api.get(`/api/market/wanted${q}`)
    if (d.ok) setItems(d.items || []); else setError(errText(d, t, 'market.wanted.loadFailed'))
    setLoading(false)
  }, [categoryFilter, t])

  const loadMine = useCallback(async () => {
    if (!user) return
    setLoading(true); setError('')
    const d = await api.get('/api/market/wanted/mine')
    if (d.ok) setMyItems(d.items || []); else setError(errText(d, t, 'market.wanted.loadFailed'))
    setLoading(false)
  }, [user, t])

  useEffect(() => {
    if (subTab === 'browse') loadBrowse()
    if (subTab === 'mine') loadMine()
  }, [subTab, loadBrowse, loadMine])

  const reachOut = (w) => {
    // Open the DM with the buyer, same mechanism Market's "Reach Out" uses.
    // The opener is in the sender's own mouth, so it is written in the
    // sender's UI language: short, mentions the title, invites the buyer to
    // continue in chat.
    const initialMessage = t('market.wanted.chatOpener', { title: w.title })
    const chatPartner = { username: w.buyer, display_name: w.buyer_display || t('common.member'), avatar_url: w.buyer_avatar || null }
    navigate('/friends', { state: { openChat: chatPartner, initialMessage } })
  }

  const fulfill = async (w) => {
    const d = await api.post(`/api/market/wanted/${w.id}/fulfilled`)
    if (!d.ok) { setError(errText(d, t)); return }
    loadMine(); if (subTab === 'browse') loadBrowse()
  }

  const reopen = async (w) => {
    const d = await api.post(`/api/market/wanted/${w.id}/reopen`)
    if (!d.ok) { setError(errText(d, t)); return }
    loadMine(); if (subTab === 'browse') loadBrowse()
  }

  const confirmThenDelete = (w) => setConfirmDelete(w)
  const doDelete = async () => {
    const w = confirmDelete; setConfirmDelete(null)
    if (!w) return
    const d = await api.delete(`/api/market/wanted/${w.id}`)
    if (!d.ok) { setError(errText(d, t)); return }
    loadMine(); if (subTab === 'browse') loadBrowse()
  }

  const submitNew = async (body) => {
    if (posting) return
    setPosting(true); setError('')
    const d = await withLoading(api.post('/api/market/wanted', body), { label: t('market.wanted.postingLabel') })
    setPosting(false)
    if (!d.ok) { setError(errText(d, t)); return }
    setSubTab('mine'); loadMine()
  }

  const browseVisible = useMemo(() => items.filter(w => wantedMatches(w, filters)), [items, filters])
  const list = subTab === 'mine' ? myItems : browseVisible
  const me = user?.username

  return (
    <div className="market-wanted">
      <div className="radio-inputs mb-4">
        {SUB_TABS(user, t).map(tab => (
          <label className="radio" key={tab.key}>
            <input type="radio" name="wanted-subtab"
                   checked={subTab === tab.key}
                   onChange={() => setSubTab(tab.key)} />
            <span className="name">{tab.label}</span>
          </label>
        ))}
      </div>

      {error && <div className="alert alert-danger py-2" role="alert">{error}</div>}

      {subTab === 'browse' && (
        <div className="market-toolbar mb-3">
          <FilterTrigger schema={filterSchema} value={filters} open={filterOpen} onClick={() => setFilterOpen(true)} />
          <FilterChips schema={filterSchema} value={filters} onChange={setFilters} className="market-toolbar__chips" />
        </div>
      )}

      {filterOpen && (
        <FilterSheet
          title={t('market.filters.title')}
          schema={filterSchema}
          value={filters}
          onApply={setFilters}
          onClose={() => setFilterOpen(false)}
        />
      )}

      {subTab === 'create' ? (
        <WantedPostForm categories={categories}
                        onSubmit={submitNew} busy={posting}
                        onCancel={() => setSubTab('browse')} />
      ) : loading ? (
        <div className="text-center py-4"><div className="spinner-border" role="status" /></div>
      ) : list.length === 0 ? (
        <div className="empty-state py-5 text-center">
          <i className="fas fa-search fa-2x mb-3 text-muted" aria-hidden="true" />
          <p className="text-muted">
            {subTab === 'mine' ? t('market.wanted.emptyMine')
              : filterCount > 0 ? t('market.wanted.emptyFiltered')
              : t('market.wanted.emptyBrowse')}
          </p>
          {subTab === 'browse' && filterCount > 0 ? (
            <button className="btn btn-outline-secondary btn-sm" onClick={() => setFilters(emptyValue(filterSchema))}>
              {t('market.empty.clearFilters')}
            </button>
          ) : user && (
            <button className="btn btn-primary" onClick={() => setSubTab('create')}>
              {t('market.wanted.tabPost')}
            </button>
          )}
        </div>
      ) : (
        <div className="wanted-grid">
          {list.map(w => (
            <WantedCard key={w.id} w={w} categories={categories} me={me}
                        onReachOut={reachOut} onFulfill={fulfill}
                        onReopen={reopen} onDelete={confirmThenDelete} />
          ))}
        </div>
      )}

      {confirmDelete && (
        <ConfirmDialog
          title={t('market.wanted.deleteTitle')}
          itemName={confirmDelete.title}
          message={t('common.cannotUndo')}
          confirmLabel={t('common.delete')}
          destructive
          onConfirm={doDelete}
          onClose={() => setConfirmDelete(null)}
        />
      )}
    </div>
  )
}
