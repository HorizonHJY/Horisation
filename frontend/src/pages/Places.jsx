import React, { useEffect, useRef, useState } from 'react'
import { PageIcon } from '../components/PageShell'
import { pageIcon } from '../nav'
import { Link, useNavigate, useParams } from 'react-router-dom'
import { api } from '../api'
import { useAuth } from '../App'
import { useI18n, usePageTitle, errText } from '../i18n'
import Modal, { ConfirmDialog } from '../components/Modal'
import ImageCropModal from '../components/ImageCropModal'
import FramedPhoto from '../components/FramedPhoto'
import { COVER_ASPECT, COVER_MAX_CROPPED } from '../lib/photoFit'
import { Toast, useToast } from '../components/ModuleShell'
import { groupPlaces } from '../lib/placeGroups'
import './Places.css'

const ICONS = { restaurant: 'utensils', trail: 'person-hiking', guide: 'book-open' }
const DIFFICULTIES = ['easy', 'moderate', 'hard']
const TEXT_FIELDS = { title: 80, subtitle: 80, summary: 200, body: null, address: 200, link_url: 500 }
const NUM_FIELDS = {
  price_level: { min: 1, max: 4, step: 1 }, rating: { min: 0, max: 5, step: 0.5 },
  distance_km: { min: 0, step: 'any' }, duration_min: { min: 0, max: 2147483647, step: 1 },
  sort_order: { min: -2147483648, max: 2147483647, step: 1 },
}

function Cover({ place, hero = false }) {
  return <div className={hero ? 'pl-hero' : 'pl-card__image'}>
    {place.cover_url
      ? <FramedPhoto src={place.cover_url} alt="" loading={hero ? 'eager' : 'lazy'} frame={COVER_ASPECT} maxCropped={COVER_MAX_CROPPED} />
      : <i className={`fas fa-${ICONS[place.category] || ICONS.guide}`} aria-hidden="true" />}
  </div>
}

function PlaceCard({ place }) {
  const { t } = useI18n()
  const badge = place.category === 'restaurant' && place.price_level
    ? '$'.repeat(place.price_level)
    : place.category === 'trail' && place.difficulty ? t(`places.difficulty.${place.difficulty}`) : null
  return <Link to={`/places/${place.id}`} className="pl-card">
    <Cover place={place} />
    {badge && <span className="pl-card__badge">{badge}</span>}
    <div className="pl-card__body">
      <h3 className="pl-card__title" lang="en">{place.title}</h3>
      {place.subtitle && <p className="pl-card__subtitle" lang="en">{place.subtitle}</p>}
      {!place.published && <span className="pl-pill">{t('places.draft')}</span>}
    </div>
  </Link>
}

function PlaceDetail({ place }) {
  const { t, fmt } = useI18n()
  return <article className="pl-detail">
    <Cover place={place} hero />
    <div className="pl-detail__body">
      <div className="pl-badges">
        <span className="pl-pill">{t(`places.cat.${place.category}`)}</span>
        {place.cuisine && <span className="pl-pill">{t(`places.cuisine.${place.cuisine}`)}</span>}
        {place.price_level != null && <span className="pl-pill">{'$'.repeat(place.price_level)}</span>}
        {place.difficulty && <span className="pl-pill">{t(`places.difficulty.${place.difficulty}`)}</span>}
        {place.rating != null && <span className="pl-pill">{t('places.ratingValue', { n: fmt.number(place.rating) })}</span>}
        {!place.published && <span className="pl-pill">{t('places.draft')}</span>}
      </div>
      <h1 className="pl-detail__title" lang="en">{place.title}</h1>
      {place.subtitle && <p className="pl-subtitle" lang="en">{place.subtitle}</p>}
      <div className="pl-attributes">
        {place.address && <span lang="en">{place.address}</span>}
        {place.distance_km != null && <span>{t('places.distanceValue', { n: fmt.number(place.distance_km) })}</span>}
        {place.duration_min != null && <span>{t('places.durationValue', { n: fmt.number(place.duration_min) })}</span>}
        {place.link_url && <a href={place.link_url} target="_blank" rel="noopener noreferrer">{t('places.visitLink')}</a>}
      </div>
      {place.summary && <p className="pl-summary" lang="en">{place.summary}</p>}
      <div className="pl-body" lang="en">{place.body}</div>
    </div>
  </article>
}

function PlaceForm({ initial, categories, cuisines, busy, onSubmit, onCancel }) {
  const { t } = useI18n()
  const [form, setForm] = useState(() => ({
    category: initial?.category || 'restaurant', cuisine: initial?.cuisine || cuisines[0]?.slug || '',
    ...Object.fromEntries(Object.keys(TEXT_FIELDS).map(k => [k, initial?.[k] || ''])),
    ...Object.fromEntries(Object.keys(NUM_FIELDS).map(k => [k, initial?.[k] ?? (k === 'sort_order' ? 0 : '')])),
    difficulty: initial?.difficulty || '', published: initial?.published !== 0,
  }))
  const [coverFile, setCoverFile] = useState(null)
  const [preview, setPreview] = useState(initial?.cover_url || '')
  const [removeCover, setRemoveCover] = useState(false)
  const [cropSource, setCropSource] = useState(null)
  const [error, setError] = useState('')
  const fileRef = useRef(null)
  const errorRef = useRef(null)
  const set = key => e => setForm(prev => ({ ...prev, [key]: e.target.type === 'checkbox' ? e.target.checked : e.target.value }))
  useEffect(() => { if (error) errorRef.current?.focus() }, [error])
  const pickCover = e => {
    const file = e.target.files?.[0]
    if (!file) return
    if (!['image/jpeg', 'image/png'].includes(file.type) || !/\.(jpe?g|png)$/i.test(file.name)) {
      setError(t('places.coverWrongType')); e.target.value = ''; return
    }
    if (file.size > 5 * 1024 * 1024) {
      setError(t('places.coverTooLarge')); e.target.value = ''; return
    }
    setError('')
    e.target.value = ''   // same photo can be picked again to re-crop
    setCropSource(file)
  }
  const onCropped = file => {
    setCropSource(null); setCoverFile(file); setRemoveCover(false)
    setPreview(prev => { if (prev.startsWith('blob:')) URL.revokeObjectURL(prev); return URL.createObjectURL(file) })
  }
  const clearCover = () => {
    setCoverFile(null); setPreview(''); setRemoveCover(true)
    if (fileRef.current) fileRef.current.value = ''
  }
  const submit = e => {
    e.preventDefault()
    if (busy) return
    const fields = { ...form, published: Number(form.published), cuisine: form.category === 'restaurant' ? form.cuisine : null }
    for (const key of Object.keys(NUM_FIELDS)) fields[key] = fields[key] === '' ? null : Number(fields[key])
    fields.difficulty = form.category === 'trail' ? form.difficulty || null : null
    if (form.category !== 'restaurant') { fields.price_level = null; fields.rating = null }
    if (form.category !== 'trail') { fields.distance_km = null; fields.duration_min = null }
    onSubmit({ fields, coverFile, removeCover })
  }
  const textField = key => <div className="pl-field" key={key}>
    <label htmlFor={`pl-${key}`}>{t(`places.field.${key}`)}{key === 'title' ? ' *' : ''}</label>
    {key === 'body' || key === 'summary'
      ? <textarea id={`pl-${key}`} name={key} className="form-control" rows={key === 'body' ? 6 : 2}
          maxLength={TEXT_FIELDS[key] || undefined} value={form[key]} onChange={set(key)} lang="en" />
      : <input id={`pl-${key}`} name={key} className="form-control" type={key === 'link_url' ? 'url' : 'text'}
          autoCapitalize={key === 'link_url' ? 'none' : undefined} spellCheck={key === 'link_url' ? false : undefined}
          maxLength={TEXT_FIELDS[key]} required={key === 'title'} value={form[key]} onChange={set(key)} lang="en" />}
  </div>
  const numberField = key => <div className="pl-field" key={key}>
    <label htmlFor={`pl-${key}`}>{t(`places.field.${key}`)}</label>
    <input id={`pl-${key}`} name={key} className="form-control" type="number" {...NUM_FIELDS[key]}
      required={key === 'sort_order'} value={form[key]} onChange={set(key)} />
  </div>
  return <form className="pl-form" onSubmit={submit}>
    <p className="pl-hint">{t('places.englishOnly')}</p>
    {error && <div ref={errorRef} tabIndex={-1} className="alert alert-danger" role="alert">{error}</div>}
    <div className="pl-field">
      <label htmlFor="pl-category">{t('places.field.category')}</label>
      <select id="pl-category" name="category" className="form-select" value={form.category} onChange={set('category')}>
        {categories.map(c => <option key={c.slug} value={c.slug}>{t(`places.cat.${c.slug}`)}</option>)}
      </select>
    </div>
    {form.category === 'restaurant' && <div className="pl-field">
      <label htmlFor="pl-cuisine">{t('places.field.cuisine')}{' *'}</label>
      <select id="pl-cuisine" name="cuisine" className="form-select" required value={form.cuisine} onChange={set('cuisine')}>
        {cuisines.map(c => <option key={c.slug} value={c.slug}>{t(`places.cuisine.${c.slug}`)}</option>)}
      </select>
    </div>}
    {Object.keys(TEXT_FIELDS).filter(k => !['address', 'link_url'].includes(k)).map(textField)}
    {form.category !== 'guide' && textField('address')}
    {textField('link_url')}
    {form.category === 'restaurant' && <>{numberField('price_level')}{numberField('rating')}</>}
    {form.category === 'trail' && <>
      {numberField('distance_km')}{numberField('duration_min')}
      <div className="pl-field"><label htmlFor="pl-difficulty">{t('places.field.difficulty')}</label>
        <select id="pl-difficulty" name="difficulty" className="form-select" value={form.difficulty} onChange={set('difficulty')}>
          <option value="">{t('common.optional')}</option>
          {DIFFICULTIES.map(d => <option key={d} value={d}>{t(`places.difficulty.${d}`)}</option>)}
        </select>
      </div>
    </>}
    {numberField('sort_order')}
    <div className="pl-field">
      <label htmlFor="pl-cover">{t('places.field.cover')}</label>
      <input ref={fileRef} id="pl-cover" name="cover" className="form-control" type="file" accept="image/jpeg,image/png"
        onChange={pickCover} aria-describedby="pl-cover-hint" />
      <small id="pl-cover-hint" className="pl-hint">{t('places.coverHint')}</small>
      {preview && <div className="pl-cover-preview"><img src={preview} alt="" />
        <button type="button" className="btn btn-secondary" onClick={clearCover}>{t('places.removeCover')}</button>
      </div>}
      {cropSource && <ImageCropModal file={cropSource} aspect={16 / 9} onCancel={() => setCropSource(null)} onConfirm={onCropped} />}
    </div>
    <div className="pl-checkbox"><input id="pl-published" name="published" type="checkbox" checked={form.published} onChange={set('published')} />
      <label htmlFor="pl-published">{t('places.field.published')}</label>
    </div>
    <div className="pl-actions">
      <button type="button" className="btn btn-secondary" onClick={onCancel} disabled={busy}>{t('common.cancel')}</button>
      <button type="submit" className="btn btn-primary" disabled={busy}>{t(busy ? 'common.saving' : 'common.save')}</button>
    </div>
  </form>
}

export default function Places() {
  const { user } = useAuth()
  const { t, fmt } = useI18n()
  const { placeId } = useParams()
  const navigate = useNavigate()
  const canWrite = user?.role === 'horizon'
  usePageTitle('nav.places')
  const [data, setData] = useState({ places: [], categories: [], cuisines: [], place: null })
  const [loading, setLoading] = useState(true)
  const [loadError, setLoadError] = useState(null)
  const [loadedRoute, setLoadedRoute] = useState(null)
  const pending = loading || loadedRoute !== (placeId || '')
  const [formOpen, setFormOpen] = useState(false)
  const [deleteOpen, setDeleteOpen] = useState(false)
  const [busy, setBusy] = useState(false)
  const [reload, setReload] = useState(0)
  const [toast, showToast] = useToast()
  useEffect(() => {
    let cancelled = false
    setLoading(true); setLoadError(null); setFormOpen(false); setDeleteOpen(false)
    const load = async () => {
      const [result, enums] = placeId
        ? await Promise.all([api.get(`/api/places/${encodeURIComponent(placeId)}`), api.get('/api/places/categories')])
        : [await api.get('/api/places'), null]
      if (cancelled) return
      if (!result.ok || (enums && !enums.ok)) setLoadError(!result.ok ? result : enums)
      else setData({ places: [], place: null, ...result, ...(enums || {}) })
      setLoadedRoute(placeId || '')
      setLoading(false)
    }
    load()
    return () => { cancelled = true }
  }, [placeId, reload])
  const closeForm = () => { if (!busy) setFormOpen(false) }
  const save = async ({ fields, coverFile, removeCover }) => {
    if (busy) return
    setBusy(true)
    const result = placeId ? await api.put(`/api/places/${placeId}`, fields) : await api.post('/api/places', fields)
    if (!result.ok) { showToast(errText(result, t), 'danger'); setBusy(false); return }
    const saved = result.place
    let coverResult = null
    if (coverFile) {
      const body = new FormData(); body.append('cover', coverFile)
      coverResult = await api.upload(`/api/places/${saved.id}/cover`, body)
    } else if (removeCover && saved.cover_url) coverResult = await api.delete(`/api/places/${saved.id}/cover`)
    setBusy(false); setFormOpen(false)
    showToast(coverResult && !coverResult.ok ? t('places.coverFailed') : t('places.saved'), coverResult && !coverResult.ok ? 'danger' : 'success')
    if (placeId) { setData(prev => ({ ...prev, place: coverResult?.ok ? coverResult.place : saved })) }
    else navigate(`/places/${saved.id}`)
  }
  const remove = async () => {
    if (busy) return
    setBusy(true)
    const result = await api.delete(`/api/places/${placeId}`)
    setBusy(false)
    if (!result.ok) { showToast(errText(result, t), 'danger'); return }
    setDeleteOpen(false); showToast(t('places.deleted')); navigate('/places')
  }
  const groups = groupPlaces(data.places, data.categories, data.cuisines)
  const cards = rows => <div className="pl-grid">{rows.map(place => <PlaceCard key={place.id} place={place} />)}</div>
  return <div className="pl-page page-shell">
    <Toast toast={toast} />
    <header className="pl-header page-head">
      {placeId ? <Link to="/places" className="btn btn-secondary">{t('places.back')}</Link> : <h1 className="page-title"><PageIcon icon={pageIcon('/places')} /><span>{t('nav.places')}</span></h1>}
      {canWrite && !pending && !loadError && <div className="pl-actions">
        <button type="button" className="btn btn-primary pl-write" onClick={() => setFormOpen(true)}>{t(placeId ? 'common.edit' : 'places.add')}</button>
        {placeId && <button type="button" className="btn btn-danger pl-delete" onClick={() => setDeleteOpen(true)}>{t('common.delete')}</button>}
      </div>}
    </header>
    {pending ? <p className="pl-empty" role="status">{t('common.loading')}</p>
      : loadError ? <div className="pl-empty" role="alert">
        <p>{loadError.status === 404 ? t('places.notFound') : errText(loadError, t)}</p>
        {!placeId && <button className="btn btn-secondary" onClick={() => setReload(n => n + 1)}>{t('places.retry')}</button>}
      </div>
      : placeId ? <PlaceDetail place={data.place} />
      : !groups.length ? <p className="pl-empty">{t('places.empty')}</p>
      : groups.map(group => <section className="pl-section" key={group.slug} data-category={group.slug}>
        <h2>{t(`places.cat.${group.slug}`)}</h2>
        {group.slug === 'restaurant' ? group.cuisines.map(cuisine => <section key={cuisine.slug} data-cuisine={cuisine.slug}>
          <h3 className="pl-subhead">{t(`places.cuisine.${cuisine.slug}`)} <span>{fmt.number(cuisine.places.length)}</span></h3>
          {cards(cuisine.places)}
        </section>) : cards(group.places)}
      </section>)}
    {canWrite && !pending && formOpen && <Modal title={t(placeId ? 'places.edit' : 'places.add')} size="modal-lg" onClose={closeForm}>
      {({ titleId }) => <>
        <div className="modal-header"><h2 id={titleId} className="modal-title">{t(placeId ? 'places.edit' : 'places.add')}</h2>
          <button type="button" className="btn-close" aria-label={t('common.close')} disabled={busy} onClick={closeForm} />
        </div>
        <div className="modal-body"><PlaceForm initial={placeId ? data.place : null} categories={data.categories} cuisines={data.cuisines}
          busy={busy} onSubmit={save} onCancel={closeForm} /></div>
      </>}
    </Modal>}
    {canWrite && !pending && deleteOpen && <ConfirmDialog title={t('places.deleteTitle')} message={t('places.deleteBody')}
      itemName={data.place.title} busy={busy} onConfirm={remove} onClose={() => setDeleteOpen(false)} />}
  </div>
}
