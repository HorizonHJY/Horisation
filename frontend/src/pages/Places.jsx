import React, { useEffect, useRef, useState } from 'react'
import { Link, useNavigate, useParams, useSearchParams } from 'react-router-dom'
import { ChevronRight, LayoutGrid, MessageCircle, StretchHorizontal } from 'lucide-react'
import { api } from '../api'
import { useAuth } from '../App'
import { useI18n, usePageTitle, errText } from '../i18n'
import Modal, { ConfirmDialog } from '../components/Modal'
import PlacesImport from '../components/PlacesImport'
import ImageCropModal from '../components/ImageCropModal'
import FramedPhoto from '../components/FramedPhoto'
import { COVER_ASPECT, COVER_MAX_CROPPED } from '../lib/photoFit'
import { TabBar, Toast, useToast } from '../components/ModuleShell'
import { usePageBack } from '../components/BackButton'
import PlaceComments from '../components/PlaceComments'
import Verdict from '../components/verdict/Verdict'
import ScoreInput from '../components/ScoreInput'
import StarRating, { StarInput } from '../components/StarRating'
import { groupPlaces } from '../lib/placeGroups'
import { mapsUrl } from '../lib/maps'
import { PARTS, weightedScore } from '../lib/rating'
import './FunGroup.css'   // the sections are the same picture cards
import './Places.css'

const SECTIONS = ['restaurant', 'trail', 'guide']
const DIFFICULTIES = ['easy', 'moderate', 'hard']
const TEXT_FIELDS = { title: 80, subtitle: 80, summary: 200, body: null, address: 200 }
const NUM_FIELDS = {
  price_per_person: { min: 1, max: 9999, step: 1, inputMode: 'numeric' },
  distance_km: { min: 0, step: 'any' }, duration_min: { min: 0, max: 2147483647, step: 1 },
}
const DISHES = 3, DISH_LIMIT = 60
const COLUMNS_KEY = 'archbay.places.columns'   // restaurants to a row on a phone: '1' | '2'

function readColumns() {
  try { return localStorage.getItem(COLUMNS_KEY) === '1' ? 1 : 2 } catch { return 2 }
}

function Cover({ place, hero = false }) {
  return <div className={hero ? 'pl-hero' : 'pl-card__image'}>
    <FramedPhoto src={place.cover_url || `/places/${place.category}.webp`} alt="" loading={hero ? 'eager' : 'lazy'} frame={COVER_ASPECT} maxCropped={COVER_MAX_CROPPED} />
  </div>
}

function PlaceCard({ place }) {
  const { t, fmt } = useI18n()
  const badge = place.price_per_person != null
    ? t('places.perPerson', { n: fmt.number(place.price_per_person) })
    : place.category === 'trail' && place.difficulty ? t(`places.difficulty.${place.difficulty}`) : null
  return <Link to={`/places/${place.id}`} className="pl-card">
    <Cover place={place} />
    {badge && <span className="pl-card__badge">{badge}</span>}
    <div className="pl-card__body">
      <h3 className="pl-card__title" lang="en">{place.title}</h3>
      {place.score != null && <div className="pl-card__meta">
        <StarRating value={place.score} label={t('places.total')} />
        {place.comment_count > 0 && <span className="pl-card__count">
          <MessageCircle size={16} strokeWidth={1.75} aria-hidden="true" />
          <span className="visually-hidden">{t('places.comments.title')}</span> {fmt.number(place.comment_count)}
        </span>}
        <Verdict score={place.score} />
      </div>}
      {place.subtitle && <p className="pl-card__subtitle" lang="en">{place.subtitle}</p>}
      {!place.published && <span className="pl-pill">{t('places.draft')}</span>}
    </div>
  </Link>
}

/** /places: one picture card per section. */
function Sections({ groups }) {
  const { t, fmt } = useI18n()
  return <div className="fun-cards">{groups.map(({ slug, places }) => <Link key={slug} to={`/places/c/${slug}`} className="fun-card">
    <img src={`/places/${slug}.webp`} width="960" height="576" alt="" />
    <span className="fun-card__text"><span className="fun-card__name">
      <span>{t(`places.cat.${slug}`)}</span>
      <span className="pl-count">{fmt.number(places.length)}</span>
      <ChevronRight size={16} strokeWidth={2} aria-hidden="true" />
    </span></span>
  </Link>)}</div>
}

/** /places/c/:section. Restaurants: by cuisine, all of them or one. */
function Section({ group, columns }) {
  const { t, fmt } = useI18n()
  const [params, setParams] = useSearchParams()
  const cards = rows => rows.map(place => <PlaceCard key={place.id} place={place} />)
  if (!group.cuisines.length) return <div className="pl-grid">{cards(group.places)}</div>
  const picked = group.cuisines.filter(c => c.slug === params.get('cuisine'))
  const tabs = [{ key: '', label: t('places.all') }, ...group.cuisines.map(c => ({ key: c.slug, label: t(`places.cuisine.${c.slug}`) }))]
  return <>
    <TabBar name="cuisine" className="pl-filter" label={t('places.field.cuisine')} tabs={tabs} value={picked[0]?.slug ?? ''}
      onChange={cuisine => setParams(cuisine ? { cuisine } : {}, { replace: true })} />
    <div className={`pl-shelves is-${columns}-up`}>{(picked.length ? picked : group.cuisines).map(c =>
      <section key={c.slug} data-cuisine={c.slug} style={{ '--n': c.places.length }}>
        <h2>{t(`places.cuisine.${c.slug}`)} <span className="pl-count">{fmt.number(c.places.length)}</span></h2>
        <div>{cards(c.places)}</div>
      </section>)}</div>
  </>
}

function PlaceRating({ place }) {
  const { t } = useI18n()
  if (place.score == null) return null
  const parts = place.category === 'restaurant' && PARTS.some(key => place[key] != null) ? PARTS : []
  return <section className="pl-rating" aria-label={t('places.section.rating')}>
    <div className="pl-rating__total">
      <span className="pl-rating__label" aria-hidden="true">{t('places.total')}</span>
      <StarRating value={place.score} label={t('places.total')} />
    </div>
    <Verdict score={place.score} />
    {parts.length > 0 && <ul className="pl-rating__parts">
      {parts.map(key => <li key={key}>
        <span>{t(`places.part.${key}`)}</span>
        {place[key] == null ? <span className="pl-rating__none">{t('rating.none')}</span>
          : <StarRating value={place[key]} label={t(`places.part.${key}`)} />}
      </li>)}
    </ul>}
  </section>
}

function PlaceDetail({ place }) {
  const { t, fmt } = useI18n()
  const navigate = useNavigate()
  usePageBack(() => navigate(`/places/c/${place.category}`), `places.cat.${place.category}`)
  return <article className="pl-detail">
    <Cover place={place} hero />
    <div className="pl-detail__body">
      <div className="pl-badges">
        <span className="pl-pill">{t(`places.cat.${place.category}`)}</span>
        {place.cuisine && <span className="pl-pill">{t(`places.cuisine.${place.cuisine}`)}</span>}
        {place.price_per_person != null && <span className="pl-pill">{t('places.perPerson', { n: fmt.number(place.price_per_person) })}</span>}
        {place.difficulty && <span className="pl-pill">{t(`places.difficulty.${place.difficulty}`)}</span>}
        {!place.published && <span className="pl-pill">{t('places.draft')}</span>}
      </div>
      <h1 className="pl-detail__title" lang="en">{place.title}</h1>
      {place.subtitle && <p className="pl-subtitle" lang="en">{place.subtitle}</p>}
      <div className="pl-attributes">
        {place.address && <a className="pl-address" href={mapsUrl(place.address)} target="_blank" rel="noopener noreferrer" title={t('places.openMap')}>
          <i className="fas fa-map-marker-alt" aria-hidden="true" /><span lang="en">{place.address}</span>
          <span className="visually-hidden">{t('places.openMap')}</span>
        </a>}
        {place.distance_km != null && <span>{t('places.distanceValue', { n: fmt.number(place.distance_km) })}</span>}
        {place.duration_min != null && <span>{t('places.durationValue', { n: fmt.number(place.duration_min) })}</span>}
      </div>
      <PlaceRating place={place} />
      {place.top_dishes?.length > 0 && <section className="pl-dishes">
        <h2>{t('places.topDishes')}</h2>
        <ol>{place.top_dishes.map((dish, n) => <li key={n} lang="en">{dish}</li>)}</ol>
      </section>}
      {place.summary && <p className="pl-summary" lang="en">{place.summary}</p>}
      <div className="pl-body" lang="en">{place.body}</div>
    </div>
  </article>
}

function PlaceForm({ initial, category, categories, cuisines, weights, busy, onSubmit, onCancel }) {
  const { t, fmt } = useI18n()
  const [form, setForm] = useState(() => ({
    category: initial?.category || category || 'restaurant', cuisine: initial?.cuisine || cuisines[0]?.slug || '',
    ...Object.fromEntries(Object.keys(TEXT_FIELDS).map(k => [k, initial?.[k] || ''])),
    ...Object.fromEntries(Object.keys(NUM_FIELDS).map(k => [k, initial?.[k] ?? ''])),
    ...Object.fromEntries([...PARTS, 'rating'].map(k => [k, initial?.[k] ?? null])),
    dishes: Array.from({ length: DISHES }, (_, n) => initial?.top_dishes?.[n] || ''),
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
    fields.top_dishes = form.dishes.map(dish => dish.trim()).filter(Boolean)
    delete fields.dishes
    if (form.category === 'restaurant') delete fields.rating   // its total is worked out by the server
    else { fields.price_per_person = null; fields.top_dishes = []; for (const key of PARTS) fields[key] = null }
    if (form.category !== 'trail') { fields.distance_km = null; fields.duration_min = null }
    onSubmit({ fields, coverFile, removeCover })
  }
  const textField = key => <div className="pl-field" key={key}>
    <label htmlFor={`pl-${key}`}>{t(`places.field.${key}`)}{key === 'title' ? ' *' : ''}</label>
    {key === 'body' || key === 'summary'
      ? <textarea id={`pl-${key}`} name={key} className="form-control" rows={key === 'body' ? 6 : 2}
          maxLength={TEXT_FIELDS[key] || undefined} value={form[key]} onChange={set(key)} lang="en" />
      : <input id={`pl-${key}`} name={key} className="form-control" type="text"
          maxLength={TEXT_FIELDS[key]} required={key === 'title'} value={form[key]} onChange={set(key)} lang="en" />}
  </div>
  const numberField = key => <div className="pl-field" key={key}>
    <label htmlFor={`pl-${key}`}>{t(`places.field.${key}`)}</label>
    <input id={`pl-${key}`} name={key} className="form-control" type="number" {...NUM_FIELDS[key]}
      value={form[key]} onChange={set(key)} />
  </div>
  const restaurant = form.category === 'restaurant', trail = form.category === 'trail'
  const setValue = (key, value) => setForm(prev => ({ ...prev, [key]: value }))
  const legacy = initial?.category === 'restaurant' ? initial.rating : null
  const weightSum = PARTS.reduce((sum, key) => sum + (weights?.[key] ?? 0), 0)
  const section = (key, body) => <fieldset className="pl-fieldset" data-section={key}>
    <legend>{t(key === 'dishes' ? 'places.topDishes' : `places.section.${key}`)}</legend>{body}
  </fieldset>
  return <form className="pl-form" onSubmit={submit}>
    <p className="pl-hint">{t('places.englishOnly')}</p>
    {error && <div ref={errorRef} tabIndex={-1} className="alert alert-danger" role="alert">{error}</div>}
    {section('basics', <>
      <div className="pl-pair">
        <div className="pl-field">
          <label htmlFor="pl-category">{t('places.field.category')}</label>
          <select id="pl-category" name="category" className="form-select" value={form.category} onChange={set('category')}>
            {categories.map(c => <option key={c.slug} value={c.slug}>{t(`places.cat.${c.slug}`)}</option>)}
          </select>
        </div>
        {restaurant && <div className="pl-field">
          <label htmlFor="pl-cuisine">{t('places.field.cuisine')}{' *'}</label>
          <select id="pl-cuisine" name="cuisine" className="form-select" required value={form.cuisine} onChange={set('cuisine')}>
            {cuisines.map(c => <option key={c.slug} value={c.slug}>{t(`places.cuisine.${c.slug}`)}</option>)}
          </select>
        </div>}
      </div>
      {textField('title')}{textField('subtitle')}
    </>)}
    {restaurant && section('location', <>{textField('address')}{numberField('price_per_person')}</>)}
    {trail && section('route', <>
      {textField('address')}
      <div className="pl-pair">{numberField('distance_km')}{numberField('duration_min')}</div>
      <div className="pl-field"><label htmlFor="pl-difficulty">{t('places.field.difficulty')}</label>
        <select id="pl-difficulty" name="difficulty" className="form-select" value={form.difficulty} onChange={set('difficulty')}>
          <option value="">{t('common.optional')}</option>
          {DIFFICULTIES.map(d => <option key={d} value={d}>{t(`places.difficulty.${d}`)}</option>)}
        </select>
      </div>
    </>)}
    {section('rating', restaurant ? <>
      <ScoreInput id="pl" value={form} weights={weights} fallback={legacy} hints={{ rating_value: t('places.valueHint') }} onChange={setValue}>
        <p className="pl-hint">{t('places.totalHint', { weights: PARTS.map(key => t('places.weightItem', {
          label: t(`places.part.${key}`), n: fmt.number(Math.round(100 * (weights?.[key] ?? 0) / (weightSum || 1))),
        })).join(' · ') })}{weightedScore(form, weights) == null && legacy != null && ` ${t('places.legacyHint', { n: fmt.decimal(legacy) })}`}</p>
      </ScoreInput>
    </> : <StarInput id="pl-rating" label={t('places.field.rating')} value={form.rating} onChange={value => setValue('rating', value)} />)}
    {restaurant && section('dishes', <>
      <p className="pl-hint" id="pl-dish-hint">{t('places.dishHint')}</p>
      {form.dishes.map((dish, n) => <div className="pl-dish" key={n}>
        <label htmlFor={`pl-dish-${n}`}><span aria-hidden="true">{n + 1}</span><span className="visually-hidden">{t('places.dishN', { n: n + 1 })}</span></label>
        <input id={`pl-dish-${n}`} name={`dish-${n}`} type="text" className="form-control" maxLength={DISH_LIMIT} lang="en" aria-describedby="pl-dish-hint"
          value={dish} onChange={e => setValue('dishes', form.dishes.map((old, i) => i === n ? e.target.value : old))} />
      </div>)}
    </>)}
    {section('content', <>{textField('summary')}{textField('body')}</>)}
    {section('publish', <>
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
    </>)}
    <div className="pl-actions">
      <button type="button" className="btn btn-secondary" onClick={onCancel} disabled={busy}>{t('common.cancel')}</button>
      <button type="submit" className="btn btn-primary" disabled={busy}>{t(busy ? 'common.saving' : 'common.save')}</button>
    </div>
  </form>
}

export default function Places() {
  const { user } = useAuth()
  const { t } = useI18n()
  const { placeId, section } = useParams()
  const navigate = useNavigate()
  const canWrite = user?.role === 'horizon'
  const known = SECTIONS.find(slug => slug === section)
  const title = known ? `places.cat.${known}` : 'nav.places'
  usePageTitle(title)
  const [data, setData] = useState({ places: [], categories: [], cuisines: [], rating_weights: null, place: null, comments: [] })
  const [loading, setLoading] = useState(true)
  const [loadError, setLoadError] = useState(null)
  const [loadedRoute, setLoadedRoute] = useState(null)
  const pending = loading || loadedRoute !== (placeId || '')
  const [formOpen, setFormOpen] = useState(false)
  const [deleteOpen, setDeleteOpen] = useState(false)
  const [importOpen, setImportOpen] = useState(false)
  const [busy, setBusy] = useState(false)
  const [reload, setReload] = useState(0)
  const [toast, showToast] = useToast()
  const [columns, setColumns] = useState(readColumns)
  const switchColumns = () => {
    const next = columns === 2 ? 1 : 2
    setColumns(next)
    try { localStorage.setItem(COLUMNS_KEY, next) } catch { /* private mode */ }
  }
  useEffect(() => {
    let cancelled = false
    setLoading(true); setLoadError(null); setFormOpen(false); setDeleteOpen(false); setImportOpen(false)
    const load = async () => {
      const [result, enums] = placeId
        ? await Promise.all([api.get(`/api/places/${encodeURIComponent(placeId)}`), api.get('/api/places/categories')])
        : [await api.get('/api/places'), null]
      if (cancelled) return
      if (!result.ok || (enums && !enums.ok)) setLoadError(!result.ok ? result : enums)
      else setData({ places: [], place: null, comments: [], ...result, ...(enums || {}) })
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
    setDeleteOpen(false); showToast(t('places.deleted')); navigate(`/places/c/${data.place.category}`)
  }
  const groups = groupPlaces(data.places, data.categories, data.cuisines)
  const group = groups.find(g => g.slug === section)
  const back = data.place && !pending && !loadError ? { to: `/places/c/${data.place.category}`, label: `places.cat.${data.place.category}` } : { to: '/places', label: 'nav.places' }
  return <div className="pl-page page-shell">
    <Toast toast={toast} />
    <header className="pl-header page-head">
      {placeId && <Link to={back.to} className="btn btn-secondary back-on-desktop">{t('shell.backTo', { page: t(back.label) })}</Link>}
      {!placeId && <h1 className="page-title">{t(title)}</h1>}
      {!pending && !loadError && <div className="pl-actions">
        {canWrite && <>
          {!placeId && (!section || known === 'restaurant') && <button type="button" className="btn btn-outline-secondary" onClick={() => setImportOpen(true)}>{t('places.import.open')}</button>}
          <button type="button" className="btn btn-primary pl-write" onClick={() => setFormOpen(true)}>{t(placeId ? 'common.edit' : 'places.add')}</button>
          {placeId && <button type="button" className="btn btn-danger pl-delete" onClick={() => setDeleteOpen(true)}>{t('common.delete')}</button>}
        </>}
        {group?.cuisines.length > 0 && <button type="button" className="btn btn-outline-secondary pl-columns"
          aria-label={t(columns === 2 ? 'places.oneColumn' : 'places.twoColumns')} onClick={switchColumns}>
          {columns === 2 ? <StretchHorizontal size={20} strokeWidth={1.75} aria-hidden="true" /> : <LayoutGrid size={20} strokeWidth={1.75} aria-hidden="true" />}
        </button>}
      </div>}
    </header>
    {pending ? <p className="pl-empty" role="status">{t('common.loading')}</p>
      : loadError ? <div className="pl-empty" role="alert">
        <p>{loadError.status === 404 ? t('places.notFound') : errText(loadError, t)}</p>
        {!placeId && <button className="btn btn-secondary" onClick={() => setReload(n => n + 1)}>{t('common.retry')}</button>}
      </div>
      : placeId ? <>
        <PlaceDetail key={data.place.category} place={data.place} />
        <PlaceComments place={data.place} weights={data.rating_weights} comments={data.comments} showToast={showToast} onChange={result => setData(prev => ({ ...prev, ...result }))} />
      </>
      : !(section ? group : groups.length) ? <p className="pl-empty">{t('places.empty')}</p>
      : section ? <Section group={group} columns={columns} /> : <Sections groups={groups} />}
    {canWrite && !pending && formOpen && <Modal title={t(placeId ? 'places.edit' : 'places.add')} size="modal-lg" onClose={closeForm}>
      {({ titleId }) => <>
        <div className="modal-header"><h2 id={titleId} className="modal-title">{t(placeId ? 'places.edit' : 'places.add')}</h2>
          <button type="button" className="btn-close" aria-label={t('common.close')} disabled={busy} onClick={closeForm} />
        </div>
        <div className="modal-body"><PlaceForm initial={placeId ? data.place : null} category={known} categories={data.categories} cuisines={data.cuisines} weights={data.rating_weights}
          busy={busy} onSubmit={save} onCancel={closeForm} /></div>
      </>}
    </Modal>}
    {canWrite && !pending && importOpen && <PlacesImport onClose={added => { setImportOpen(false); if (added) setReload(n => n + 1) }} />}
    {canWrite && !pending && deleteOpen && <ConfirmDialog title={t('places.deleteTitle')} message={t('places.deleteBody')}
      itemName={data.place.title} busy={busy} onConfirm={remove} onClose={() => setDeleteOpen(false)} />}
  </div>
}
