import React, { useState, useEffect, useCallback } from 'react'
import { useParams, useNavigate, Link, useLocation } from 'react-router-dom'
import { api } from '../api'
import AddFriendButton from '../components/AddFriendButton'
import { useAuth } from '../App'
import HandLoader from '../components/HandLoader'
import { TabBar, Toast, useToast } from '../components/ModuleShell'
import ReportMenu from '../components/ReportMenu'
import { fmtDateJoin } from '../utils'
import ReviewComposer from '../components/ReviewComposer'
import Cat from '../components/CatArt'
import ZodiacPill from '../components/ZodiacPill'
import ProfileListings from '../components/ProfileListings'
import ProfileListingDetail from '../components/ProfileListingDetail'
import ShareButton from '../components/ShareButton'
import { useI18n, usePageTitle } from '../i18n'
import { REVIEW_TAG_CODES, reviewTagLabel, categoryName, FALLBACK_CATEGORIES } from '../lib/marketEnums'
import { mbtiBadgeClass, mbtiLabel } from '../lib/mbti'

export default function UserProfile() {
  const { username }      = useParams()
  const { user: me }      = useAuth()
  const navigate          = useNavigate()
  const location          = useLocation()
  const { t, lang }       = useI18n()
  const isGuest           = !me
  const [profile, setProfile]   = useState(null)
  const pageTitle               = profile ? t('profile.pageTitle', { name: profile.display_name }) : ''
  usePageTitle(null, pageTitle)
  const [listings, setListings] = useState([])
  const [loading, setLoading]   = useState(true)
  const [notFound, setNotFound] = useState(false)
  const [mbti, setMbti]         = useState(null)
  const [pet, setPet]           = useState(null)      // {breed,name,stage,bond,touched_today} or null
  const [petting, setPetting]   = useState(false)
  const [petNote, setPetNote]   = useState('')

  const [tab, setTab] = useState('reviews')
  // Read-only detail for the card someone tapped (guests included).
  const [openListing, setOpenListing] = useState(null)
  const [categories, setCategories]   = useState(FALLBACK_CATEGORIES)
  const categoryLabel = useCallback((slug) => {
    const cat = categories.find(c => c.slug === slug)
    return cat ? categoryName(cat, lang, t) : (slug || '')
  }, [categories, lang, t])

  // Reviews
  const [reviewsData, setReviewsData] = useState(null)     // {avg,count,reviews}
  const [pendingDeals, setPendingDeals] = useState([])     // own pending reviews about THIS profile
  const [rateFor, setRateFor]           = useState(null)   // pending deal being rated

  // Wall
  const [wall, setWall]       = useState([])
  const [wallDraft, setDraft] = useState('')
  const [wallSaving, setWallSaving] = useState(false)
  const [wallErr, setWallErr] = useState('')
  const [toast, showToast] = useToast()
  const [blockedByMe, setBlockedByMe] = useState(false)

  const loadReviews = useCallback(async () => {
    const r = await api.get(`/api/auth/users/${username}/reviews`)
    if (r.ok) setReviewsData({ avg: r.avg, count: r.count, reviews: r.reviews || [] })
  }, [username])

  // Whether I blocked this person: decides Block or Unblock in the menu.
  useEffect(() => {
    setBlockedByMe(false)
    if (!me || me.isGuest || me.username === username) return
    let live = true
    api.get('/api/moderation/blocks').then(r => {
      if (live && r.ok) setBlockedByMe((r.blocks || []).some(b => b.username === username))
    })
    return () => { live = false }
  }, [username, me?.username])

  const loadWall = useCallback(async () => {
    const r = await api.get(`/api/auth/users/${username}/wall`)
    if (r.ok) setWall(r.posts || [])
  }, [username])

  const loadPending = useCallback(async () => {
    // A guest has nothing to rate; skip the request so it never trips the
    // sign-up prompt from the global 401 handler.
    if (!me) { setPendingDeals([]); return }
    const r = await api.get('/api/market/deals/pending')
    if (r.ok) {
      setPendingDeals((r.deals || []).filter(d => d.counterpart?.username === username))
    }
  }, [me, username])

  const goSignIn = () => {
    const next = encodeURIComponent(location.pathname + location.search)
    navigate(`/login?next=${next}`)
  }

  useEffect(() => {
    setLoading(true)
    setNotFound(false)
    setMbti(null)
    const safe = p => p.catch(() => ({ ok: false }))
    Promise.all([
      safe(api.get(`/api/auth/users/${username}/public`)),
      safe(api.get(`/api/market/user/${username}`)),
      safe(api.get(`/api/mbti/user/${username}`)),
      safe(api.get('/api/market/categories')),
    ]).then(([u, l, m, c]) => {
      if (c && c.ok && Array.isArray(c.categories) && c.categories.length) setCategories(c.categories)
      if (!u || !u.ok || !u.user) { setNotFound(true); setLoading(false); return }
      setProfile(u.user)
      // Pet is in closed beta; the server already withholds the field from
      // other roles, but belt-and-braces: never render it unless the viewer
      // is horizon. See pet_controller.PET_CLOSED_BETA.
      setPet(me?.role === 'horizon' ? (u.user.pet || null) : null)
      if (l && l.ok) setListings(l.listings)
      if (m && m.ok && m.result) setMbti({ ...m.result, type_card: m.type_card })
      setLoading(false)
    })
    loadReviews()
    loadWall()
    loadPending()
  }, [username, loadReviews, loadWall, loadPending])

  async function submitReview(payload) {
    if (!rateFor) return
    const r = await api.post(`/api/market/deals/${rateFor.id}/review`, payload)
    if (r.ok) {
      setRateFor(null)
      loadReviews()
      loadPending()
      return true
    }
    return r.error || t('market.review.submitFailed')
  }

  async function submitWall(e) {
    e.preventDefault()
    setWallErr('')
    const content = wallDraft.trim()
    if (!content) { setWallErr(t('profile.wall.errEmpty')); return }
    setWallSaving(true)
    const r = await api.post(`/api/auth/users/${username}/wall`, { content })
    setWallSaving(false)
    if (r.ok) {
      setDraft('')
      loadWall()
    } else {
      setWallErr(r.error || t('profile.wall.errPost'))
    }
  }

  async function removeWall(id) {
    const r = await api.delete(`/api/auth/users/${username}/wall/${id}`)
    if (r.ok) loadWall()
  }

  async function touchPet() {
    if (petting || !pet || pet.touched_today) return
    setPetting(true)
    setPetNote('')
    const r = await api.post('/api/pet/pet', { username })
    setPetting(false)
    if (!r.ok) { setPetNote(r.error || t('profile.pet.failed')); return }
    setPet(r.pet)
    if (r.applied) setPetNote(r.xp_added ? t('profile.pet.xpDelta', { delta: r.xp_delta }) : '')
  }

  if (loading) return <HandLoader fullPage />

  if (notFound) return (
    <div className="container-fluid py-5 text-center text-muted">
      <i className="fas fa-user-slash fa-3x mb-3 d-block" style={{ opacity: 0.25 }} />
      <p>{t('profile.notFound')}</p>
      <button className="btn btn-outline-secondary btn-sm" onClick={() => navigate(-1)}>
        <i className="fas fa-arrow-left me-1" aria-hidden="true" />{t('profile.goBack')}
      </button>
    </div>
  )

  const isMe   = me?.username === username
  const openListings = listings.filter(l => l.status !== 'sold')
  const soldListings = listings.filter(l => l.status === 'sold')
  const rating = reviewsData && reviewsData.count > 0
    ? { avg: reviewsData.avg.toFixed(1), count: reviewsData.count }
    : null

  return (
    <div className="container-fluid py-4" style={{ maxWidth: 960 }}>

      {/* ── Profile header ─────────────────────────────────────────── */}
      <div className="card p-4 mb-4">
        <div className="d-flex align-items-center gap-3 flex-wrap">

          {profile.avatar_url ? (
            <img
              src={profile.avatar_url}
              alt={profile.display_name}
              className="rounded-circle flex-shrink-0"
              style={{ width: 72, height: 72, objectFit: 'cover' }}
            />
          ) : (
            <div
              className="rounded-circle d-flex align-items-center justify-content-center flex-shrink-0"
              style={{
                width: 72, height: 72,
                background: 'var(--accent-soft)', color: 'var(--accent-text)',
                fontSize: '1.8rem', fontWeight: 700,
              }}
            >
              {profile.display_name?.[0]?.toUpperCase() || '?'}
            </div>
          )}

          <div className="flex-grow-1" style={{ minWidth: 0 }}>
            <div className="d-flex align-items-center gap-2 flex-wrap">
              <h5 className="mb-0 fw-bold">{profile.display_name}</h5>
              {profile.level_name && (
                <span className="xp-level xp-level--sm" title={t('profile.levelTitle', { level: profile.level })}>
                  <span className="xp-level__lv">Lv.{profile.level}</span>{profile.level_name}
                </span>
              )}
              {profile.hidden_tag && (
                <span className="xp-native" title={t('profile.nativeTitle')}>{profile.hidden_tag}</span>
              )}
              {mbti && (
                <Link to="/mbti" className={`mbti-badge mbti-badge--sm text-decoration-none ${mbtiBadgeClass(mbti.type)}`}
                      title={mbti.type_card?.nick || mbti.type}>
                  {mbtiLabel(mbti)}
                </Link>
              )}
              {profile.zodiac && <ZodiacPill zodiac={profile.zodiac} small />}
              {rating && (
                <span
                  className="badge rounded-pill"
                  style={{
                    background: '#f5efe3', color: '#6b5a2a',
                    border: '1px solid #e3d8be', fontWeight: 600,
                  }}
                  title={t('profile.marketReviewsTitle')}
                >
                  <i className="fas fa-star me-1" style={{ color: '#d6a73a' }} aria-hidden="true" />
                  {rating.avg} · {t('profile.ratingCount', { count: rating.count })}
                </span>
              )}
            </div>
            {profile.bio && (
              <div
                className="text-muted mt-1"
                style={{
                  fontSize: '.85rem',
                  display: '-webkit-box',
                  WebkitBoxOrient: 'vertical',
                  WebkitLineClamp: 2,
                  overflow: 'hidden',
                  whiteSpace: 'pre-wrap',
                  wordBreak: 'break-word',
                }}
              >
                {profile.bio}
              </div>
            )}
          </div>

          <div className="d-flex gap-2 flex-wrap flex-shrink-0">
            {me && !isMe && <AddFriendButton key={username} username={username} />}
            {isMe && (
              <button className="btn btn-outline-secondary btn-sm" onClick={() => navigate('/profile')}>
                <i className="fas fa-pen me-1" aria-hidden="true" />{t('profile.editProfile')}
              </button>
            )}
            <ShareButton path={`/u/${username}`} name={pageTitle} />
            <ReportMenu
              target={{ type: 'user', id: username }}
              owner={username}
              ownerName={profile.display_name || username}
              blocked={blockedByMe}
              onDone={showToast}
              onBlockChange={(_, on) => setBlockedByMe(on)}
            />
          </div>
        </div>

        {isGuest && (
          <div
            className="mt-3 d-flex align-items-center justify-content-between gap-2 flex-wrap"
            style={{
              background: '#fbf6ec', border: '1px solid #e3d8be',
              borderRadius: 8, padding: '8px 12px',
            }}
          >
            <span className="small text-muted">
              <i className="fas fa-lock me-1" aria-hidden="true" />
              {t('profile.signInPrompt', { name: profile.display_name })}
            </span>
            <button
              type="button"
              className="btn btn-primary btn-sm"
              onClick={goSignIn}
            >
              {t('profile.signIn')}
            </button>
          </div>
        )}
      </div>

      {/* ── The cat ───────────────────────────────────────────────── */}
      {pet && (
        <div className="pet-visit card mb-4">
          <span className="pet-visit__art"><Cat breed={pet.breed} stage={pet.stage} size={96} title={pet.name} /></span>
          <div className="pet-visit__body">
            <div className="pet-visit__name">
              {pet.name}
              <span className="pet-pill pet-pill--sm">{pet.stage_en} · {pet.stage_zh}</span>
            </div>
            <div className="pet-visit__breed">{pet.breed_en} · {pet.breed_zh}</div>
            {petNote && <div className="pet-visit__note" role="status">{petNote}</div>}
          </div>
          {!isMe && (
            <button
              type="button"
              className={'pet-touch' + (pet.touched_today ? ' is-done' : '')}
              disabled={petting || pet.touched_today}
              onClick={touchPet}
            >
              <i className="fas fa-hand" aria-hidden="true" />
              <span>{pet.touched_today ? t('profile.pet.pettedToday') : t('profile.pet.petIt')}</span>
            </button>
          )}
        </div>
      )}

      {profile.contact && (
        <section className='card p-4 mb-4' aria-label={t('profile.contact.title')}>
          <h6 className='fw-semibold'>{t('profile.contact.title')}</h6>
          <dl className='mb-0' style={{ overflowWrap: 'anywhere' }}>
            {[['phone', 'profile.contact.phone'], ['wechat', 'profile.contact.wechat'], ['address', 'profile.contact.address'], ['address2', 'profile.contact.apartment'], ['postal_code', 'profile.contact.postalCode']]
              .filter(([key]) => profile.contact[key]).map(([key, labelKey]) => (
                <React.Fragment key={key}><dt>{t(labelKey)}</dt><dd>{profile.contact[key]}</dd></React.Fragment>
              ))}
          </dl>
        </section>
      )}

      {/* ── Listings (active + reserved) and Sold ───────────────────────
          Two always-open groups rather than one grid: an offer and a track
          record are different things to a visitor, and a Sold heading with
          its own count says "this person has actually traded" at a glance.
          The server sends active/reserved first and sold last; paused and
          removed never arrive. Sold cards keep the Market Sold mask. */}
      <section aria-labelledby="profile-listings-h" data-profile-section="listings">
        <div className="d-flex align-items-center gap-2 mb-3">
          <h6
            id="profile-listings-h"
            className="fw-semibold text-muted text-uppercase mb-0"
            style={{ fontSize: '.75rem', letterSpacing: '.08em' }}
          >
            {t('profile.listings')}
          </h6>
          <span className="badge text-bg-secondary tnum" style={{ fontSize: '.7rem' }} data-profile-count>
            {openListings.length}
          </span>
        </div>
        <ProfileListings listings={openListings} isMe={isMe} onOpen={setOpenListing} categoryLabel={categoryLabel} />
      </section>

      <section aria-labelledby="profile-sold-h" className="mt-4" data-profile-section="sold">
        <div className="d-flex align-items-center gap-2 mb-3">
          <h6
            id="profile-sold-h"
            className="fw-semibold text-muted text-uppercase mb-0"
            style={{ fontSize: '.75rem', letterSpacing: '.08em' }}
          >
            {t('profile.sold')}
          </h6>
          <span className="badge text-bg-secondary tnum" style={{ fontSize: '.7rem' }} data-profile-count>
            {soldListings.length}
          </span>
        </div>
        {soldListings.length > 0 ? (
          <ProfileListings listings={soldListings} isMe={isMe} onOpen={setOpenListing} categoryLabel={categoryLabel} />
        ) : (
          <div className="text-muted small py-2" data-profile-empty="sold">{t('profile.noSold')}</div>
        )}
      </section>

      {openListing && (
        <ProfileListingDetail
          listing={openListing}
          categoryLabel={categoryLabel}
          onClose={() => setOpenListing(null)}
        />
      )}

      {/* ── Reviews + Wall ─────────────────────────────────────────── */}
      <div className="card p-3 mt-4">
        <TabBar name="user-tab" label={profile?.display_name || username} value={tab} onChange={setTab} className="mb-3" tabs={[
          { key: 'reviews', icon: 'fa-star', label: rating ? t('profile.tabs.reviewsWithCount', { count: rating.count }) : t('profile.tabs.reviews') },
          { key: 'wall', icon: 'fa-comment-dots', label: wall.length ? t('profile.tabs.wallWithCount', { count: wall.length }) : t('profile.tabs.wall') },
        ]} />

        {tab === 'reviews' && (
          <div>
            {pendingDeals.length > 0 && (
              <div className="mb-3 p-3" style={{
                background: '#fbf6ec', border: '1px solid #e3d8be', borderRadius: 10,
              }}>
                <div className="fw-semibold small mb-2">
                  <i className="fas fa-pen-to-square me-1" aria-hidden="true" />
                  {t('profile.reviews.pendingHead')}
                </div>
                {pendingDeals.map(d => (
                  <div key={d.id} className="d-flex align-items-center justify-content-between gap-2 py-1">
                    <span className="small" style={{ minWidth: 0, flex: 1 }}>
                      <i className="fas fa-box me-1 text-muted" aria-hidden="true" />
                      {d.listing_title || d.listing_id}
                    </span>
                    <button
                      className="btn btn-primary btn-sm"
                      onClick={() => setRateFor(d)}
                    >
                      {t('profile.reviews.rateCta')}
                    </button>
                  </div>
                ))}
              </div>
            )}

            {rateFor && (
              <ReviewComposer
                deal={rateFor}
                tags={REVIEW_TAG_CODES}
                onCancel={() => setRateFor(null)}
                onSubmit={submitReview}
              />
            )}

            {!reviewsData || reviewsData.count === 0 ? (
              <div className="text-center text-muted py-3 small">
                {t('profile.reviews.empty')}
              </div>
            ) : (
              <div className="d-flex flex-column gap-2">
                <div className="small text-muted">
                  {t('profile.reviews.summary', { avg: rating.avg, count: rating.count })}
                </div>
                {reviewsData.reviews.map(r => (
                  <ReviewItem key={r.id} review={r} onNote={showToast} />
                ))}
              </div>
            )}
          </div>
        )}

        {tab === 'wall' && (
          <div>
            {isGuest && (
              <div className="small text-muted mb-2">
                <i className="fas fa-lock me-1" aria-hidden="true" />
                <button type="button" className="btn btn-link btn-sm p-0 align-baseline" onClick={goSignIn}>
                  {t('profile.wall.guest')}
                </button>
              </div>
            )}
            {me && !isMe && (
              <form className="mb-3" onSubmit={submitWall}>
                <textarea
                  className="form-control"
                  rows={2}
                  maxLength={200}
                  placeholder={t('profile.wall.placeholder', { name: profile.display_name })}
                  value={wallDraft}
                  onChange={e => setDraft(e.target.value)}
                />
                <div className="d-flex align-items-center justify-content-between mt-2 gap-2">
                  <span className="small text-muted">{wallDraft.length}/200</span>
                  {wallErr && <span className="small text-danger flex-grow-1 text-center">{wallErr}</span>}
                  <button className="btn btn-primary btn-sm" disabled={wallSaving || !wallDraft.trim()}>
                    {wallSaving ? t('profile.wall.sending') : t('profile.wall.post')}
                  </button>
                </div>
              </form>
            )}
            {isMe && (
              <div className="small text-muted mb-2">
                {t('profile.wall.mine')}
              </div>
            )}

            {wall.length === 0 ? (
              <div className="text-center text-muted py-3 small">
                {t('profile.wall.empty')}
              </div>
            ) : (
              <div className="d-flex flex-column gap-2">
                {wall.map(p => (
                  <WallItem
                    key={p.id}
                    post={p}
                    canDelete={!!me && (me.username === p.author || me.role === 'admin')}
                    onDelete={() => removeWall(p.id)}
                    onNote={showToast}
                  />
                ))}
              </div>
            )}
          </div>
        )}
      </div>
      <Toast toast={toast} />
    </div>
  )
}

function ReviewItem({ review, onNote }) {
  const { t } = useI18n()
  // Codes from the server; rows written before the code migration may still
  // arrive as Chinese text and reviewTagLabel maps those too.
  const tags = Array.isArray(review.tags) ? review.tags : []
  if (review.hidden) {
    return (
      <div className="p-2 rounded" style={{ background: '#faf7f0', border: '1px solid #ece3cf' }}>
        <div className="d-flex align-items-center justify-content-between">
          <span className="small text-muted">
            <i className="fas fa-eye-slash me-1" aria-hidden="true" />
            {t('profile.reviews.hiddenHead')}
            <span className="ms-1" style={{ opacity: .7 }}>· {t('profile.reviews.hiddenHint')}</span>
          </span>
          <span className="small text-muted">{fmtDateJoin(review.created_at)}</span>
        </div>
      </div>
    )
  }
  return (
    <div className="p-2 rounded" style={{ background: '#fff', border: '1px solid var(--border-soft, #e8e2d4)' }}>
      <div className="d-flex align-items-center justify-content-between">
        <div className="d-flex align-items-center gap-2">
          <span className="fw-semibold small">
            {review.from_display || review.from_user}
          </span>
          <span className="small" style={{ color: '#d6a73a' }}>
            {'★'.repeat(review.rating)}
            <span style={{ color: '#ddd' }}>{'★'.repeat(5 - review.rating)}</span>
          </span>
        </div>
        <div className="d-flex align-items-center gap-2">
          <span className="small text-muted">{fmtDateJoin(review.created_at)}</span>
          <ReportMenu target={{ type: 'review', id: review.id }} owner={review.from_user}
                      ownerName={review.from_display || review.from_user} onDone={onNote} />
        </div>
      </div>
      {review.listing_title && (
        <div className="small text-muted mt-1">
          <i className="fas fa-box me-1" aria-hidden="true" />{review.listing_title}
        </div>
      )}
      {tags.length > 0 && (
        <div className="d-flex gap-1 flex-wrap mt-1">
          {tags.map(tag => (
            <span key={tag} className="badge text-bg-light border" style={{ fontWeight: 500 }}>{reviewTagLabel(t, tag)}</span>
          ))}
        </div>
      )}
      {review.note && <div className="small mt-1" style={{ whiteSpace: 'pre-wrap' }}>{review.note}</div>}
    </div>
  )
}

function WallDeleteButton({ onDelete }) {
  const { t } = useI18n()
  const label = t('profile.wall.deleteAria')
  return (
    <button
      className="btn btn-link btn-sm p-0 text-danger"
      onClick={onDelete}
      aria-label={label}
      title={label}
    >
      <i className="fas fa-trash" aria-hidden="true" />
    </button>
  )
}

function WallItem({ post, canDelete, onDelete, onNote }) {
  return (
    <div className="p-2 rounded d-flex gap-2" style={{ background: '#fff', border: '1px solid var(--border-soft, #e8e2d4)' }}>
      {post.author_avatar
        ? <img src={post.author_avatar} alt="" width={32} height={32} style={{ borderRadius: '50%', objectFit: 'cover', flexShrink: 0 }} />
        : <span style={{
            width: 32, height: 32, borderRadius: '50%', background: '#f0ead8',
            display: 'inline-flex', alignItems: 'center', justifyContent: 'center',
            color: '#9a8b60', flexShrink: 0,
          }}><i className="fas fa-user" aria-hidden="true" /></span>
      }
      <div className="flex-grow-1" style={{ minWidth: 0 }}>
        <div className="d-flex align-items-center justify-content-between gap-2">
          <Link to={`/u/${post.author}`} className="fw-semibold small text-decoration-none">
            {post.author_display || post.author}
          </Link>
          <div className="d-flex align-items-center gap-2">
            <span className="small text-muted">{fmtDateJoin(post.created_at)}</span>
            <ReportMenu target={{ type: 'wall_post', id: post.id }} owner={post.author}
                        ownerName={post.author_display || post.author} onDone={onNote} />
            {canDelete && (
              <WallDeleteButton onDelete={onDelete} />
            )}
          </div>
        </div>
        <div className="small mt-1" style={{ whiteSpace: 'pre-wrap', wordBreak: 'break-word' }}>
          {post.content}
        </div>
      </div>
    </div>
  )
}
