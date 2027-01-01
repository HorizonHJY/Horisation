import React, { useEffect, useLayoutEffect, useState, useRef } from 'react'
import LegalLinks from '../components/LegalText'
import PageShell from '../components/PageShell'
import { TabBar } from '../components/ModuleShell'
import { Link, useLocation, useNavigate } from 'react-router-dom'
import { CircleAlert, ServerCog, UserCog } from 'lucide-react'
import { useAuth, useNotifications } from '../App'
import { api } from '../api'
import { useLoading } from '../components/LoadingOverlay'
import ImageCropModal from '../components/ImageCropModal'
import { useI18n } from '../i18n'
import { nameForMe } from '../lib/friendName'
import { isNativeApp } from '../lib/platform'
import { validatePassword } from '../utils'
import PushToggle from '../components/PushToggle'
import DisplaySettings from '../components/DisplaySettings'
import XpGuide from '../components/XpGuide'
import ZodiacPill from '../components/ZodiacPill'
import { mbtiBadgeClass, mbtiLabel } from '../lib/mbti'
import { shownVersion, sortReleasesDesc, summaryOf } from '../lib/release'
import { currentAsset, latestAsset, buildIdOf, refreshApp } from '../components/UpdatePrompt'
import './Profile.css'

// Injected by vite.config.js from the repo-root release.json.
const BUILD_VERSION = typeof __APP_VERSION__ === 'string' ? __APP_VERSION__ : 'dev'

const TABS = [
  { key: 'Account', labelKey: 'profile.tabs.account' },
  { key: 'Contact', labelKey: 'profile.tabs.contact' },
  { key: 'System',  labelKey: 'profile.tabs.system' },
]
const ADMIN_TAB = { key: 'Admin', labelKey: 'nav.admin' }   // web only: the app ships without the admin pages
const ADMIN_PAGES = [
  ['/admin',        'nav.userManagement', UserCog],
  ['/admin/system', 'nav.system',         ServerCog],
]

// Keep in sync with Backend/Controller/market_db.py :: GENDERS.
const GENDERS = [
  ['',            'profile.gender.notSet'],
  ['male',        'profile.gender.male'],
  ['female',      'profile.gender.female'],
  ['nonbinary',   'profile.gender.nonbinary'],
  ['undisclosed', 'profile.gender.undisclosed'],
]

// Today as YYYY-MM-DD in local time, the upper bound of the birthday input.
const todayISO = () => {
  const d = new Date()
  return `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, '0')}-${String(d.getDate()).padStart(2, '0')}`
}

const VISIBILITY = [
  ['public',   'profile.visibility.public',   'profile.visibility.publicHint'],
  ['selected', 'profile.visibility.selected', 'profile.visibility.selectedHint'],
  ['private',  'profile.visibility.private',  'profile.visibility.privateHint'],
]

// Keep this list in sync with Backend/Controller/auth_controller.py :: AVATAR_PRESETS
// and the SVG files in public/avatars/.
const AVATAR_PRESETS = ['fox', 'cat', 'bear', 'bunny', 'owl', 'fish', 'leaf', 'moon', 'bloom', 'star']
  .map(id => ({ id, labelKey: `profile.avatar.${id}` }))

function pickLevelName(xp, lang, which = 'current') {
  const en = which === 'next' ? xp.next_level_name_en : xp.level_name_en
  const zh = which === 'next' ? xp.next_level_name    : xp.level_name
  return lang === 'en' ? (en || zh || '') : (zh || en || '')
}

/** The level bar under the profile header: total XP, a bar, and the gap to
 *  the next title. At max level the bar is full and there is no gap line.
 *  The ! opens the same guide as the farm shop. */
function XpProgress({ xp }) {
  const { t, lang, fmt } = useI18n()
  const [guide, setGuide] = useState(false)
  const full = xp.next_xp == null
  const pct  = Math.round((full ? 1 : xp.progress) * 100)
  const gap  = full ? 0 : Math.max(0, xp.next_xp - xp.xp)
  const nextName = pickLevelName(xp, lang, 'next')
  const xpNum  = fmt.number(xp.xp)
  const gapNum = fmt.number(gap)
  const nextXpNum = full ? '' : fmt.number(xp.next_xp)
  return (
    <div className='xp-card'>
      <div className='xp-card__row'>
        <span><span className='xp-card__total'>{xpNum}</span> {t('profile.xp.suffix')}
          {xp.levels && <button type='button' className='xp-card__guide' aria-label={t('farm.xpGuide.open')} onClick={() => setGuide(true)}><CircleAlert size={16} aria-hidden='true' /></button>}</span>
        <span>{full ? t('profile.xp.maxLevel') : t('profile.xp.nextLevel', { name: nextName, xp: nextXpNum })}</span>
      </div>
      <div
        className={'xp-bar' + (full ? ' xp-bar--full' : '')}
        role='progressbar'
        aria-valuemin={0} aria-valuemax={100} aria-valuenow={pct}
        aria-label={full ? t('profile.xp.maxLevel') : t('profile.xp.distanceAria', { name: nextName, gap: gapNum })}
      >
        <div className='xp-bar__fill' style={{ width: `${pct}%` }} />
      </div>
      <div className='xp-card__hint'>
        {full
          ? <>{t('profile.xp.maxHint')}</>
          : <>{t('profile.xp.gapHintPrefix')}<strong>{gapNum}</strong>{t('profile.xp.gapHintSuffix')}</>}
        {xp.streak_days > 0 && <> · {t('profile.xp.streak', { count: xp.streak_days, n: fmt.number(xp.streak_days) })}</>}
      </div>
      {guide && <XpGuide level={xp.level} levels={xp.levels} sources={xp.xp_sources} onClose={() => setGuide(false)} />}
    </div>
  )
}

const RECENT_RELEASES = 3

/** Version + "Check for updates". The number is the newest row of the
 *  version history (`/api/version`, what System → Version shows); the build's
 *  own number stands in while that loads or if it fails. The check compares
 *  the entry script this page runs with the one in a fresh index.html — the
 *  same test UpdatePrompt makes on its own timer — but on demand, with the
 *  answer shown in place. Below it, what the three newest releases changed;
 *  a check reads that list again, so a release found by the check is in it. */
function AppVersionCard() {
  const { t, lang, fmt } = useI18n()
  const [state, setState] = useState('idle')   // idle | checking | latest | available | unknown
  const [busy, setBusy] = useState(false)
  const [version, setVersion] = useState(BUILD_VERSION)
  const [releases, setReleases] = useState([])
  const build = buildIdOf(currentAsset())

  // Extra reading, not a function: if it fails the section stays as it was.
  const loadReleases = async () => {
    const res = await api.get(`/api/version/history?limit=${RECENT_RELEASES}`)
    if (res?.ok) setReleases(sortReleasesDesc(res.releases).slice(0, RECENT_RELEASES))
  }

  useEffect(() => {
    let cancelled = false
    api.get('/api/version')
      .then(res => { if (!cancelled) setVersion(shownVersion(res, BUILD_VERSION)) })
      .catch(() => {})   // api.get does not throw; if it ever does, the build's number stays
    loadReleases()
    return () => { cancelled = true }
  }, [])

  const check = async () => {
    setState('checking')
    loadReleases()
    const mine = currentAsset()
    const latest = await latestAsset()
    if (!mine || !latest) return setState('unknown')
    setState(latest === mine ? 'latest' : 'available')
  }

  const refresh = async () => { setBusy(true); await refreshApp() }

  return (
    <section className='card p-4' aria-labelledby='version-title'>
      <h6 id='version-title' className='fw-semibold mb-3'>{t('profile.version.title')}</h6>
      <div className='version-row'>
        <div>
          <div className='fw-medium' data-testid='app-version'>Arch Bay {version}</div>
          <div className='small text-muted'>{build ? t('profile.version.build', { build }) : t('profile.version.devBuild')}</div>
        </div>
        {state === 'available' ? (
          <button type='button' className='btn btn-primary' onClick={refresh} disabled={busy}>
            {busy ? t('profile.version.refreshing') : t('profile.version.refreshNow')}
          </button>
        ) : (
          <button type='button' className='btn btn-outline-secondary' onClick={check} disabled={state === 'checking'}>
            {state === 'checking' ? t('profile.version.checking') : t('profile.version.check')}
          </button>
        )}
      </div>
      <div className='small mt-2' role='status'>
        {state === 'latest'    && <span className='text-muted'>{t('profile.version.latest')}</span>}
        {state === 'available' && <span>{t('profile.version.available')}</span>}
        {state === 'unknown'   && <span className='text-muted'>{t('profile.version.unknown')}</span>}
      </div>
      {releases.length > 0 && (
        <div className='release-notes'>
          <h6 id='release-notes-title' className='release-notes__title'>{t('profile.version.recent')}</h6>
          <ol className='release-notes__list' aria-labelledby='release-notes-title' data-testid='release-notes'>
            {releases.map(r => (
              <li key={r.version} className='release-notes__item'>
                <div className='release-notes__head'>
                  <span className='release-notes__version'>{r.version}</span>
                  <time className='release-notes__date' dateTime={r.released_at}>{fmt.date(r.released_at)}</time>
                </div>
                {summaryOf(r, lang) && <p className='release-notes__text'>{summaryOf(r, lang)}</p>}
              </li>
            ))}
          </ol>
        </div>
      )}
    </section>
  )
}

/** One person in the access lists: avatar (or initial), name, @handle. */
function PersonChip({ person }) {
  const { t } = useI18n()
  return (
    <span className='contact-access__person'>
      {person.avatar_url
        ? <img src={person.avatar_url} alt='' width='32' height='32' className='contact-access__avatar' />
        : <span className='contact-access__avatar contact-access__avatar--initial' aria-hidden='true'>{nameForMe(person)?.[0]?.toUpperCase()}</span>}
      <span className='contact-access__name'>
        <span className='fw-medium'>{nameForMe(person) || t('common.member')}</span>
        {person.stale && <span className='text-muted small'> · {t('profile.contact.noLongerFriend')}</span>}
      </span>
    </span>
  )
}

const ROLE_COLORS = {
  horizon: 'role-horizon', horizonadmin: 'role-horizonadmin',
  vip1: 'role-vip1', vip2: 'role-vip2', vip3: 'role-vip3', user: 'role-user',
}

export default function Profile() {
  const { withLoading } = useLoading()
  const { user, login, logout } = useAuth()
  const { t, lang, fmt } = useI18n()
  const navigate = useNavigate()
  const isAdmin = !isNativeApp() && user?.role_info?.permissions?.includes('admin')
  const tabs = isAdmin ? [...TABS, ADMIN_TAB] : TABS

  // The tab lives in the address (#contact, #admin): the Friends page links to
  // one, and Back from an admin page returns to the tab it was opened from.
  const { search, hash } = useLocation()
  const tab = tabs.find(({ key }) => '#' + key.toLowerCase() === hash)?.key ?? 'Account'
  const openTab = (key) => navigate({ search, hash: key.toLowerCase() }, { replace: true })
  const [settings, setSettings] = useState(null)
  const [settingsError, setSettingsError] = useState('')
  const [friends, setFriends] = useState([])
  const [friendsError, setFriendsError] = useState('')
  const [privacy, setPrivacy] = useState({ contact_visibility: 'private', allowed: [] })
  const [savingSettings, setSavingSettings] = useState(false)
  const [nameForm, setNameForm]     = useState({ display_name: user?.display_name ?? '', email: user?.email ?? '', bio: user?.bio ?? '', gender: user?.gender ?? '', birthday: user?.birthday ?? '' })
  const [passForm, setPassForm]     = useState({ current_password: '', new_password: '', confirm: '' })
  const [contactForm, setContactForm]     = useState({ phone: user?.phone ?? '', wechat: user?.wechat ?? '', address: user?.address ?? '', address2: user?.address2 ?? '', postal_code: user?.postal_code ?? '' })
  const [savingName, setSavingName] = useState(false)
  const [savingPass, setSavingPass] = useState(false)
  const [showPass, setShowPass] = useState(false)
  const [badgeOpen, setBadgeOpen] = useState(false)
  const [uploadingAvatar, setUploadingAvatar] = useState(false)
  const [avatarPreview, setAvatarPreview] = useState(null)
  const [avatarFile, setAvatarFile] = useState(null)       // cropped, waiting for Upload
  const [avatarCropSource, setAvatarCropSource] = useState(null)
  const [avatarOpen, setAvatarOpen] = useState(false)
  const [savingPreset, setSavingPreset] = useState(null)   // preset id while saving
  const [msg, setMsg] = useState(null)
  const fileRef = useRef()
  const avatarBtnRef = useRef(null)
  const avatarPanelRef = useRef(null)
  const contactSectionRef = useRef(null)
  const [mbti, setMbti] = useState(null)
  const [mbtiState, setMbtiState] = useState('loading')  // loading | ok | empty | error
  const [savingWear, setSavingWear] = useState(false)
  const [savingZodiac, setSavingZodiac] = useState(false)
  const [wearError, setWearError] = useState(null)
  const badgeBtnRef = useRef(null)
  const badgePanelRef = useRef(null)
  const [xp, setXp] = useState(null)   // GET /api/auth/xp; null until it lands or if it fails

  useEffect(() => {
    let cancelled = false
    api.get('/api/auth/xp').then(d => { if (!cancelled && d.ok) setXp(d) })
    return () => { cancelled = true }
  }, [])

  useEffect(() => {
    let cancelled = false
    api.get('/api/auth/me/settings').then(d => {
      if (cancelled) return
      if (!d.ok) { setSettingsError(d.error || t('profile.loadSettingsFailed')); return }
      setSettings(d)
      setContactForm(Object.fromEntries(['phone', 'wechat', 'address', 'address2', 'postal_code'].map(key => [key, d[key] || ''])))
      setPrivacy({ contact_visibility: d.contact_visibility, allowed: d.allowed })
    })
    api.get('/api/friends/list').then(d => {
      if (cancelled) return
      if (d.ok) setFriends(d.friends)
      else setFriendsError(d.error || t('profile.loadFriendsFailed'))
    })
    return () => { cancelled = true }
  }, [])

  const loadMbti = () => {
    setMbtiState('loading')
    api.get('/api/mbti/me')
      .then(d => {
        if (d.ok && d.result) {
          setMbti({ ...d.result, type_card: d.type_card })
          setMbtiState('ok')
        } else {
          setMbtiState('empty')
        }
      })
      .catch(() => setMbtiState('error'))
  }

  useEffect(() => { loadMbti() }, [])

  // Jumping here from the Friends page (#contact) should land the eye on
  // the phone / WeChat fields, not on the avatar at the top.
  useEffect(() => {
    if (hash !== '#contact') return
    const t = setTimeout(() => {
      contactSectionRef.current?.scrollIntoView({ behavior: 'smooth', block: 'start' })
    }, 50)
    return () => clearTimeout(t)
  }, [])

  const contactEmpty = !(contactForm.phone || '').trim() && !(contactForm.wechat || '').trim()
  const scrollToContact = () => {
    openTab('Contact')
    setTimeout(() => contactSectionRef.current?.scrollIntoView({ behavior: 'smooth', block: 'start' }), 0)
  }

  // Close the avatar picker on outside click / Escape; hand focus back.
  useEffect(() => {
    if (!avatarOpen) return
    const onDown = (e) => {
      if (avatarPanelRef.current?.contains(e.target)) return
      if (avatarBtnRef.current?.contains(e.target)) return
      setAvatarOpen(false)
    }
    const onKey = (e) => {
      if (e.key === 'Escape') {
        setAvatarOpen(false)
        avatarBtnRef.current?.focus()
      }
    }
    document.addEventListener('mousedown', onDown)
    document.addEventListener('keydown', onKey)
    return () => {
      document.removeEventListener('mousedown', onDown)
      document.removeEventListener('keydown', onKey)
    }
  }, [avatarOpen])

  // Close the picker on outside click / Escape, and hand focus back to the button.
  useEffect(() => {
    if (!badgeOpen) return
    const onDown = (e) => {
      if (badgePanelRef.current?.contains(e.target)) return
      if (badgeBtnRef.current?.contains(e.target)) return
      setBadgeOpen(false)
    }
    const onKey = (e) => {
      if (e.key === 'Escape') {
        setBadgeOpen(false)
        badgeBtnRef.current?.focus()
      }
    }
    document.addEventListener('mousedown', onDown)
    document.addEventListener('keydown', onKey)
    return () => {
      document.removeEventListener('mousedown', onDown)
      document.removeEventListener('keydown', onKey)
    }
  }, [badgeOpen])

  // Keep the panel inside the viewport. On a narrow screen the button sits far
  // enough right that a left-anchored 220px panel would run off the edge.
  useLayoutEffect(() => {
    const el = badgePanelRef.current
    if (!badgeOpen || !el) return
    el.style.transform = ''
    const r = el.getBoundingClientRect()
    const margin = 12
    const overRight = r.right - (window.innerWidth - margin)
    const overLeft = margin - r.left
    if (overRight > 0) el.style.transform = `translateX(${-overRight}px)`
    else if (overLeft > 0) el.style.transform = `translateX(${overLeft}px)`
  }, [badgeOpen, mbtiState])

  // Design decision: wearing a badge IS public. The column defaults to
  // 'friends' for rows created before this rule existed, and no UI ever let
  // anyone pick that value, so only 'public' counts as worn. That also keeps
  // what the owner sees in step with what visitors actually get.
  const worn = !!mbti && mbti.visibility === 'public'
  const zodiacWorn = !!user?.zodiac && user?.zodiac_visible !== false

  const toggleWear = async () => {
    if (!mbti || savingWear) return
    const next = worn ? 'private' : 'public'
    const previous = mbti.visibility
    setWearError(null)
    setSavingWear(true)
    setMbti(prev => ({ ...prev, visibility: next }))        // optimistic
    const d = await api.patch('/api/mbti/me/visibility', { visibility: next })
    setSavingWear(false)
    if (!d.ok) {
      setMbti(prev => ({ ...prev, visibility: previous }))  // roll back
      setWearError(d.error || t('profile.badges.saveFailed'))
      return
    }
    setBadgeOpen(false)
    flash(worn ? t('profile.badges.removed') : t('profile.badges.nowPublic'), 'success')
  }

  // Zodiac is a badge like MBTI: wear it from + Badges, remove it with the
  // small x on the pill. No separate checkbox under the birthday.
  const toggleZodiac = async () => {
    if (!user?.zodiac || savingZodiac) return
    const next = !zodiacWorn
    setSavingZodiac(true)
    const d = await api.put('/api/auth/profile', { zodiac_visible: next })
    setSavingZodiac(false)
    if (!d.ok) { flash(d.error || t('profile.badges.zodiacFailed'), 'danger'); return }
    login({ ...user, zodiac_visible: d.zodiac_visible !== false })
    setBadgeOpen(false)
    flash(next ? t('profile.badges.zodiacVisible') : t('profile.badges.zodiacHidden'))
  }

  const { contactRequests, dismissContactRequest } = useNotifications()
  const [answering, setAnswering] = useState(false)

  if (!user) return null

  const flash = (text, type = 'success') => {
    setMsg({ text, type })
    setTimeout(() => setMsg(null), 3000)
  }

  // ── Display name + email ───────────────────────────────────────────
  const saveAccount = async (e) => {
    e.preventDefault()
    if (savingName) return
    if (!nameForm.display_name.trim()) return flash(t('profile.account.nameRequired'), 'danger')
    setSavingName(true)
    const bioTrimmed = (nameForm.bio ?? '').slice(0, 120)
    const d = await withLoading(api.put('/api/auth/profile', {
      display_name: nameForm.display_name.trim(),
      email:        nameForm.email.trim(),
      bio:          bioTrimmed,
      gender:       nameForm.gender ?? '',
      birthday:     (nameForm.birthday ?? '').trim(),   // '' clears it
    }), { label: t('profile.account.saving') })
    setSavingName(false)
    if (d.ok) {
      flash(t('profile.account.saved'))
      login({
        ...user,
        display_name: nameForm.display_name.trim(),
        email:        nameForm.email.trim(),
        bio:          bioTrimmed,
        gender:       d.gender ?? nameForm.gender ?? '',
        birthday:     d.birthday ?? '',
        zodiac:       d.zodiac ?? null,
      })
    } else {
      flash(d.error, 'danger')
    }
  }

  // One save for the whole Contact tab: the fields, who may see them, and
  // the allowed list. The server clears `allowed` unless visibility is
  // 'selected'; sending [] in that case keeps the request honest about it.
  const saveContact = async (e) => {
    e.preventDefault()
    setSavingSettings(true)
    const payload = {
      ...contactForm,
      contact_visibility: privacy.contact_visibility,
      allowed: privacy.contact_visibility === 'selected' ? privacy.allowed : [],
    }
    const d = await api.patch('/api/auth/me/settings', payload)
    setSavingSettings(false)
    if (!d.ok) return flash(d.error || t('profile.contact.saveFailed'), 'danger')
    setSettings(d)
    setPrivacy({ contact_visibility: d.contact_visibility, allowed: d.allowed })
    login({ ...user, ...Object.fromEntries(['phone', 'wechat', 'address', 'address2', 'postal_code', 'contact_visibility'].map(key => [key, d[key]])) })
    flash(t('profile.contact.savedToast'))
  }

  // Adding someone to the list only means anything under Selected, so the
  // radio follows the click rather than leaving a list that does nothing.
  const allowFriend = (username) => setPrivacy(p => ({
    contact_visibility: 'selected',
    allowed: p.allowed.includes(username) ? p.allowed : [...p.allowed, username],
  }))
  const revokeFriend = (username) => setPrivacy(p => ({ ...p, allowed: p.allowed.filter(v => v !== username) }))

  // Someone waiting for an answer about my contact. Saying yes puts them on the
  // list on the server at once, so the copy being edited here follows.
  const answerContact = async (req, action) => {
    if (action === 'approve' && !settings?.phone && !settings?.wechat) {      // nothing to share yet
      flash(t('friends.contact.addFirstTitle'), 'warning')
      return document.getElementById('contact-phone')?.focus()
    }
    setAnswering(true)
    const d = await api.put(`/api/friends/contact/requests/${req.id}`, { action })
    setAnswering(false)
    if (!d.ok) return flash(d.error, 'danger')
    dismissContactRequest(req.id)
    if (action === 'approve') {
      setPrivacy(p => ({
        contact_visibility: p.contact_visibility === 'private' ? 'selected' : p.contact_visibility,
        allowed: p.allowed.includes(req.from_user) ? p.allowed : [...p.allowed, req.from_user],
      }))
      const saved = await api.get('/api/auth/me/settings')
      if (saved.ok) setSettings(saved)          // the "Saved:" line
    }
    flash(t(action === 'approve' ? 'friends.toast.contactShared' : 'friends.toast.requestDeclined'))
  }

  const friendByName = Object.fromEntries(friends.map(f => [f.username, f]))
  // Someone on the list who is no longer a friend still shows (by username)
  // so the owner can remove them; the server would reject them on save.
  const allowedPeople = privacy.allowed.map(u => friendByName[u] || { username: u, display_name: u, stale: true })
  const withoutAccess = friends.filter(f => !privacy.allowed.includes(f.username))

  // ── Password ───────────────────────────────────────────────────────
  const savePassword = async (e) => {
    e.preventDefault()
    if (passForm.new_password !== passForm.confirm)
      return flash(t('profile.password.mismatch'), 'danger')
    const pwErr = validatePassword(passForm.new_password)
    if (pwErr) return flash(t(pwErr), 'danger')
    setSavingPass(true)
    const d = await api.put('/api/auth/password', {
      current_password: passForm.current_password,
      new_password:     passForm.new_password,
    })
    setSavingPass(false)
    if (d.ok) {
      flash(t('profile.password.changed'))
      setTimeout(() => logout(), 1500)
    } else {
      flash(d.error, 'danger')
    }
  }

  // ── Avatar ─────────────────────────────────────────────────────────
  const onAvatarPick = (e) => {
    const file = e.target.files[0]
    if (!file) return
    setAvatarOpen(false)
    setAvatarCropSource(file)
    // Same photo can be picked again after a cancelled crop.
    e.target.value = ''
  }

  const onAvatarCropped = (file) => {
    setAvatarCropSource(null)
    setAvatarFile(file)
    setAvatarPreview(prev => {
      if (prev) URL.revokeObjectURL(prev)
      return URL.createObjectURL(file)
    })
  }

  const uploadAvatar = async () => {
    if (uploadingAvatar) return
    const file = avatarFile
    if (!file) return
    setUploadingAvatar(true)
    const fd = new FormData()
    fd.append('avatar', file)
    const d = await withLoading(api.upload('/api/auth/avatar', fd), { label: t('profile.avatar.uploading') })
    setUploadingAvatar(false)
    if (d.ok) {
      flash(t('profile.avatar.updated'))
      login({ ...user, avatar_url: d.avatar_url })
      setAvatarPreview(null)
      setAvatarFile(null)
    } else {
      flash(d.error, 'danger')
    }
  }

  const pickPreset = async (preset) => {
    if (savingPreset) return
    setSavingPreset(preset)
    const d = await api.put('/api/auth/avatar/preset', { preset })
    setSavingPreset(null)
    if (d.ok) {
      flash(t('profile.avatar.updated'))
      login({ ...user, avatar_url: d.avatar_url })
      setAvatarOpen(false)
      avatarBtnRef.current?.focus()
    } else {
      flash(d.error || t('profile.avatar.saveFailed'), 'danger')
    }
  }

  const currentAvatar = avatarPreview ?? user.avatar_url

  return (
    <PageShell title={t('profile.settingsTitle')} actions={user.username && (
      <Link to={`/u/${user.username}`} className='btn btn-outline-secondary'>
        <i className='fas fa-id-card me-2' aria-hidden='true' />{t('shell.publicProfile')}
      </Link>
    )}>

      {msg && <div role='status' className={'alert alert-' + msg.type + ' py-2'}>{msg.text}</div>}

      {contactEmpty && (
        <div className='alert alert-warning d-flex align-items-center justify-content-between gap-3 py-2 mb-3'
             role='status' id='missing-contact-banner'>
          <span>
            <i className='fas fa-address-card me-2' aria-hidden='true' />
            {t('profile.contact.missingBanner')}
          </span>
          <button type='button' className='btn btn-sm btn-primary flex-shrink-0' onClick={scrollToContact}>
            {t('profile.contact.addNow')}
          </button>
        </div>
      )}

      {/* Header — avatar + name + MBTI, one row */}
      <div className='card p-4 mb-4'>
        <div className='d-flex align-items-center gap-3 flex-wrap'>
          <input ref={fileRef} type='file' accept='.jpg,.jpeg,.png' style={{ display: 'none' }} onChange={onAvatarPick} />
          {avatarCropSource && (
            <ImageCropModal file={avatarCropSource} aspect={1} round maxWidth={640}
              onCancel={() => setAvatarCropSource(null)} onConfirm={onAvatarCropped} />
          )}
          <div className='position-relative'>
            <button
              ref={avatarBtnRef}
              type='button'
              className='profile-avatar profile-avatar--button'
              title={tab === 'Account' ? t('profile.avatar.change') : t('profile.avatar.openAccount')}
              aria-label={t('profile.avatar.change')}
              disabled={tab !== 'Account'}
              onClick={() => setAvatarOpen(v => !v)}
              aria-expanded={avatarOpen}
              aria-haspopup='dialog'
              aria-controls={avatarOpen ? 'avatar-picker-panel' : undefined}
            >
              {currentAvatar ? (
                <img src={currentAvatar} alt={t('profile.avatar.alt')} style={{ width: 80, height: 80, objectFit: 'cover' }} />
              ) : (
                <div className='d-flex align-items-center justify-content-center' style={{ width: 80, height: 80, background: 'var(--accent-solid)', color: '#fff', fontSize: '2rem', fontWeight: 700 }}>
                  {user.display_name?.[0]?.toUpperCase()}
                </div>
              )}
            </button>
            {tab === 'Account' && avatarOpen && (
              <div
                ref={avatarPanelRef}
                id='avatar-picker-panel'
                className='avatar-picker'
                role='dialog'
                aria-label={t('profile.avatar.pick')}
              >
                <div className='avatar-picker__label'>{t('profile.avatar.pickOne')}</div>
                <div className='avatar-picker__grid'>
                  {AVATAR_PRESETS.map(p => {
                    const url = `/avatars/${p.id}.svg`
                    const isCurrent = user.avatar_url === url
                    const isSaving = savingPreset === p.id
                    return (
                      <button
                        key={p.id}
                        type='button'
                        className={'avatar-picker__item' + (isCurrent ? ' is-current' : '')}
                        onClick={() => pickPreset(p.id)}
                        disabled={!!savingPreset}
                        aria-pressed={isCurrent}
                        aria-label={isCurrent ? t('profile.avatar.current', { name: t(p.labelKey) }) : t(p.labelKey)}
                        title={t(p.labelKey)}
                      >
                        <img src={url} alt='' width='48' height='48' />
                        {isSaving && <span className='avatar-picker__saving'>…</span>}
                      </button>
                    )
                  })}
                </div>
                <div className='avatar-picker__sep' />
                <button
                  type='button'
                  className='btn btn-sm btn-outline-secondary w-100'
                  onClick={() => { setAvatarOpen(false); fileRef.current?.click() }}
                >
                  <i className='fas fa-upload me-2' aria-hidden='true' />{t('profile.avatar.upload')}
                </button>
              </div>
            )}
          </div>

          <div className='flex-grow-1'>
            <div className='d-flex align-items-center gap-2 flex-wrap mb-1'>
              <h5 className='fw-bold mb-0'>{user.display_name}</h5>
              {xp && (
                <span className='xp-level' title={t('profile.xp.title', { xp: fmt.number(xp.xp) })}>
                  <span className='xp-level__lv'>Lv.{xp.level}</span>{pickLevelName(xp, lang, 'current')}
                </span>
              )}
              {xp?.hidden_tag && (
                <span className='xp-native' title={t('profile.nativeTitle')}>{xp.hidden_tag}</span>
              )}
            </div>
            <div className='d-flex align-items-center gap-2 flex-wrap'>
              {mbti && worn && (
                <button
                  type='button'
                  className={'mbti-badge mbti-badge--sm mbti-badge--button ' + mbtiBadgeClass(mbti.type)}
                  title={mbti.type_card?.nick ? t('profile.badges.nickClickToRemove', { nick: mbti.type_card.nick }) : t('profile.badges.clickToRemove')}
                  aria-label={t('profile.badges.removeAria', { type: mbtiLabel(mbti) })}
                  aria-pressed='true'
                  disabled={savingWear}
                  onClick={toggleWear}
                >
                  {mbtiLabel(mbti)}
                  <i className='fas fa-xmark mbti-badge__x' aria-hidden='true' />
                </button>
              )}
              {user.zodiac && user.zodiac_visible !== false && <ZodiacPill zodiac={user.zodiac} onRemove={toggleZodiac} />}
              {/* No badge earned yet: a quiet note with the one way to get
                  one, instead of a picker that only says "nothing here". */}
              {mbtiState === 'empty' && !user.zodiac ? (
                <span className='badge-empty'>
                  {t('profile.badges.noneYet')} <Link to='/mbti' className='badge-empty__link'>{t('profile.badges.takeMbti')}</Link>
                </span>
              ) : (
              <div className='position-relative'>
                <button
                  ref={badgeBtnRef}
                  type='button'
                  className='badge-add'
                  onClick={() => setBadgeOpen(v => !v)}
                  aria-expanded={badgeOpen}
                  aria-haspopup='menu'
                  aria-controls={badgeOpen ? 'badge-picker-menu' : undefined}
                >
                  <i className='fas fa-plus badge-add__plus' aria-hidden='true' />{t('profile.badges.add')}
                </button>
                {badgeOpen && (
                  <div className='badge-picker' id='badge-picker-menu' role='menu' aria-label={t('profile.badges.menuAria')} ref={badgePanelRef}>
                    {mbtiState === 'loading' && <div className='badge-picker__hint'>{t('common.loading')}</div>}

                    {mbtiState === 'error' && (
                      <div className='badge-picker__hint'>
                        {t('profile.badges.loadFailed')}{' '}
                        <button type='button' className='badge-picker__link' onClick={loadMbti}>{t('profile.badges.retry')}</button>
                      </div>
                    )}

                    {user.zodiac && (
                      <button
                        type='button'
                        role='menuitemcheckbox'
                        aria-checked={zodiacWorn}
                        className='badge-picker__item'
                        disabled={savingZodiac}
                        onClick={toggleZodiac}
                      >
                        <i className={'fas ' + (zodiacWorn ? 'fa-check-square text-primary' : 'fa-square text-muted')} />
                        <ZodiacPill zodiac={user.zodiac} small />
                        <span className='fw-medium'>{t('profile.badges.zodiac')}</span>
                        <span className='badge-picker__state'>{savingZodiac ? t('common.saving') : zodiacWorn ? t('profile.badges.wearing') : t('profile.badges.wear')}</span>
                      </button>
                    )}
                    {mbtiState === 'ok' && mbti && (
                      <>
                        <div className='badge-picker__label'>{t('profile.badges.tapHint')}</div>
                        <button
                          type='button'
                          role='menuitemcheckbox'
                          aria-checked={worn}
                          className='badge-picker__item'
                          disabled={savingWear}
                          onClick={toggleWear}
                        >
                          <i className={'fas ' + (worn ? 'fa-check-square text-primary' : 'fa-square text-muted')} />
                          <span className={'mbti-badge mbti-badge--sm ' + mbtiBadgeClass(mbti.type)}>{mbtiLabel(mbti)}</span>
                          <span className='fw-medium'>{mbti.type_card?.nick || mbti.type}</span>
                          <span className='badge-picker__state'>{savingWear ? t('common.saving') : worn ? t('profile.badges.wearing') : t('profile.badges.wear')}</span>
                        </button>
                        {wearError && <div className='badge-picker__error' role='alert'>{wearError}</div>}
                      </>
                    )}
                  </div>
                )}
              </div>
              )}
            </div>
          </div>

          {tab === 'Account' && avatarPreview && (
            <div className='d-flex gap-2'>
              <button className='btn btn-sm btn-primary' onClick={uploadAvatar} disabled={uploadingAvatar}>
                {uploadingAvatar ? <span className='spinner-border spinner-border-sm' /> : t('profile.avatar.save')}
              </button>
              <button className='btn btn-sm btn-outline-secondary' onClick={() => { setAvatarPreview(null); setAvatarFile(null) }}>
                {t('common.cancel')}
              </button>
            </div>
          )}
        </div>

        {xp && <XpProgress xp={xp} />}
      </div>

      <TabBar name='settings-tab' label={t('profile.sectionsAria')} value={tab} onChange={openTab}
              tabs={tabs.map(({ key, labelKey }) => ({ key, label: t(labelKey) }))} />
      {settingsError && <div className='alert alert-danger' role='alert'>{settingsError}</div>}
      <div className='d-flex flex-column gap-4'>
        {tab === 'Contact' && (
          <section className='card p-4' ref={contactSectionRef} id='contact' aria-labelledby='contact-title'>
            <h6 id='contact-title' className='fw-semibold mb-3'>{t('profile.contact.title')}</h6>
            <form onSubmit={saveContact} aria-labelledby='contact-title' className='d-flex flex-column gap-3'>
              <fieldset disabled={!settings || savingSettings} className='d-flex flex-column gap-3'>
                <legend className='visually-hidden'>{t('profile.contact.details')}</legend>
                {[
                  ['address', 'profile.contact.addressLine1', 'text', 'address-line1', 200],
                  ['address2', 'profile.contact.apartmentOptional', 'text', 'address-line2', 200],
                  ['phone', 'profile.contact.phoneOptional', 'tel', 'tel', 50],
                  ['wechat', 'profile.contact.wechatOptional', 'text', 'off', 200],
                  ['postal_code', 'profile.contact.postalOptional', 'text', 'postal-code', 20],
                ].map(([key, labelKey, type, autoComplete, maxLength]) => (
                  <div key={key}>
                    <label htmlFor={`contact-${key}`} className='form-label fw-medium'>{t(labelKey)}</label>
                    <input id={`contact-${key}`} name={key} type={type} autoComplete={autoComplete} maxLength={maxLength}
                      className='form-control' value={contactForm[key]} onChange={e => setContactForm(f => ({ ...f, [key]: e.target.value }))} />
                  </div>
                ))}

                <fieldset className='contact-visibility'>
                  <legend className='fs-6 fw-semibold mb-2'>{t('profile.contact.whoCanSee')}</legend>
                  {VISIBILITY.map(([value, labelKey, hintKey]) => (
                    <div className='form-check mb-2' key={value}>
                      <input id={`privacy-${value}`} className='form-check-input' type='radio' name='contact_visibility'
                        value={value} checked={privacy.contact_visibility === value}
                        onChange={() => setPrivacy(p => ({ ...p, contact_visibility: value }))} />
                      <label htmlFor={`privacy-${value}`} className='form-check-label'>
                        {t(labelKey)} <span className='text-muted small'>· {t(hintKey)}</span>
                      </label>
                    </div>
                  ))}
                  {settings?.audience_summary && (
                    <p className='small text-muted mb-0' role='status'>{t('profile.contact.savedSummary', { summary: settings.audience_summary })}</p>
                  )}
                </fieldset>

                <div className='contact-access' aria-live='polite'>
                  {contactRequests.length > 0 && (
                    <div className='contact-access__list' id='contact-requests'>
                      <h6 className='contact-access__title' id='asked-title'>
                        {t('profile.contact.asked')} <span className='contact-access__count'>{contactRequests.length}</span>
                      </h6>
                      <ul className='list-unstyled mb-0' aria-labelledby='asked-title'>
                        {contactRequests.map(r => {
                          const who = friendByName[r.from_user] || { display_name: r.from_display, avatar_url: r.from_avatar }
                          return (
                            <li className='contact-access__row' key={r.id}>
                              <PersonChip person={who} />
                              <span className='d-flex gap-2 flex-shrink-0'>
                                <button type='button' className='btn btn-sm btn-primary' disabled={answering}
                                  aria-label={`${t('friends.requests.share')} · ${nameForMe(who)}`}
                                  onClick={() => answerContact(r, 'approve')}>{t('friends.requests.share')}</button>
                                <button type='button' className='btn btn-sm btn-outline-secondary' disabled={answering}
                                  aria-label={`${t('friends.requests.notNow')} · ${nameForMe(who)}`}
                                  onClick={() => answerContact(r, 'decline')}>{t('friends.requests.notNow')}</button>
                              </span>
                            </li>
                          )
                        })}
                      </ul>
                    </div>
                  )}
                  {friendsError && <p role='alert' className='text-danger mb-0'>{friendsError}</p>}
                  {privacy.contact_visibility !== 'selected' && (
                    <p className='small text-muted mb-0'>
                      {t('profile.contact.listsApplyBefore')}<strong>{t('profile.visibility.selected')}</strong>{t('profile.contact.listsApplyAfter')}
                    </p>
                  )}

                  <div className='contact-access__list'>
                    <h6 className='contact-access__title' id='allowed-title'>
                      {t('profile.contact.canSee')} <span className='contact-access__count'>{allowedPeople.length}</span>
                    </h6>
                    {!allowedPeople.length && <p className='text-muted small mb-0'>{t('profile.contact.noOne')}</p>}
                    <ul className='list-unstyled mb-0' aria-labelledby='allowed-title'>
                      {allowedPeople.map(p => (
                        <li className='contact-access__row' key={p.username}>
                          <PersonChip person={p} />
                          <button type='button' className='btn btn-sm btn-outline-secondary' onClick={() => revokeFriend(p.username)}
                            aria-label={t('profile.contact.removeAria', { name: nameForMe(p) })}>{t('profile.contact.remove')}</button>
                        </li>
                      ))}
                    </ul>
                  </div>

                  <div className='contact-access__list'>
                    <h6 className='contact-access__title' id='without-title'>
                      {t('profile.contact.withoutAccess')} <span className='contact-access__count'>{withoutAccess.length}</span>
                    </h6>
                    {!friendsError && !friends.length && <p className='text-muted small mb-0'>{t('profile.contact.addFriendsHint')}</p>}
                    {!!friends.length && !withoutAccess.length && <p className='text-muted small mb-0'>{t('profile.contact.allListed')}</p>}
                    <ul className='list-unstyled mb-0' aria-labelledby='without-title'>
                      {withoutAccess.map(p => (
                        <li className='contact-access__row' key={p.username}>
                          <PersonChip person={p} />
                          <button type='button' className='btn btn-sm btn-outline-primary' onClick={() => allowFriend(p.username)}
                            aria-label={t('profile.contact.addAria', { name: nameForMe(p) })}>{t('profile.contact.add')}</button>
                        </li>
                      ))}
                    </ul>
                  </div>
                </div>

                <button type='submit' className='btn btn-primary align-self-start'
                  disabled={privacy.contact_visibility === 'selected' && !!friendsError}>
                  {savingSettings ? t('common.saving') : t('profile.contact.saveContact')}
                </button>
              </fieldset>
            </form>
          </section>
        )}
        {tab === 'System' && <>
          <DisplaySettings />
          <PushToggle />
          <AppVersionCard />
          <LegalLinks className="mt-3" />
        </>}
        {tab === 'Admin' && (
          <nav className='card settings-links' aria-label={t('nav.admin')}>
            {ADMIN_PAGES.map(([to, labelKey, Icon]) => (
              <Link key={to} to={to} className='settings-links__row'>
                <Icon size={20} strokeWidth={1.75} aria-hidden='true' />
                <span>{t(labelKey)}</span>
                <i className='fas fa-chevron-right settings-links__chev' aria-hidden='true' />
              </Link>
            ))}
          </nav>
        )}
        {tab === 'Account' && <>
        {/* Account info */}
        <div className='card p-4'>
          <h6 id='account-title' className='fw-semibold mb-3 text-muted'>{t('profile.account.title')}</h6>
          <form aria-labelledby='account-title' onSubmit={saveAccount} className='d-flex flex-column gap-3'>
            <div className='row g-3'>
              <div className='col-sm-6'>
                <label htmlFor='account-display_name' className='form-label fw-medium'>{t('profile.account.displayName')}</label>
                <input type='text' className='form-control' id='account-display_name' name='display_name' autoComplete='name' value={nameForm.display_name} onChange={e => setNameForm(f => ({ ...f, display_name: e.target.value }))} required />
              </div>
              <div className='col-sm-6'>
                <label htmlFor='account-email' className='form-label fw-medium'>{t('profile.account.email')}</label>
                <input type='email' className='form-control' id='account-email' name='email' autoComplete='email' value={nameForm.email} onChange={e => setNameForm(f => ({ ...f, email: e.target.value }))} placeholder={t('profile.account.emailPlaceholder')} />
              </div>
              <div className='col-12'>
                <label htmlFor='account-bio' className='form-label fw-medium d-flex justify-content-between align-items-center'>
                  <span>{t('profile.account.bio')}</span>
                  <span className='text-muted small'>{(nameForm.bio ?? '').length}/120</span>
                </label>
                <textarea id='account-bio' name='bio'
                  className='form-control'
                  rows={2}
                  maxLength={120}
                  placeholder={t('profile.account.bioPlaceholder')}
                  value={nameForm.bio}
                  onChange={e => setNameForm(f => ({ ...f, bio: e.target.value }))}
                />
              </div>
              <div className='col-sm-6'>
                <label htmlFor='account-gender' className='form-label fw-medium'>{t('profile.account.gender')}</label>
                <select id='account-gender' name='gender' className='form-select' autoComplete='sex'
                  value={nameForm.gender} onChange={e => setNameForm(f => ({ ...f, gender: e.target.value }))}>
                  {GENDERS.map(([value, labelKey]) => <option key={value || 'unset'} value={value}>{t(labelKey)}</option>)}
                </select>
              </div>
              <div className='col-sm-6'>
                <label htmlFor='account-birthday' className='form-label fw-medium d-flex justify-content-between align-items-center'>
                  <span>{t('profile.account.birthday')} <span className='text-muted fw-normal'>({t('common.optional')})</span></span>
                  {nameForm.birthday && (
                    <button type='button' className='btn btn-link btn-sm p-0 text-decoration-none'
                      onClick={() => setNameForm(f => ({ ...f, birthday: '' }))}>{t('profile.account.clear')}</button>
                  )}
                </label>
                <input id='account-birthday' name='birthday' type='date' className='form-control'
                  autoComplete='bday' min='1900-01-01' max={todayISO()}
                  value={nameForm.birthday} onChange={e => setNameForm(f => ({ ...f, birthday: e.target.value }))} />
                <div className='form-text'>{t('profile.account.zodiacOnly')}</div>
              </div>
            </div>
            <button className='btn btn-primary align-self-start' disabled={savingName}>
              {savingName ? <span className='spinner-border spinner-border-sm me-2' /> : null}
              {t('profile.account.saveChanges')}
            </button>
          </form>
        </div>

        {/* Change password — collapsed */}
        <div className='card p-4'>
          <button type='button' className='btn btn-link p-0 text-decoration-none fw-semibold' onClick={() => setShowPass(v => !v)} aria-expanded={showPass}>
            <i className='fas fa-lock me-2' />{t('profile.password.title')}
            <i className={'fas fa-chevron-' + (showPass ? 'up' : 'down') + ' ms-2'} />
          </button>
          {showPass && (
            <form onSubmit={savePassword} className='mt-3 d-flex flex-column gap-3'>
              <label htmlFor='password-current_password'>{t('profile.password.current')}</label>
              <input id='password-current_password' name='current_password' type='password' className='form-control' value={passForm.current_password} onChange={e => setPassForm(f => ({ ...f, current_password: e.target.value }))} autoComplete='current-password' required />
              <label htmlFor='password-new_password'>{t('profile.password.new')}</label>
              <input id='password-new_password' name='new_password' type='password' className='form-control' value={passForm.new_password} onChange={e => setPassForm(f => ({ ...f, new_password: e.target.value }))} autoComplete='new-password' required />
              <label htmlFor='password-confirm'>{t('profile.password.confirm')}</label>
              <input id='password-confirm' name='confirm' type='password' className='form-control' value={passForm.confirm} onChange={e => setPassForm(f => ({ ...f, confirm: e.target.value }))} autoComplete='new-password' required />
              <button className='btn btn-primary align-self-start' disabled={savingPass}>
                {savingPass ? <span className='spinner-border spinner-border-sm me-2' /> : null}
                {t('profile.password.title')}
              </button>
            </form>
          )}
        </div>

        </>}

        <button type='button' className='btn btn-outline-danger align-self-start' onClick={() => { logout(); navigate('/login') }}>
          <i className='fas fa-sign-out-alt me-2' aria-hidden='true' />{t('shell.logout')}
        </button>
      </div>
    </PageShell>
  )
}