import React, { useEffect, useRef, useState } from 'react'
import { PageHead } from '../components/PageShell'
import { api } from '../api'
import HandLoader from '../components/HandLoader'
import Cat from '../components/CatArt'
import CatLive from '../components/CatLive'
import PetShop from '../components/PetShop'
import Switch from '../components/Switch'
import FriendDrawer from '../components/FriendDrawer'
import { usePageBack } from '../components/BackButton'
import Modal, { ConfirmDialog } from '../components/Modal'
import { useToast } from '../components/ModuleShell'
import { useI18n } from '../i18n'
import { LOOKS } from '../lib/cat3d'
import { useSetting } from '../lib/displaySettings'
import { setMyPet } from '../lib/myPet'
import { useFriendRemarks, useVisit } from '../lib/useVisit'
import { useAuth } from '../App'

/**
 * /pet — the virtual cat.
 *
 * Two states: no cat yet (the pet shop, components/PetShop.jsx) and a cat (the
 * big drawing, three meters, three chores). Name and breed can both change
 * later; the level and everything else stay with the cat until its owner
 * abandons it, which leads back to adoption and a kitten at level 1. A friend's
 * cat (`?u=`) is on the same stage, with a pat in place of the care. Every
 * number on this page comes from the server — the decay is computed there
 * on read — so a reload is always the truth.
 */

// Breed slugs mirror Backend/Controller/pet_db.py :: BREEDS; the server
// validates. The visible name comes from the dictionary (pet.breed.<slug>).
const BREEDS = Object.keys(LOOKS)
const MAX_NAME = 12

const METERS = ['hunger', 'mood', 'bond']
const ACTIONS = [
  { key: 'feed',  icon: 'fa-bowl-food' },
  { key: 'play',  icon: 'fa-feather' },
  { key: 'brush', icon: 'fa-brush' },
]

/** The server sends the life stage in both languages; show the current one. */
export function stageLabel(pet, lang) {
  if (!pet) return ''
  return (lang === 'zh' ? pet.stage_zh : pet.stage_en) || pet.stage_en || ''
}

// ── Breeds: the cards, for changing the breed later ────────────────────────
function BreedPicker({ value, stage, onPick }) {
  const { t } = useI18n()
  return (
    <div className="pet-breeds" role="group" aria-label={t('pet.breedGroup')}>
      {BREEDS.map(slug => (
        <button
          key={slug}
          type="button"
          aria-pressed={value === slug}
          className={'pet-breed' + (value === slug ? ' is-picked' : '')}
          onClick={() => onPick(slug)}
        >
          <span className="pet-breed__art"><Cat breed={slug} stage={stage} size={128} title={t(`pet.breed.${slug}`)} /></span>
          <span className="pet-breed__en">{t(`pet.breed.${slug}`)}</span>
        </button>
      ))}
    </div>
  )
}

/** Tapping a card is the change: it is free and can be undone the same way. */
function BreedChange({ pet, setPet, onDone }) {
  const { t } = useI18n()
  const [busy, setBusy] = useState(false)
  const [err, setErr] = useState(false)

  const pick = async (breed) => {
    if (busy) return
    if (breed === pet.breed) { onDone(); return }
    setBusy(true)
    const d = await api.patch('/api/pet/me', { breed })
    setBusy(false)
    if (!d.ok) { setErr(true); return }
    setPet(d.pet)
    onDone?.()
  }

  return (
    <>
      {err && <p className="pet-error" role="alert">{t('pet.breedFailed')}</p>}
      <BreedPicker value={pet.breed} stage={pet.stage} onPick={pick} />
    </>
  )
}

function BreedDialog({ pet, setPet, onClose }) {
  const { t } = useI18n()
  return (
    <Modal onClose={onClose} title={t('pet.changeBreed')} size="modal-lg">
      {({ titleId }) => (
        <>
          <div className="modal-header">
            <h5 className="modal-title fw-semibold" id={titleId}>{t('pet.changeBreed')}</h5>
            <button type="button" className="btn-close" aria-label={t('common.close')} onClick={onClose} />
          </div>
          <div className="modal-body">
            <BreedChange pet={pet} setPet={setPet} onDone={onClose} />
          </div>
        </>
      )}
    </Modal>
  )
}

/** The cat's breed was taken off the list: its owner picks another, the rest of the cat stays. */
function Retired({ pet, setPet }) {
  const { t } = useI18n()
  return (
    <section className="pet-retired" aria-labelledby="pet-retired-title">
      <h2 id="pet-retired-title" className="pet-h">{t('pet.retiredTitle', { name: pet.name })}</h2>
      <BreedChange pet={pet} setPet={setPet} />
    </section>
  )
}

// ── The cat ────────────────────────────────────────────────────────────────
function Meter({ label, value }) {
  const v = Math.max(0, Math.min(100, Number(value) || 0))
  return (
    <div className="pet-meter">
      <div className="pet-meter__row">
        <span className="pet-meter__label">{label}</span>
        <span className="pet-meter__num tnum">{v}</span>
      </div>
      <div className="pet-meter__bar" role="progressbar" aria-valuemin={0} aria-valuemax={100} aria-valuenow={v} aria-label={label}>
        <div className={'pet-meter__fill' + (v < 30 ? ' is-low' : '')} style={{ width: `${v}%` }} />
      </div>
    </div>
  )
}

/** Where the cats walk about: mine alone, or on a visit the friend's and mine, which came along. */
function Stage({ pet, guest, stageRef, onPet }) {
  const [size, setSize] = useState(140)
  useEffect(() => {
    const pick = () => setSize(window.innerWidth < 576 ? 118 : 150)
    pick()
    window.addEventListener('resize', pick)
    return () => window.removeEventListener('resize', pick)
  }, [])
  return (
    <div className="pet-stage" data-stage={pet?.stage} ref={stageRef} aria-hidden="true">
      {pet && <CatLive breed={pet.breed} stage={pet.stage} stageRef={stageRef} size={size} at={guest ? 0.7 : 0.5} follows={!guest} onPet={onPet} />}
      {pet && guest && <CatLive breed={guest.breed} stage={guest.stage} stageRef={stageRef} size={size} at={0.3} />}
    </div>
  )
}

function Tags({ pet }) {
  const { t, lang } = useI18n()
  return (
    <>
      <span className="pet-pill">Lv.{pet.level} · {stageLabel(pet, lang)}</span>
      {LOOKS[pet.breed] && <span className="pet-title__breed">{t(`pet.breed.${pet.breed}`)}</span>}
    </>
  )
}

/** A friend's cat. The button is a tap on the cat, so the cat answers both alike. */
function Visit({ pet, busy, onPet, onHome }) {
  const { t } = useI18n()
  usePageBack(onHome, 'nav.pet')
  return (
    <section className="pet-home" aria-labelledby="pet-name-title">
      <div className="pet-title">
        <h2 id="pet-name-title" className="pet-title__name">{pet.name}</h2>
        <div className="pet-title__meta"><Tags pet={pet} /></div>
      </div>
      <button type="button" className="pet-touch" disabled={busy || pet.touched_today} onClick={onPet}>
        <i className="fas fa-hand" aria-hidden="true" />
        <span>{t(pet.touched_today ? 'pet.pettedToday' : 'pet.petIt')}</span>
      </button>
    </section>
  )
}

function Home({ pet, setPet, flash }) {
  const { t } = useI18n()
  const [busy, setBusy] = useState(null)       // action key while saving
  const [roam, setRoam] = useSetting('pet_roam')
  const [editing, setEditing] = useState(false)
  const [draft, setDraft] = useState(pet.name)
  const [nameErr, setNameErr] = useState('')
  const [choosing, setChoosing] = useState(false)   // the breed dialog
  const [leaving, setLeaving] = useState(false)     // the abandon dialog
  const editRef = useRef(null)

  const care = async (action) => {
    if (busy || pet.today?.[action]) return
    setBusy(action)
    const d = await api.post('/api/pet/care', { action })
    setBusy(null)
    if (!d.ok) { flash(t('pet.careFailed')); return }
    setPet(d.pet)
    if (d.pet.level > pet.level) flash(t('pet.levelUp', { n: d.pet.level }))
    else if (d.applied) flash(d.xp_added ? t('pet.xpAdded', { n: d.xp_delta }) : t('common.done'))
  }

  const abandon = async () => {
    setBusy('abandon')
    const d = await api.delete('/api/pet/me')
    setBusy(null)
    if (!d.ok) { setLeaving(false); flash(t('pet.abandonFailed')); return }
    setPet(null)
  }

  const startEdit = () => { setDraft(pet.name); setNameErr(''); setEditing(true); setTimeout(() => editRef.current?.focus(), 0) }
  const saveName = async (e) => {
    e.preventDefault()
    const n = draft.trim()
    if (!n) { setNameErr(t('pet.nameEmpty')); return }
    if (n === pet.name) { setEditing(false); return }
    const d = await api.patch('/api/pet/me', { name: n })
    if (!d.ok) { setNameErr(t('pet.renameFailed')); return }
    setPet(d.pet)
    setEditing(false)
  }

  return (
    <section className="pet-home" aria-labelledby="pet-name-title">
      <div className="pet-title">
        {editing ? (
          <form className="pet-title__edit" onSubmit={saveName}>
            <input
              ref={editRef}
              className="form-control pet-title__input"
              value={draft}
              maxLength={MAX_NAME}
              aria-label={t('pet.catName')}
              onChange={e => { setDraft(e.target.value); setNameErr('') }}
              onKeyDown={e => { if (e.key === 'Escape') setEditing(false) }}
            />
            <button type="submit" className="btn btn-primary btn-sm">{t('common.save')}</button>
            <button type="button" className="btn btn-outline-secondary btn-sm" onClick={() => setEditing(false)}>{t('common.cancel')}</button>
          </form>
        ) : (
          <h2 id="pet-name-title" className="pet-title__name">
            {pet.name}
            <button type="button" className="pet-title__pencil" onClick={startEdit} aria-label={t('pet.rename')} title={t('pet.rename')}>
              <i className="fas fa-pen" aria-hidden="true" />
            </button>
          </h2>
        )}
        {nameErr && <div className="pet-error" role="alert">{nameErr}</div>}
        <div className="pet-title__meta">
          <Tags pet={pet} />
          <button type="button" className="pet-title__swap" onClick={() => setChoosing(true)}>{t('pet.changeBreed')}</button>
        </div>
      </div>

      <div className="pet-meters">
        {METERS.map(k => <Meter key={k} label={t(`pet.meter.${k}`)} value={pet[k]} />)}
      </div>

      <div className="pet-actions">
        {ACTIONS.map(a => {
          const done = !!pet.today?.[a.key]
          return (
            <button
              key={a.key}
              type="button"
              className={'pet-action' + (done ? ' is-done' : '')}
              disabled={done || busy === a.key}
              aria-disabled={done}
              onClick={() => care(a.key)}
            >
              <i className={'fas ' + a.icon} aria-hidden="true" />
              <span className="pet-action__en">{t(`pet.action.${a.key}`)}</span>
              {done && <span className="pet-action__zh">{t('pet.doneToday')}</span>}
            </button>
          )
        })}
      </div>
      <p className="pet-done">
        {pet.level_left ? t('pet.levelNext', { n: pet.level_left, level: pet.level + 1 }) : t('pet.levelMax')}
      </p>

      <div className="pet-roam">
        <Switch checked={roam === 'on'} onClick={() => setRoam(roam === 'on' ? 'off' : 'on')} label={t('pet.roam')} />
      </div>

      <button type="button" className="pet-abandon" onClick={() => setLeaving(true)}>{t('pet.abandon')}</button>

      {leaving && (
        <ConfirmDialog
          title={t('pet.abandonTitle', { name: pet.name })}
          message={t('pet.abandonLead', { name: pet.name })}
          confirmLabel={t('pet.abandonConfirm')}
          busy={busy === 'abandon'}
          onConfirm={abandon}
          onClose={() => setLeaving(false)}
        />
      )}
      {choosing && <BreedDialog pet={pet} setPet={setPet} onClose={() => setChoosing(false)} />}
    </section>
  )
}

export default function Pet() {
  const { t } = useI18n()
  const [pet, setPet] = useState(null)
  const [state, setState] = useState('loading')   // loading | ok | error
  const { user } = useAuth()
  const { visiting, visit, goHome } = useVisit(user.username)
  const remarks = useFriendRemarks()
  const [friends, setFriends] = useState(null)      // those with a cat: {username, display_name, avatar_url, pet}
  const [failed, setFailed] = useState('')
  const [petting, setPetting] = useState(false)     // a pat is on its way
  const [toast, flash] = useToast(2200)
  const stageRef = useRef(null)
  const place = useRef(null)   // whose cat is on screen now, for an answer that comes after leaving
  place.current = visiting
  const reads = useRef(0)      // a late read cannot bring back the cat from before the pat
  const onStage = visiting || LOOKS[pet?.breed]
  const friend = visiting && friends?.find(f => f.username === visiting)
  const shown = visiting ? friend?.pet : pet
  const nameOf = f => remarks[f.username] || f.display_name
  // The cat in the shell follows every change, also one that lands after this page is left.
  const show = (next) => { setPet(next); setMyPet(user.username, next) }

  useEffect(() => {
    let cancelled = false
    api.get('/api/pet/me').then(d => {
      if (cancelled) return
      if (!d.ok) { setState('error'); return }
      show(d.pet)
      setState('ok')
    })
    return () => { cancelled = true }
  }, [])

  const loadFriends = async () => {
    setFailed('')
    const read = ++reads.current
    const d = await api.get('/api/pet/friends')
    if (read !== reads.current) return
    if (d.ok) setFriends(d.friends)
    else setFailed(t('common.loadFailed'))
  }
  useEffect(() => { if (visiting) loadFriends() }, [visiting])
  // Not a friend (any more), or the cat is gone.
  useEffect(() => { if (visiting && friends && !friend) goHome() }, [visiting, friends, friend])

  const pat = async () => {
    if (petting || friend.pet.touched_today) return
    setPetting(true)
    const d = await api.post('/api/pet/pet', { username: visiting })
    setPetting(false)
    const here = place.current === visiting
    if (!d.ok) { if (here) { flash(t('pet.petFailed')); loadFriends() } return }
    reads.current++
    setFriends(prev => prev.map(f => (f.username === visiting ? { ...f, pet: d.pet } : f)))
    if (here && d.xp_added) flash(t('pet.xpAdded', { n: d.xp_delta }))
  }

  if (state === 'loading') return <HandLoader fullPage />

  return (
    <div className="pet-page page-shell page-shell--narrow">
      <PageHead title={friend ? t('pet.visitTitle', { name: nameOf(friend) }) : t('nav.pet')} />
      {(visiting ? failed : state === 'error') && <div className="alert alert-danger py-2">{visiting ? failed : t('pet.loadFailed')}</div>}
      {(visiting || state === 'ok') && <div className={`pet-scene${onStage ? ' has-stage' : ''}`}>
        {onStage ? <Stage key={`${visiting}${shown?.breed}${shown?.stage}`} pet={shown} guest={visiting && pet} stageRef={stageRef} onPet={friend ? pat : undefined} />
          : pet ? <Retired pet={pet} setPet={show} />
          : <PetShop maxName={MAX_NAME} onAdopted={show} />}
        <FriendDrawer friends={friends?.map(f => ({ ...f, name: nameOf(f) }))} error={failed} current={visiting}
          empty={t('pet.noFriends')} status={f => !f.pet.touched_today && t('pet.canPet')}
          onOpen={loadFriends} onVisit={visit} onHome={goHome} />
      </div>}
      {friend && <Visit pet={friend.pet} busy={petting} onHome={goHome} onPet={() => stageRef.current.querySelector('[data-cat-live]').click()} />}
      {!visiting && LOOKS[pet?.breed] && <Home pet={pet} setPet={show} flash={msg => { if (!place.current) flash(msg) }} />}
      {toast && <div className="pet-toast" role="status" aria-live="polite">{toast.msg}</div>}
    </div>
  )
}
