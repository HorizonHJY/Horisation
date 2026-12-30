import React, { useEffect, useLayoutEffect, useRef, useState } from 'react'
import { api } from '../api'
import { useI18n } from '../i18n'
import { LOOKS, lookOf } from '../lib/cat3d'
import { CLIPS, ONCE, STAND, mix, poseAt } from '../lib/catClips'
import { DOOR, SHOPS } from '../lib/petShop'
import { catCanvasStyle, paintCat } from './CatCanvas'

/**
 * Adoption at the pet shop: every breed is a kitten in its own cabinet.
 *
 *   <PetShop maxName={12} onAdopted={setPet} />
 *
 * browse → pick (it meows) → open (the page moves in, the door swings, it steps forward) → name
 * (the card). The shop front is a picture described in lib/petShop.js; the cats are the site's own
 * renderer. Under `prefers-reduced-motion` a tap goes straight to the card.
 */
const sit = (yaw, more) => ({ ...STAND, ...CLIPS.sit(0), yaw, ...more })
const AT_HOME = {
  blue: sit(-0.35),
  tuxedo: sit(0.12, { hR: 0.12 }),
  calico: poseAt('play', 0.3),
  golden: { ...STAND, hP: 0.05, tp: 0.75, ts: 0.5, tw: 0.8, tc: 1, yaw: 0.45, hY: -0.3 },
  black: sit(-0.1, { hR: -0.1 }),
  siamese: sit(0.5, { hY: -0.35 }),
}
const FACING = sit(0)
const OUT = { ...STAND, hP: 0.02, tp: 1.1, ts: 0.6, tw: 0.9, tc: 1, yaw: 0.3, hY: -0.25 }
const HAPPY = sit(0, { joy: 1, open: 0, hR: 0.14 })
const KITTENS = Object.keys(LOOKS).map(slug => ({ slug, look: lookOf(slug, 'kitten'), pose: AT_HOME[slug] || FACING }))

const NEXT = { pick: ['open', 800], open: ['name', 900] }
const FADE_S = 0.28
const FRAME_MS = 1000 / 30
const MOVING_PX = 44          // canvas pixels per cat unit while it moves; a still one is drawn at full size
const isStill = () => !!window.matchMedia?.('(prefers-reduced-motion: reduce)').matches

/** One kitten: a still picture that fades to a new pose, by way of `clip` when it has one. */
function Kitten({ look, pose, clip, unit, zoom }) {
  const ref = useRef(null)
  const drawn = useRef(null)
  useLayoutEffect(() => {
    const full = Math.min(120, unit * zoom * 2)     // twice is sharp enough, and six are drawn at once
    const paint = (p, px) => { drawn.current = p; paintCat(ref.current, p, look, px) }
    const from = drawn.current
    if (!from || isStill()) { paint(pose, full); return undefined }
    const act = (s) => ({ ...STAND, ...CLIPS[clip](s), yaw: pose.yaw })
    const long = clip ? ONCE[clip] : 0
    let id = 0, start = 0, last = 0
    const tick = (ts) => {
      start = start || ts
      const s = (ts - start) / 1000
      if (s >= long + FADE_S) { paint(pose, full); return }
      if (ts - last > FRAME_MS - 4) {
        last = ts
        const now = s < long ? act(s) : clip ? mix(act(long), pose, (s - long) / FADE_S) : pose
        paint(s < FADE_S ? mix(from, now, s / FADE_S) : now, Math.min(full, MOVING_PX))
      }
      id = requestAnimationFrame(tick)
    }
    id = requestAnimationFrame(tick)
    return () => cancelAnimationFrame(id)
  }, [look, pose, clip, unit, zoom])
  return <canvas ref={ref} style={catCanvasStyle(unit)} />
}

const place = (x, y, w, h) => ({ left: x, top: y, width: w, height: h })

export default function PetShop({ maxName, onAdopted }) {
  const { t } = useI18n()
  const [width, setWidth] = useState(0)
  const [ready, setReady] = useState(false)         // the picture of the shop is in
  const [step, setStep] = useState('browse')
  const [breed, setBreed] = useState(null)
  const [trick, setTrick] = useState(null)          // the kitten that moves while you look around
  const [name, setName] = useState('')
  const [busy, setBusy] = useState(false)
  const [err, setErr] = useState('')
  const rootRef = useRef(null)
  const titleRef = useRef(null)
  const nameRef = useRef(null)
  const cellRefs = useRef({})

  useLayoutEffect(() => {
    const measure = () => setWidth(w => rootRef.current?.clientWidth || w)
    measure()
    window.addEventListener('resize', measure)
    const ro = 'ResizeObserver' in window ? new ResizeObserver(measure) : null
    ro?.observe(rootRef.current)
    return () => { window.removeEventListener('resize', measure); ro?.disconnect() }
  }, [])

  useEffect(() => {
    if (step === 'name') titleRef.current?.focus()
    if (step === 'browse' && !isStill()) {
      const id = setInterval(() => setTrick({
        slug: KITTENS[Math.floor(Math.random() * KITTENS.length)].slug, clip: Math.random() < 0.5 ? 'groom' : 'meow',
      }), 4000)
      return () => clearInterval(id)
    }
    if (!NEXT[step]) return undefined
    const id = setTimeout(() => setStep(NEXT[step][0]), NEXT[step][1])
    return () => clearTimeout(id)
  }, [step])

  const pick = (slug) => {
    if (step !== 'browse') return
    setBreed(slug); setTrick(null); setErr(''); setName('')
    setStep(isStill() ? 'name' : 'pick')
  }
  const back = () => {
    if (busy) return
    setStep('browse')
    setTimeout(() => cellRefs.current[breed]?.focus({ preventScroll: true }), 0)
  }
  const submit = async (e) => {
    e.preventDefault()
    const n = name.trim()
    if (!n) { setErr(t('pet.giveName')); nameRef.current?.focus(); return }
    setErr('')
    setBusy(true)
    const d = await api.post('/api/pet/adopt', { breed, name: n })
    const { pet } = d.ok ? d : await api.get('/api/pet/me')     // refused: it may be home already, from another tab
    setBusy(false)
    if (pet) onAdopted(pet)
    else setErr(t('pet.adoptFailed'))
  }

  const phone = width < 760
  const shop = phone ? SHOPS.phone : SHOPS.wide
  const { cell, cells, plate, sign } = shop
  const fit = Math.min(phone ? 1.2 : 1, width / shop.w)
  const picked = step === 'browse' ? null : breed
  const near = step === 'open' || step === 'name'
  const zoom = near ? (phone ? 1.62 : 1.78) : 1
  const unit = cell.h * 0.262                       // one cat unit
  const label = (slug) => t(`pet.breed.${slug}`)

  // Moving in puts the picked cabinet beside the card, or above it on a phone.
  let move = 'translate(0px, 0px)'
  if (near) {
    const [x, y] = cells[KITTENS.findIndex(k => k.slug === breed)]
    const toX = shop.w * (phone ? 0.6 : 0.33), toY = shop.h * (phone ? (step === 'name' ? 0.25 : 0.44) : 0.46)
    move = `translate(${(toX - (x + cell.w / 2) * zoom) * fit}px, ${Math.min(0, toY - (y + cell.h / 2) * zoom) * fit}px)`
  }

  // Night, or every cabinet but the picked one, is one layer multiplied over the picture; white lets it through.
  const lamp = (x, y, w, h) => `radial-gradient(${w}px ${h}px at ${x}px ${y}px, #fff 0, #fff 68%, transparent 100%)`
  const lamps = KITTENS.flatMap(({ slug }, i) => (picked && slug !== picked ? [] : [
    lamp(cells[i][0] + cell.w / 2, cells[i][1] + cell.h / 2, cell.w * 0.74, cell.h * 0.72),
    lamp(cells[i][0] + cell.w / 2, cells[i][1] + cell.h + plate.gap + plate.h / 2, plate.w * 0.72, plate.h),
  ]))
  if (!picked) lamps.push(lamp(sign.x + sign.w / 2, sign.y + sign.h / 2, sign.w * 0.5, sign.h * 0.8))

  return (
    <section ref={rootRef} className={`pet-shop is-${step}${phone ? ' is-phone' : ''}`} aria-label={t('pet.shop.sign')}
             onKeyDown={e => { if (e.key === 'Escape' && step === 'name') back() }}>
      <p className="pet-lead" aria-live="polite">{t(`pet.shop.lead.${step}`, { breed: breed ? label(breed) : '' })}</p>

      {width > 0 && <div className={'pet-shop__frame' + (near ? ' is-near' : '')} style={{ width: shop.w * fit, height: shop.h * fit }}>
        <div className={'pet-shop__scene' + (ready ? ' is-ready' : '')}
             style={{ width: shop.w, height: shop.h, transform: `${move} scale(${fit * zoom})` }}>
          <img className="pet-shop__front" src={shop.src} alt="" onLoad={() => setReady(true)} onError={() => setReady(true)} />
          <span className="pet-shop__sign" style={place(sign.x, sign.y, sign.w, sign.h)} aria-hidden="true">{t('pet.shop.sign')}</span>
          {KITTENS.map(({ slug }, i) => (
            <span key={slug} className="pet-shop__plate" aria-hidden="true"
                  style={place(cells[i][0] + (cell.w - plate.w) / 2, cells[i][1] + cell.h + plate.gap, plate.w, plate.h)}>{label(slug)}</span>
          ))}
          {KITTENS.map(({ slug, look, pose }, i) => {
            const mine = slug === picked
            return (
              <button key={slug} type="button" ref={el => { cellRefs.current[slug] = el }}
                      className={'pet-shop__cell' + (mine ? ' is-picked' : '')} style={place(...cells[i], cell.w, cell.h)}
                      aria-label={t('pet.shop.open', { breed: label(slug) })} disabled={!!picked && (!mine || near)} onClick={() => pick(slug)}>
                <span className="pet-shop__cat" style={{ height: cell.h * 0.915, '--u': `${unit}px` }}>
                  <Kitten look={look} unit={unit} zoom={fit * (mine ? zoom : 1)}
                          pose={!mine ? pose : step === 'pick' ? FACING : step === 'name' && name.trim() ? HAPPY : OUT}
                          clip={mine ? (step === 'pick' ? 'meow' : null) : trick?.slug === slug && !picked ? trick.clip : null} />
                </span>
                <img className="pet-shop__door" src={DOOR} alt="" />
                {mine && step === 'pick' && <span className="pet-shop__meow">{t('pet.shop.meow')}</span>}
              </button>
            )
          })}
          <span className="pet-shop__shade" style={{ backgroundImage: lamps.join(', '), WebkitMaskImage: `url(${shop.src})`, maskImage: `url(${shop.src})` }} />
        </div>

        {step === 'name' && (
          <form className="pet-shop__card" onSubmit={submit}>
            <h2 className="pet-h" ref={titleRef} tabIndex={-1}>{t('pet.shop.title', { breed: label(breed) })}</h2>
            <p className="pet-lead">{t('pet.shop.note')}</p>
            <label className="pet-shop__label" htmlFor="pet-name">{t('pet.nameLabel')}</label>
            <input id="pet-name" ref={nameRef} className="form-control" value={name} maxLength={maxName}
                   placeholder={t('pet.namePlaceholder')} autoComplete="off" onChange={e => { setName(e.target.value); setErr('') }} />
            <div className="pet-shop__meta">
              <span>{name.trim().length}/{maxName}</span>
              {err && <span className="pet-error" role="alert">{err}</span>}
            </div>
            <div className="pet-shop__buttons">
              <button type="button" className="btn btn-outline-secondary" onClick={back} disabled={busy}>{t('pet.shop.back')}</button>
              <button type="submit" className="btn btn-primary" disabled={busy}>
                {busy ? <span className="spinner-border spinner-border-sm" /> : t('pet.shop.take')}
              </button>
            </div>
          </form>
        )}
      </div>}
    </section>
  )
}
