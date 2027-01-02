import React, { useEffect, useLayoutEffect, useRef, useState } from 'react'
import { api } from '../api'
import { useI18n } from '../i18n'
import { LOOKS, lookOf } from '../lib/cat3d'
import { CLIPS, ONCE, STAND, mix } from '../lib/catClips'
import { SHOPS } from '../lib/petShop'
import KittenWorker from '../lib/kittenWorker?worker'
import { catCanvasStyle, paintCat, putCat } from './CatCanvas'

/**
 * Adoption at the pet shop: every breed is a kitten in its own cabinet.
 *
 *   <PetShop maxName={12} onAdopted={setPet} />
 *
 * browse → pick (it meows) → open (the page moves in, the door swings, it steps forward) → name
 * (the card). The shop front is a picture described in lib/petShop.js; the cats are the site's own
 * renderer. Under `prefers-reduced-motion` a tap goes straight to the card.
 */
const HOME = {                 // what it does when nobody asks: `rest` on a loop, a trick now and then; `still` is the picture under reduced motion
  blue: { yaw: -0.35, tricks: ['groom', 'meow'] },
  tuxedo: { yaw: 0.12, tricks: ['meow', 'groom'] },
  calico: { yaw: 0.8, tricks: ['play'], still: 'play' },
  golden: { yaw: 0.45, rest: 'idle', tricks: ['groom', 'meow'], tail: 0.75 },
  black: { yaw: -0.1, tricks: ['play', 'groom'] },
  siamese: { yaw: 0.5, tricks: ['groom', 'meow'] },
  mainecoon: { yaw: -0.3, tricks: ['groom', 'meow'] },
  tabby: { yaw: 0.35, tricks: ['play', 'groom'] },
  ragdoll: { yaw: 0.2, tricks: ['meow', 'play'] },
}
const ASKED = {                // what the picked one does instead
  pick: s => CLIPS.meow(s),
  out: s => ({ ...CLIPS.idle(s), tp: 1.1, yaw: 0.3 }),
  happy: s => ({ ...CLIPS.sit(s), joy: 1, open: 0, hR: 0.14 }),
}
const KITTENS = Object.keys(LOOKS).map(slug => ({ slug, look: lookOf(slug, 'kitten'), home: { rest: 'sit', yaw: 0, tricks: ['groom', 'meow'], ...HOME[slug] } }))

const NEXT = { pick: ['open', 800], open: ['name', 900] }
const FADE_S = 0.28
const DRAW_MS = 9              // one drawing may take this long; a slower phone gets fewer pixels, down to 40 a cat unit
const isStill = () => !!window.matchMedia?.('(prefers-reduced-motion: reduce)').matches

/**
 * All nine live at once, each on its own clock. Two workers draw them, the picked one first and then the one
 * that has waited longest, so the page itself stays free: a slow phone gets fewer, coarser pictures, never a stall.
 * `ask(slug)` → what that kitten was asked to do (a key of ASKED), `full(slug)` → pixels per cat unit.
 */
function useKittens(canvases, ask, full, shown) {
  const live = useRef(null)
  live.current = { ask, full }
  const cats = useRef(null)
  cats.current ||= KITTENS.map(k => ({ ...k, at: 0, until: 0 }))

  const poseOf = (c, ts, still) => {
    const { rest, tricks, yaw, tail } = c.home, asked = live.current.ask(c.slug)
    if (asked !== c.asked || ts >= c.until) {
      const trick = !still && c.clip === rest && !c.asked && !asked
      c.clip = trick ? tricks[Math.floor(Math.random() * tricks.length)] : (still && c.home.still) || rest
      c.asked = asked; c.since = ts; c.from = c.pose
      c.phase = still ? 1.3 : trick ? 0 : Math.random() * 60
      // The first tricks come soon after the doors are on screen, then every few seconds.
      c.until = asked || still ? Infinity : ts + 1000 * (trick ? ONCE[c.clip] : (c.from ? 2 : 0.3) + Math.random() * 4)
    }
    const s = (ts - c.since) / 1000
    const now = asked ? { ...STAND, ...ASKED[asked](s) }
      : { ...STAND, ...CLIPS[c.clip](s + c.phase), yaw, ...(tail && c.clip === rest && { tp: tail }) }
    c.at = ts
    return (c.pose = c.from && s < FADE_S && !still ? mix(c.from, now, s / FADE_S) : now)
  }

  useLayoutEffect(() => {
    if (!shown || isStill()) return undefined
    const all = [...cats.current]
    let fine = 40, cost = 0      // pixels per cat unit this device keeps up with; ms per pixel², measured
    all.forEach(c => { c.busy = false; paintCat(canvases.current[c.slug], poseOf(c, performance.now()), c.look, fine) })
    const free = [new KittenWorker(), new KittenWorker()], workers = [...free]
    workers.forEach(w => {
      w.onmessage = ({ data }) => {
        free.push(w)
        all.find(c => c.slug === data.slug).busy = false
        putCat(canvases.current[data.slug], data)
        const ms = data.ms / data.px ** 2
        cost += (ms - cost) * (cost ? 0.05 : 1)
        const can = Math.sqrt(DRAW_MS / cost)
        if (Math.abs(can - fine) > 6) fine = Math.max(40, 8 * Math.round(can / 8))
        send()
      }
    })
    // Called on every frame and whenever a worker comes back, so neither waits for the next frame with nothing to do.
    const send = () => {
      if (document.hidden) return
      const ts = performance.now()
      all.sort((a, b) => !!b.asked - !!a.asked || a.at - b.at)
      for (const c of all) {
        if (!free.length) break
        if (c.busy || ts - c.at < (c.clip === c.home.rest && !c.asked ? 46 : 29)) continue      // resting: 20 a second is plenty
        c.busy = true
        const pose = poseOf(c, ts)
        free.pop().postMessage({ slug: c.slug, pose, px: Math.min(fine * (c.asked ? 2 : 1), live.current.full(c.slug)) })
      }
    }
    const tick = () => { send(); id = requestAnimationFrame(tick) }
    let id = requestAnimationFrame(tick)
    return () => { cancelAnimationFrame(id); workers.forEach(w => w.terminate()) }
  }, [shown])
  useLayoutEffect(() => {
    if (!shown || !isStill()) return
    cats.current.forEach(c => {
      const px = full(c.slug)
      if (c.still === ask(c.slug) + px) return           // nothing changed for this one
      paintCat(canvases.current[c.slug], poseOf(c, 0, true), c.look, px)
      c.still = c.asked + px
    })
  })
}

const place = (x, y, w, h) => ({ left: x, top: y, width: w, height: h })

export default function PetShop({ maxName, onAdopted }) {
  const { t } = useI18n()
  const [width, setWidth] = useState(0)
  const [ready, setReady] = useState(false)         // the picture of the shop is in
  const [step, setStep] = useState('browse')
  const [breed, setBreed] = useState(null)
  const [name, setName] = useState('')
  const [busy, setBusy] = useState(false)
  const [err, setErr] = useState('')
  const rootRef = useRef(null)
  const titleRef = useRef(null)
  const nameRef = useRef(null)
  const cellRefs = useRef({})
  const catRefs = useRef({})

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
    if (!NEXT[step]) return undefined
    const id = setTimeout(() => setStep(NEXT[step][0]), NEXT[step][1])
    return () => clearTimeout(id)
  }, [step])

  const pick = (slug) => {
    if (step !== 'browse') return
    setBreed(slug); setErr(''); setName('')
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
  useKittens(catRefs,
    slug => (slug !== picked ? null : step === 'pick' ? 'pick' : step === 'name' && name.trim() ? 'happy' : 'out'),
    slug => Math.min(120, unit * fit * (slug === picked ? zoom : 1) * 2), width > 0)

  // Moving in puts the picked cabinet beside the card, or above it on a phone.
  let move = 'translate(0px, 0px)'
  if (near) {
    const [x, y] = cells[KITTENS.findIndex(k => k.slug === breed)]
    const toX = shop.w * (phone ? 0.6 : 0.33), toY = shop.h * (phone ? (step === 'name' ? 0.25 : 0.44) : 0.46)
    const end = phone ? -Infinity : shop.h * (1 - zoom)          // the picture's foot stays on the frame; on a phone the card hides it
    move = `translate(${(toX - (x + cell.w / 2) * zoom) * fit}px, ${Math.max(end, Math.min(0, toY - (y + cell.h / 2) * zoom)) * fit}px)`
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
      {width > 0 && <div className={'pet-shop__frame' + (near ? ' is-near' : '')} style={{ width: shop.w * fit, height: shop.h * fit }}>
        <div className={'pet-shop__scene' + (ready ? ' is-ready' : '')}
             style={{ width: shop.w, height: shop.h, transform: `${move} scale(${fit * zoom})` }}>
          <img className="pet-shop__front" src={shop.src} alt="" onLoad={() => setReady(true)} onError={() => setReady(true)} />
          <span className="pet-shop__sign" style={place(sign.x, sign.y, sign.w, sign.h)} aria-hidden="true">{t('pet.shop.sign')}</span>
          {KITTENS.map(({ slug }, i) => (
            <span key={slug} className="pet-shop__plate" aria-hidden="true"
                  style={place(cells[i][0] + (cell.w - plate.w) / 2, cells[i][1] + cell.h + plate.gap, plate.w, plate.h)}>{label(slug)}</span>
          ))}
          {KITTENS.map(({ slug }, i) => {
            const mine = slug === picked
            return (
              <button key={slug} type="button" ref={el => { cellRefs.current[slug] = el }}
                      className={'pet-shop__cell' + (mine ? ' is-picked' : '')} style={place(...cells[i], cell.w, cell.h)}
                      aria-label={t('pet.shop.open', { breed: label(slug) })} disabled={!!picked && (!mine || near)} onClick={() => pick(slug)}>
                <span className="pet-shop__cat" style={{ height: cell.h * 0.915, '--u': `${unit}px` }}>
                  <canvas ref={el => { catRefs.current[slug] = el }} style={catCanvasStyle(unit)} />
                </span>
                <img className="pet-shop__door" src={shop.door} alt="" />
                {mine && step === 'pick' && <span className="pet-shop__meow">{t('pet.shop.meow')}</span>}
              </button>
            )
          })}
          <span className="pet-shop__shade" style={{ backgroundImage: lamps.join(', '), WebkitMaskImage: `url(${shop.src})`, maskImage: `url(${shop.src})` }} />
        </div>

        {step === 'name' && (
          <form className="pet-shop__card" onSubmit={submit}>
            <h2 className="pet-h" ref={titleRef} tabIndex={-1}>{t('pet.shop.title', { breed: label(breed) })}</h2>
            <label className="visually-hidden" htmlFor="pet-name">{t('pet.nameLabel')}</label>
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
