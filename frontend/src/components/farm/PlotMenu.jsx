import React, { useEffect, useLayoutEffect, useRef, useState } from 'react'
import { FlaskConical, Hand, Shovel, X } from 'lucide-react'
import Modal from '../Modal'
import { useI18n } from '../../i18n'
import { detailText, growthInfo, isPit, menuModel, plotDetails, plotName } from '../../lib/farm'
import { arc, placeMenu, radialLayout } from '../../lib/radialMenu'
import CropArt from './CropArt'
import PlotRing from './PlotRing'

function safeArea() {
  const probe = document.createElement('div')
  probe.style.cssText = 'position:fixed;visibility:hidden;pointer-events:none;padding:env(safe-area-inset-top) env(safe-area-inset-right) env(safe-area-inset-bottom) env(safe-area-inset-left)'
  document.body.appendChild(probe)
  const style = getComputedStyle(probe)
  const area = { top: parseFloat(style.paddingTop) || 0, right: parseFloat(style.paddingRight) || 0, bottom: parseFloat(style.paddingBottom) || 0, left: parseFloat(style.paddingLeft) || 0 }
  probe.remove()
  return area
}

/**
 * The ring menu for one of the owner's plots. Seeds (or fertilizer) on the upper
 * half; shovel, close and hand below, always in the same place. Built on the
 * shared Modal for focus trap, Escape, scroll lock and focus return to the plot.
 * It renders the latest `plot` on every tick, so a crop that ripens while the
 * menu is open lights the hand by itself.
 */
export default function PlotMenu({ plot, me, crops, now, busy, error, lastCrop, notice, guide, onPlant, onHarvest, onUproot, onFertilize, onUpgrade, onGoWarehouse, onClose }) {
  const { t } = useI18n()
  const model = menuModel({ plot, me, crops, now, busy })
  const ringCount = model.seeds.length || (model.fertilizer ? 1 : 0)
  const [measured, setMeasured] = useState(null)
  const [hint, setHint] = useState(null)
  const [peek, setPeek] = useState(null)
  const [armed, setArmed] = useState(null) // the tool ('shovel' or 'upgrade') whose next tap counts
  const root = useRef(null)
  const armedAt = useRef(0)
  const title = isPit(plot) ? t('farm.pit.menuTitle') : t('farm.menu.title', { n: plot.slot + 1 })

  // Only the measurement is state. The ring itself is derived on every render,
  // so it can never lag behind the buttons (harvest turns no seeds into eleven).
  // The tile is measured again whenever it, the scene or the window changes size,
  // so the ring drawn here stays on the tile's own ring.
  useLayoutEffect(() => {
    const tile = document.querySelector(`.farm-land[data-slot="${plot.slot}"]`)
    const measure = () => {
      const rect = tile?.getBoundingClientRect()
      const viewport = { width: document.documentElement.clientWidth, height: window.innerHeight }
      const safe = safeArea()
      const bar = document.querySelector('.topbar')?.getBoundingClientRect()
      setMeasured({ viewport, rect: rect && { left: rect.left, top: rect.top, width: rect.width, height: rect.height },
        anchor: rect ? { x: rect.left + rect.width / 2, y: rect.top + rect.height / 2 } : { x: viewport.width / 2, y: viewport.height / 2 },
        insets: { top: Math.max(safe.top, bar?.bottom || 0) + 8, right: safe.right + 8, bottom: safe.bottom + 8, left: safe.left + 8 } })
    }
    measure()
    // At most once a frame, and never for the menu's own scrolling row of seeds.
    let frame = 0
    const later = e => { if (e?.target?.nodeType === 1 && root.current?.contains(e.target)) return; if (!frame) frame = requestAnimationFrame(() => { frame = 0; measure() }) }
    const observer = typeof ResizeObserver === 'function' ? new ResizeObserver(() => later()) : null
    // The page is watched too: a banner arriving above the scene moves the tile without resizing it.
    if (tile) for (const el of [tile, tile.closest('.farm-scene'), tile.closest('.farm-page')]) if (el) observer?.observe(el)
    window.addEventListener('resize', later)
    window.addEventListener('scroll', later, true)
    return () => { cancelAnimationFrame(frame); observer?.disconnect(); window.removeEventListener('resize', later); window.removeEventListener('scroll', later, true) }
  }, [plot.slot])
  const layout = measured ? radialLayout({ seeds: ringCount, width: measured.viewport.width }) : null
  const centre = layout && placeMenu({ anchor: measured.anchor, box: layout.box, viewport: measured.viewport, insets: measured.insets })
  const spot = centre && measured.rect && { left: measured.rect.left - centre.x, top: measured.rect.top - centre.y, width: measured.rect.width, height: measured.rect.height }

  // A new plot state or a write in flight makes an old explanation stale.
  useEffect(() => { setHint(null); setArmed(null); setPeek(null) }, [model.state, plot.crop_seq, plot.soil, busy])
  useEffect(() => {
    if (!armed) return
    const timer = setTimeout(() => setArmed(null), armed === 'upgrade' ? 8000 : 3000)
    return () => clearTimeout(timer)
  }, [armed])
  const placed = !!layout
  // After Modal's own mount focus (and React's dev double-mount), move to the
  // control this state is about: the guide's carrot, or the hand on a ripe plot.
  useEffect(() => {
    if (!placed) return
    const target = guide === 'plant' ? '[data-seed="carrot"]' : model.state === 'ripe' ? '[data-tool="hand"]' : null
    if (!target) return
    const frame = requestAnimationFrame(() => root.current?.querySelector(target)?.focus({ preventScroll: true }))
    return () => cancelAnimationFrame(frame)
  }, [placed]) // eslint-disable-line react-hooks/exhaustive-deps

  // A control that had focus can leave with its state (fertilizer when the crop
  // ripens, seeds after planting fails over, the upgrade at the best soil). Focus must stay inside the dialog,
  // or Escape and the focus trap stop working.
  useLayoutEffect(() => {
    if (!placed || root.current?.contains(document.activeElement)) return
    root.current?.querySelector(model.state === 'ripe' ? '[data-tool="hand"]' : '[data-tool="close"]')?.focus({ preventScroll: true })
  }, [placed, model.state, ringCount, !!model.upgrade])

  const sell = { label: t('farm.menu.goWarehouse'), run: onGoWarehouse }
  const explain = (text, cta) => { setArmed(null); setHint({ text, cta }) }
  const seedPrice = seed => seed.free ? t('farm.menu.free') : t('farm.cost', { n: seed.price })
  const pickSeed = seed => {
    if (busy) return
    if (seed.reason === 'coins') return explain(t('farm.menu.needCoins', { n: seed.short }), sell)
    if (seed.reason === 'limit') return explain(t('farm.menu.atLimit', { crop: t(`farm.crop.${seed.slug}`), limit: seed.limit }))
    onPlant(seed.slug)
  }
  const useFertilizer = () => {
    if (busy) return
    if (model.fertilizer.reason) return explain(t(model.fertilizer.reason === 'used' ? 'farm.menu.fertilizerUsed' : 'farm.menu.noFertilizer'))
    onFertilize()
  }
  // Two taps for what cannot be taken back. A double tap is one decision, not two: give the warning time to be read.
  const confirmed = name => {
    if (armed !== name) { setHint(null); armedAt.current = Date.now(); setArmed(name); return false }
    if (Date.now() - armedAt.current < 500) return false
    setArmed(null)
    return true
  }
  const shovel = () => {
    if (busy) return
    if (model.shovel.reason) return explain(t(`farm.menu.shovel.${model.shovel.reason}`))
    if (confirmed('shovel')) onUproot(plot.crop_seq)
  }
  const up = guide ? null : model.upgrade
  const upgrade = () => {
    if (busy) return
    if (up.reason === 'plots') return explain(t('errors.NEED_ALL_PLOTS', { n: up.missing }))
    if (up.reason === 'coins') return explain(t('farm.menu.needCoins', { n: up.short }), sell)
    if (confirmed('upgrade')) onUpgrade(up.level - 1)
  }
  const hand = () => {
    if (busy) return
    if (model.hand.reason) return explain(t(`farm.menu.hand.${model.hand.reason}`))
    onHarvest()
  }

  const info = growthInfo(plot, now)
  const serverError = error && (error.code === 'WAREHOUSE_FULL' ? { text: t('farm.menu.warehouseFull'), cta: { label: t('farm.menu.goSell'), run: onGoWarehouse } }
    : error.code === 'INSUFFICIENT_COINS' && error.params?.need != null ? { text: t('farm.menu.needCoins', { n: error.params.need - error.params.have }), cta: sell }
    : { text: error.text })
  const alert = armed === 'upgrade' && up ? { calm: true, text: t('farm.menu.upgradeConfirm', { price: up.price, soil: t(`farm.soil.${up.level}`), n: up.bonus })
      + (up.faster ? t('farm.menu.upgradeFaster', { n: up.faster }) : '') + t(plot.crop ? 'farm.menu.upgradeNext' : 'farm.menu.upgradeFinal') }
    : armed === 'shovel' ? { text: t(plot.crop === 'durian' ? 'farm.menu.uprootConfirmDurian' : 'farm.menu.uprootConfirm') } : hint || serverError
  // Announced: only what just happened. The countdown lines change every second
  // and stay outside the live region.
  const status = alert ? null : busy ? t('farm.menu.working') : notice
  const lines = alert || busy ? []
    : peek ? [`${t(`farm.crop.${peek.slug}`)} · ${seedPrice(peek)} · ${t('farm.menu.hours', { n: peek.hours })}`]
    : plot.crop ? [...plotDetails(plot, now).map(line => detailText(line, t)), ...(plot.durian && model.state !== 'checking' ? [t('farm.durianCycle', { n: plot.durian.fruits_taken + 1 })] : [])] : []
  const at = point => ({ '--x': `${point.x}px`, '--y': `${point.y}px` })
  const seedButton = (seed, style) => <button type="button" key={seed.slug} data-seed={seed.slug} style={style}
    className={`farm-menu-btn farm-menu-seed${guide === 'plant' && seed.slug === 'carrot' ? ' farm-menu-btn--guide' : ''}${lastCrop === seed.slug ? ' farm-menu-btn--last' : ''}`}
    aria-label={t('farm.menu.seedLabel', { crop: t(`farm.crop.${seed.slug}`), price: seedPrice(seed) })} aria-disabled={seed.disabled || undefined}
    onClick={() => pickSeed(seed)} onMouseEnter={() => setPeek(seed)} onMouseLeave={() => setPeek(null)} onFocus={() => setPeek(seed)} onBlur={() => setPeek(null)}>
    <CropArt crop={seed.slug} size={30} ground={false} /><span className="farm-menu-price">{seed.free ? t('farm.menu.free') : seed.price}</span>
  </button>

  return <Modal onClose={busy ? () => {} : onClose} title={title} scrollable={false} className="farm-menu-dialog" backdropClassName="farm-menu-backdrop">
    {({ titleId }) => <div ref={root} className={`farm-ui farm-menu${placed ? ' farm-menu--placed' : ''}`} data-state={model.state} data-mode={layout?.mode}
      style={centre ? { left: centre.x, top: centre.y } : undefined}>
      <h2 id={titleId} className="visually-hidden">{title}</h2>
      {spot && <PlotRing style={spot} />}
      {layout && <div className="farm-menu-centre" style={{ '--r': `${layout.centre}px` }}>
        {model.state === 'checking' ? <strong>{t('farm.menu.checking')}</strong>
          : plot.crop ? <><strong>{t(`farm.crop.${plot.crop}`)}</strong><span>{t(model.state === 'growing' ? `farm.stage.${info.stage}` : `farm.state.${model.state}`)}</span></>
          : <><strong>{t('farm.menu.pickSeed')}</strong><span>{plotName(plot, t)}</span></>}
      </div>}
      {layout?.mode === 'ring' && model.seeds.map((seed, i) => seedButton(seed, at(layout.seeds[i])))}
      {layout?.mode === 'scroll' && model.seeds.length > 0 && <div className="farm-menu-row" style={{ top: layout.rowY, width: layout.rowWidth }}>{model.seeds.map(seed => seedButton(seed))}</div>}
      {layout && model.fertilizer && <button type="button" data-tool="fertilizer" className="farm-menu-btn" style={at(arc(1, layout.outerR || 114)[0])}
        aria-label={t('farm.menu.fertilizerLabel', { n: model.fertilizer.count })} aria-disabled={model.fertilizer.disabled || undefined} onClick={useFertilizer}>
        <FlaskConical size={22} aria-hidden="true" /><span className="farm-menu-price">×{model.fertilizer.count}</span>
      </button>}
      {layout && <>
        <button type="button" data-tool="shovel" className={`farm-menu-btn farm-menu-tool${armed === 'shovel' ? ' farm-menu-btn--armed' : ''}`} style={at(layout.tools.shovel)}
          aria-label={armed === 'shovel' ? t('farm.menu.uprootConfirm') : t('farm.menu.uproot')} aria-disabled={model.shovel.disabled || undefined} onClick={shovel}><Shovel size={24} aria-hidden="true" /></button>
        <button type="button" data-tool="close" className="farm-menu-btn farm-menu-tool" style={at(layout.tools.close)} aria-label={t('farm.menu.close')}
          aria-disabled={busy || undefined} onClick={() => { if (!busy) onClose() }}><X size={24} aria-hidden="true" /></button>
        <button type="button" data-tool="hand" className={`farm-menu-btn farm-menu-tool${model.hand.disabled ? '' : ' farm-menu-btn--primary'}${guide === 'harvest' && !model.hand.disabled ? ' farm-menu-btn--guide' : ''}`} style={at(layout.tools.hand)}
          aria-label={t('farm.harvest')} aria-disabled={model.hand.disabled || undefined} onClick={hand}><Hand size={24} aria-hidden="true" /></button>
      </>}
      {layout && <div className="farm-menu-caption" style={{ top: layout.tools.close.y + 36, width: Math.min(300, layout.box.right - layout.box.left) }}>
        {alert && <p role="alert" data-calm={alert.calm}>{alert.text}</p>}
        {alert?.cta && <button type="button" className="farm-menu-cta" onClick={alert.cta.run}>{alert.cta.label}</button>}
        {up && <button type="button" data-tool="upgrade" className="farm-menu-cta" aria-disabled={up.disabled || undefined} onClick={upgrade}>
          {t(armed === 'upgrade' ? 'farm.menu.upgradeYes' : up.reason === 'coins' ? 'farm.menu.upgradeShort' : 'farm.menu.upgrade', { soil: t(`farm.soil.${up.level}`), price: up.price, n: up.short })}
        </button>}
        <div role="status" aria-live="polite">{status && <p>{status}</p>}</div>
        {lines.length > 0 && <div className="farm-menu-lines">{lines.map((line, i) => <p key={i}>{line}</p>)}</div>}
      </div>}
    </div>}
  </Modal>
}
