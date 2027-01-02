import React, { useEffect, useLayoutEffect, useRef } from 'react'
import { Hand, Sprout } from 'lucide-react'
import { errText, useI18n } from '../../i18n'
import { harvestSummary } from '../../lib/farmHarvest'
import './FarmPlay.css'

// One tap for the whole field, in a bar under it: it neither pushes the field
// down nor covers a plot. The answer replaces a toast here. `buttons` may be empty;
// a button's `note` is the id of the text that says why it is disabled.
function BatchBar({ buttons, busy, result, lines, full, onSell }) {
  const { t } = useI18n()
  const status = useRef(null), pressed = useRef(null)
  // The button goes inert during the request and may be gone, or stay inert, after it.
  useEffect(() => {
    const button = pressed.current
    if (busy || !button) return
    pressed.current = null
    const active = document.activeElement
    if (active && active !== document.body && !active.disabled) return
    const target = button.isConnected && !button.disabled ? button : status.current
    target?.focus({ preventScroll: true })
  }, [busy, buttons, result])

  // On a short screen the answer can land below the fold or behind the dock. Chromium's scrollIntoView ignores
  // scroll-margin for what is already in the window, so the distance is taken here; once more when the farm has been read.
  useLayoutEffect(() => {
    if (!result) return
    const el = status.current, hidden = el.getBoundingClientRect().bottom + parseFloat(getComputedStyle(el).scrollMarginBottom) - innerHeight
    if (hidden > 0) window.scrollBy({ top: hidden, behavior: 'instant' })
  }, [result, busy])

  return <div className="farm-harvest-all">
    {buttons.length > 0 && <div className="farm-bar-buttons">{buttons.map(({ name, label, icon: Icon = Hand, disabled, note, onRun }) =>
      <button key={name} type="button" className="farm-sell-all" {...{ [`data-${name}`]: '' }} disabled={busy || disabled} aria-describedby={note} onClick={event => { pressed.current = event.currentTarget; onRun() }}>
        <Icon size={20} aria-hidden="true" />{label}
      </button>)}</div>}
    <div className={lines.length || full ? 'farm-harvest-all-result' : undefined}>
      <div role="status" aria-live="polite" ref={status} tabIndex={-1}>{lines.map(line => <p key={line}>{line}</p>)}</div>
      {full && <button type="button" disabled={busy} onClick={onSell}>{t('farm.menu.goSell')}</button>}
    </div>
  </div>
}

export const cropList = (crops, t) => crops.map(({ crop, n }) => t('farm.harvestAll.item', { n, crop: t(`farm.crop.${crop}`) })).join(t('farm.fx.listJoin'))
const xpNote = (result, t) => result.farm_xp_awarded ? ` · ${t('farm.xp', { n: result.xp_delta })}` : ''

// Every ripe plot of your own: what came in, what stayed and why. A long press on the field answers here too.
export default function HarvestAll({ count, busy, result, free, onHarvest, onSell }) {
  const { t } = useI18n()
  const reason = (code, space) => code === 'WAREHOUSE_FULL' && space > 0 ? t('farm.harvestAll.noRoom', { n: space }) : t(`errors.${code}`)
  const lines = []
  let full = false
  if (result?.ok && result.action === 'plant_all') {
    lines.push(t('farm.plantAll.done', { count: result.planted.length, crop: t(`farm.crop.${result.crop}`), cost: result.cost }))
    if (result.skipped.length) lines.push(t('farm.plantAll.skipped', { count: result.skipped.length }))
  } else if (result?.ok) {
    const { plots, crops, skipped } = harvestSummary(result)
    lines.push(t('farm.harvestAll.done', { count: plots, crops: cropList(crops, t) }) + xpNote(result, t))
    for (const { code, count: left } of skipped) lines.push(t('farm.harvestAll.skipped', { count: left, reason: reason(code, free) }))
    full = skipped.some(row => row.code === 'WAREHOUSE_FULL')
  } else if (result) {
    full = result.code === 'WAREHOUSE_FULL'
    lines.push(full ? reason(result.code, result.params?.space) : errText(result, t))
  }
  return <BatchBar busy={busy} result={result} lines={lines} full={full} onSell={onSell} buttons={count > 0 ? [{ name: 'harvest-all', label: t('farm.harvestAll.button', { n: count }), onRun: onHarvest }] : []} />
}

// Why nothing can be taken from a friend's farm now; null when something can.
export const stealBlock = (thief, ready) => ready ? null : thief.steals_today >= thief.steal_cap ? 'DAILY_LIMIT' : thief.warehouse_count >= thief.warehouse_cap ? 'WAREHOUSE_FULL' : 'NOTHING_TO_STEAL'

// What one tap does on a friend's whole farm: steal and help. The buttons always stay; the
// line under the farm's name (`note`) says why nothing can be stolen. A refusal is only reported when it is about
// the thief (day's limit, full warehouse): the rest was never on offer.
const LIMITS = ['DAILY_LIMIT', 'WAREHOUSE_FULL']
export function VisitBar({ ready, helpable, cap, block, note, busy, result, onSteal, onHelp, onSell }) {
  const { t } = useI18n()
  const lines = []
  let stopped = result?.code
  if (result?.ok && result.action === 'help') lines.push(t('farm.helpAll.done', { count: result.helped.length, percent: result.percent }))
  else if (result?.ok) {
    const { crops, skipped } = harvestSummary({ harvested: result.stolen, skipped: result.skipped })
    lines.push(t('farm.stealAll.done', { n: result.gained, crops: cropList(crops, t) }) + xpNote(result, t))
    stopped = skipped.find(row => LIMITS.includes(row.code))?.code
    if (stopped) lines.push(t(`errors.${stopped}`, { cap }))
  } else if (result) lines.push(errText(result, t))
  return <BatchBar busy={busy} result={result} lines={lines} full={(stopped || block) === 'WAREHOUSE_FULL'} onSell={onSell} buttons={[
    { name: 'steal-all', label: t('farm.stealAll.button'), disabled: !ready, note, onRun: onSteal },
    { name: 'help-all', label: t('farm.helpAll.button'), icon: Sprout, disabled: !helpable, onRun: onHelp },
  ]} />
}
