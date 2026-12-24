import React, { useEffect, useLayoutEffect, useRef } from 'react'
import { Hand } from 'lucide-react'
import { errText, useI18n } from '../../i18n'
import { harvestSummary } from '../../lib/farmHarvest'
import './FarmPlay.css'

// One tap for every ripe plot, in a bar under the field: it neither pushes the
// field down nor covers a plot. The answer replaces a toast here: what came in,
// what stayed and why.
export default function HarvestAll({ count, busy, result, free, onHarvest, onSell }) {
  const { t } = useI18n()
  const button = useRef(null), status = useRef(null), pressed = useRef(false)
  // The button goes inert during the request and may be gone after it.
  useEffect(() => {
    if (busy || !pressed.current) return
    pressed.current = false
    if (document.activeElement === document.body || !document.activeElement) (button.current || status.current)?.focus({ preventScroll: true })
  }, [busy, count, result])

  // On a short screen the bar can end below the fold.
  useLayoutEffect(() => { if (result) status.current?.scrollIntoView({ block: 'nearest', behavior: 'instant' }) }, [result])

  const reason = (code, space) => code === 'WAREHOUSE_FULL' && space > 0 ? t('farm.harvestAll.noRoom', { n: space }) : t(`errors.${code}`)
  const lines = []
  let full = false
  if (result?.ok) {
    const { plots, crops, skipped } = harvestSummary(result)
    lines.push(t('farm.harvestAll.done', { count: plots, crops: crops.map(({ crop, n }) => t('farm.harvestAll.item', { n, crop: t(`farm.crop.${crop}`) })).join(t('farm.fx.listJoin')) })
      + (result.farm_xp_awarded ? ` · ${t('farm.xp', { n: result.xp_delta })}` : ''))
    for (const { code, count: left } of skipped) lines.push(t('farm.harvestAll.skipped', { count: left, reason: reason(code, free) }))
    full = skipped.some(row => row.code === 'WAREHOUSE_FULL')
  } else if (result) {
    full = result.code === 'WAREHOUSE_FULL'
    lines.push(full ? reason(result.code, result.params?.space) : errText(result, t))
  }
  return <div className="farm-harvest-all">
    {count > 0 && <button type="button" ref={button} className="farm-sell-all" data-harvest-all disabled={busy} onClick={() => { pressed.current = true; onHarvest() }}>
      <Hand size={20} aria-hidden="true" />{t('farm.harvestAll.button', { n: count })}
    </button>}
    <div className={lines.length ? 'farm-harvest-all-result' : undefined}>
      <div role="status" aria-live="polite" ref={status} tabIndex={-1}>{lines.map(line => <p key={line}>{line}</p>)}</div>
      {full && <button type="button" disabled={busy} onClick={onSell}>{t('farm.menu.goSell')}</button>}
    </div>
  </div>
}
