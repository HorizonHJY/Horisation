import React, { useState } from 'react'
import { ConfirmDialog } from '../Modal'
import { useI18n } from '../../i18n'
import { sellTotal } from '../../lib/farm'
import CropArt from './CropArt'
import PriceHistory from './PriceHistory'
import './FarmPlay.css'

function StockHistory({ crop, day }) {
  const { t } = useI18n()
  const [open, setOpen] = useState(false)
  const [days, setDays] = useState(7)
  const id = `farm-stock-history-${crop}`
  return <>
    <button type="button" className="farm-price-toggle" aria-expanded={open} aria-controls={open ? id : undefined} aria-label={t('farm.history.title', { crop: t(`farm.crop.${crop}`) })} onClick={() => setOpen(o => !o)}>{t('farm.history.open')}</button>
    {open && <div id={id}><PriceHistory crop={crop} day={day} days={days} onDays={setDays} /></div>}
  </>
}

export default function WarehousePanel({ warehouse, day, busy, notice, onPrepare, onSell }) {
  const { t } = useI18n()
  const [quantities, setQuantities] = useState({})
  const [confirm, setConfirm] = useState(false)
  const items = warehouse.items
  const prices = Object.fromEntries(items.map(i => [i.crop, i.today_price]))
  const all = items.map(({ crop, quantity }) => ({ crop, quantity }))
  return <section className="farm-warehouse">
    <div className="farm-panel-heading"><h2>{t('farm.tabs.warehouse')} · {warehouse.total}/{warehouse.cap}</h2><button className="farm-sell-all" disabled={busy || !items.length} onClick={() => { onPrepare(); setConfirm(true) }}>{t('farm.sellAll')}</button></div>
    {!items.length && <p className="farm-empty">{t('farm.emptyWarehouse')}</p>}
    <div className="farm-stock-grid">{items.map(item => {
      const draft = quantities[item.crop] ?? item.quantity
      const quantity = draft === '' ? '' : Math.min(item.quantity, draft)
      return <form className="farm-row farm-stock" key={item.crop} onSubmit={async e => { e.preventDefault(); await onSell([{ crop: item.crop, quantity }]) }}>
        <CropArt crop={item.crop} size={140} /><div className="farm-row-copy"><h3>{t(`farm.crop.${item.crop}`)}</h3><p>{t('farm.stock', { n: item.quantity })} · {t('farm.price', { n: item.today_price })}</p>{item.is_hot && <span className="farm-badge">{t('farm.hot')}</span>}</div>
        <div className="farm-quantity"><label htmlFor={`farm-qty-${item.crop}`}>{t('farm.quantity')}</label><div className="farm-stepper"><button type="button" disabled={busy || !Number.isInteger(quantity) || quantity <= 1} aria-label={t('farm.decrease', { crop: t(`farm.crop.${item.crop}`) })} onClick={() => setQuantities(q => ({ ...q, [item.crop]: quantity - 1 }))}>−</button><input id={`farm-qty-${item.crop}`} type="number" min="1" max={item.quantity} step="1" required value={quantity} disabled={busy} onChange={e => setQuantities(q => ({ ...q, [item.crop]: e.target.value === '' ? '' : Number(e.target.value) }))} /><button type="button" disabled={busy || !Number.isInteger(quantity) || quantity >= item.quantity} aria-label={t('farm.increase', { crop: t(`farm.crop.${item.crop}`) })} onClick={() => setQuantities(q => ({ ...q, [item.crop]: quantity + 1 }))}>+</button></div></div>
        <button type="submit" disabled={busy || !Number.isInteger(quantity) || quantity < 1 || quantity > item.quantity}>{t('farm.sell')}</button>
        <StockHistory crop={item.crop} day={day} />
      </form>
    })}</div>
    {confirm && <ConfirmDialog title={t('farm.sellAll')} message={<>{t('farm.sellConfirm', { n: sellTotal(all, prices) })}{notice && <span className="d-block mt-2" role="alert">{notice}</span>}</>} confirmLabel={t('farm.sellAll')} destructive={false} busy={busy} onClose={() => setConfirm(false)} onConfirm={async () => { if (await onSell(all)) setConfirm(false) }} />}
  </section>
}
