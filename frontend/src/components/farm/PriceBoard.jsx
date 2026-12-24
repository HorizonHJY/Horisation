import React, { useState } from 'react'
import { useI18n } from '../../i18n'
import CropArt from './CropArt'
import PriceHistory from './PriceHistory'
import './FarmPlay.css'

export default function PriceBoard({ board }) {
  const { t } = useI18n()
  const [open, setOpen] = useState(null)
  const [days, setDays] = useState(7)
  return <section className="farm-price-board">
    <h2>{t('farm.tabs.prices')}</h2>
    <p className="farm-hint">{t('farm.history.hint')}</p>
    <table className="farm-prices">
      <caption>{t('farm.prices.date', { day: board.day })}</caption>
      <thead><tr>
        <th scope="col">{t('farm.prices.crop')}</th>
        <th scope="col">{t('farm.prices.today')}</th>
        <th scope="col">{t('farm.prices.yesterday')}</th>
        <th scope="col">{t('farm.prices.change')}</th>
      </tr></thead>
      <tbody>{board.items.map(item => {
        const direction = Math.sign(item.price - item.prev_price)
        const n = (Math.abs(item.price - item.prev_price) / item.prev_price * 100).toFixed(1)
        const change = direction > 0 ? 'up' : direction < 0 ? 'down' : 'unchanged'
        const expanded = open === item.slug
        const panelId = `farm-history-${item.slug}`
        return <React.Fragment key={item.slug}>
          {/* The button is the control; its click bubbles here, so the whole row is the target. */}
          <tr data-crop={item.slug} className="farm-price-row" onClick={() => setOpen(expanded ? null : item.slug)}>
            <th scope="row"><button type="button" className="farm-price-toggle" aria-expanded={expanded} aria-controls={expanded ? panelId : undefined}>
              <span className="farm-price-crop"><CropArt crop={item.slug} size={40} /><span className="farm-price-name">
                <span>{t(`farm.crop.${item.slug}`)}</span>
                {item.is_hot && <span className="farm-badge">{t('farm.hot')}</span>}
              </span></span>
            </button></th>
            <td>{item.price}</td>
            <td>{item.prev_price}</td>
            <td><span aria-label={t(`farm.prices.${change}`, { n })}>{direction ? `${direction > 0 ? '↑' : '↓'} ${n}%` : '—'}</span></td>
          </tr>
          {expanded && <tr className="farm-price-detail"><td colSpan={4} id={panelId}><PriceHistory crop={item.slug} day={board.day} days={days} onDays={setDays} /></td></tr>}
        </React.Fragment>
      })}</tbody>
    </table>
  </section>
}
