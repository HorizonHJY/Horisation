import React from 'react'
import { useI18n } from '../../i18n'
import CropArt from './CropArt'

export default function PriceBoard({ board }) {
  const { t } = useI18n()
  return <section className="farm-price-board">
    <h2>{t('farm.tabs.prices')}</h2>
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
        return <tr key={item.slug} data-crop={item.slug}>
          <th scope="row"><div className="farm-price-crop"><CropArt crop={item.slug} size={40} /><div>
            <span>{t(`farm.crop.${item.slug}`)}</span>
            {item.is_hot && <span className="farm-badge">{t('farm.hot')}</span>}
          </div></div></th>
          <td>{item.price}</td>
          <td>{item.prev_price}</td>
          <td><span aria-label={t(`farm.prices.${change}`, { n })}>{direction ? `${direction > 0 ? '↑' : '↓'} ${n}%` : '—'}</span></td>
        </tr>
      })}</tbody>
    </table>
  </section>
}
