import React from 'react'
import { Grid2X2, FlaskConical } from 'lucide-react'
import { useI18n } from '../../i18n'
import { groupShop } from '../../lib/farm'
import CropArt from './CropArt'

export default function ShopPanel({ shop, me, busy, onBuy }) {
  const { t } = useI18n()
  return <div className="farm-shop">{groupShop(shop).map(category => <section key={category.key}>
    <h2>{t(`farm.cat.${category.key}`)}</h2>
    <div className="farm-shop-rows">{category.items.map(item => {
      const crop = item.slug !== 'plot' && item.slug !== 'fertilizer'
      const purchase = crop ? { item_type: 'unlock', crop: item.slug } : { item_type: item.slug }
      const price = crop ? item.unlock_price : item.price
      const lockedByLevel = crop && !item.unlocked && item.unlock_level != null
      return <div className="farm-row farm-shop-card" key={item.slug} data-shop-item={item.slug}>
        {crop ? <CropArt crop={item.slug} size={140} /> : item.slug === 'plot' ? <Grid2X2 className="farm-supply-art" size={90} aria-hidden="true" /> : <FlaskConical className="farm-supply-art" size={90} aria-hidden="true" />}
        <div className="farm-row-copy"><h3>{crop ? t(`farm.crop.${item.slug}`) : t(item.slug === 'plot' ? 'farm.plotItem' : 'farm.fertilizer')}</h3>
          {crop ? <><p>{t('farm.seedInfo', { coins: item.seed, hours: item.hours })}</p><p>{t('farm.price', { n: item.today_price })} {item.is_hot && <span className="farm-badge">{t('farm.hot')}</span>}</p><small>{t('farm.planted', { n: item.planted_now, limit: item.limit })}</small></> : <p>{item.slug === 'fertilizer' ? t('farm.fertilizerInfo', { minutes: item.minutes, n: me.items.fertilizer }) : item.next_slot == null ? t('farm.maxPlots') : t('farm.nextPlot', { n: item.next_slot + 1 })}</p>}
          {item.slug === 'durian' && <p>{t('farm.durianInfo')}</p>}
          {lockedByLevel && <p>{t('farm.levelUnlock', { level: item.unlock_level })}</p>}
          {price != null && !(crop && item.unlocked) && <small>{t('farm.cost', { n: price })}</small>}
        </div>
        {crop && item.unlocked ? <span className="farm-badge">{t('farm.unlocked')}</span> : <button disabled={busy || lockedByLevel || price == null || me.coins < price} onClick={() => onBuy(purchase)}>{t(crop ? 'farm.unlock' : 'farm.buy')}</button>}
      </div>
    })}</div>
  </section>)}</div>
}
