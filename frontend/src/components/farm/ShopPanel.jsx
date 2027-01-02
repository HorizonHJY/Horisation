import React, { useId, useState } from 'react'
import { Grid2X2, FlaskConical, Lock } from 'lucide-react'
import { useI18n } from '../../i18n'
import { groupShop } from '../../lib/farm'
import { levelName, shopStatus } from '../../lib/farmShop'
import CropArt from './CropArt'
import XpGuide from '../XpGuide'
import './FarmPlay.css'

// How this item is unlocked or paid for, and how far the player is from it.
function UnlockLines({ status, crop, coins, progress }) {
  const { t, lang } = useI18n()
  if (status.kind === 'level') return <>
    <strong>{t('farm.unlockHow.level', { level: status.level, name: levelName(status.target, lang) })}</strong>
    {status.xpShort != null && <span>{t('farm.unlockHow.levelNow', { level: progress.level, name: levelName(progress, lang), xp: progress.xp, n: status.xpShort })}</span>}
  </>
  if (status.kind === 'coins') return <>
    <strong>{t(crop ? 'farm.unlockHow.coins' : 'farm.cost', { n: status.price })}</strong>
    <span>{t(status.ok ? 'farm.unlockHow.coinsEnough' : 'farm.unlockHow.coinsShort', { coins, n: status.short })}</span>
  </>
  return null
}

export default function ShopPanel({ shop, me, busy, result, onBuy }) {
  const { t, lang } = useI18n()
  const [guide, setGuide] = useState(false)
  const [pressed, setPressed] = useState(null)
  const id = useId()
  const { progress, levels } = shop
  const guideButton = progress && levels && shop.xp_sources && <button type="button" data-xp-guide onClick={() => setGuide(true)}>{t('farm.xpGuide.open')}</button>
  return <div className="farm-shop">
    {progress && <div className="farm-row farm-shop-status">
      <div className="farm-row-copy">
        <p><strong>{t('farm.unlockHow.you', { coins: me.coins, level: progress.level, name: levelName(progress, lang), xp: progress.xp })}</strong></p>
        <p>{progress.next_xp == null ? t('farm.unlockHow.topLevel')
          : t('farm.unlockHow.next', { n: progress.next_xp - progress.xp, level: progress.level + 1, name: lang === 'zh' ? progress.next_level_name : progress.next_level_name_en })}</p>
        <p className="farm-hint">{t('farm.unlockHow.explain')}</p>
      </div>
      {guideButton}
    </div>}
    {groupShop(shop).map(category => <section key={category.key}>
      <div className="farm-shop-heading"><h2>{t(`farm.cat.${category.key}`)}</h2>
        {category.items.some(item => item.unlock_level != null && !item.unlocked) && guideButton}</div>
      <div className="farm-shop-rows">{category.items.map(item => {
        const crop = item.slug !== 'plot' && item.slug !== 'fertilizer'
        const purchase = crop ? { item_type: 'unlock', crop: item.slug } : { item_type: item.slug }
        const status = shopStatus(item, { coins: me.coins, progress, levels })
        const reasonId = `${id}-${item.slug}`
        return <div className="farm-row farm-shop-card" key={item.slug} data-shop-item={item.slug} data-unlock={status.kind}>
          {crop ? <CropArt crop={item.slug} size={140} packet /> : item.slug === 'plot' ? <Grid2X2 className="farm-supply-art" size={90} aria-hidden="true" /> : <FlaskConical className="farm-supply-art" size={90} aria-hidden="true" />}
          <div className="farm-row-copy"><h3>{crop ? t(`farm.crop.${item.slug}`) : t(item.slug === 'plot' ? 'farm.plotItem' : 'farm.fertilizer')}</h3>
            {crop ? <><p>{t('farm.seedInfo', { coins: item.seed, hours: item.hours })}</p><p>{t('farm.price', { n: item.today_price })} {item.is_hot && <span className="farm-badge">{t('farm.hot')}</span>}</p><small>{item.limit != null ? t('farm.planted', { n: item.planted_now, limit: item.limit }) : t('farm.plantedCount', { n: item.planted_now })}{item.limit != null && item.planted_now >= item.limit && ` · ${t('farm.unlockHow.plotLimit')}`}{item.tree && ` · ${t('farm.pit.shopHint')}`}</small></>
              : <p>{item.slug === 'fertilizer' ? t('farm.fertilizerInfo', { minutes: item.minutes, n: me.items.fertilizer }) : item.next_slot == null ? t('farm.maxPlots') : t('farm.nextPlot', { n: item.next_slot + 1 })}</p>}
            {item.slug === 'durian' && <p>{t('farm.durianInfo')}</p>}
          </div>
          {status.kind !== 'unlocked' && status.kind !== 'maxed' && <div className="farm-unlock" id={reasonId}><UnlockLines status={status} crop={crop} coins={me.coins} progress={progress} /></div>}
          {/* A finished item has nothing to press, so it gets a label instead of a dead button. */}
          {status.kind === 'unlocked' || status.kind === 'maxed' ? <span className="farm-badge">{t(crop ? 'farm.unlocked' : 'farm.maxPlots')}</span>
            // aria-disabled, not disabled: the button stays reachable, so a screen reader can read the reason.
            : <button type="button" disabled={busy} aria-disabled={!status.ok || undefined} aria-describedby={reasonId} onClick={() => { if (status.ok) { setPressed(item.slug); onBuy(purchase) } }}>
              {!status.ok && <Lock size={16} aria-hidden="true" />}{t(busy && pressed === item.slug ? 'farm.buying' : status.kind === 'level' ? 'farm.unlockHow.locked' : crop ? 'farm.unlock' : 'farm.buy', { level: item.unlock_level })}
            </button>}
          {/* The page's own notice is far above a long shop; it is the one read out. */}
          {result && !busy && pressed === item.slug && <p className="farm-hint farm-shop-result" aria-hidden="true">{result}</p>}
        </div>
      })}</div>
    </section>)}
    {guide && <XpGuide level={progress.level} levels={levels} sources={shop.xp_sources} onClose={() => setGuide(false)} />}
  </div>
}
