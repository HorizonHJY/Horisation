import React from 'react'
import Modal from '../Modal'
import { useI18n } from '../../i18n'
import { cropsByLevel, levelName } from '../../lib/farmShop'

// Every number comes from the server's own rule table (xp_db.RULES / LEVELS).
export default function XpGuide({ shop, onClose }) {
  const { t, lang } = useI18n()
  const { progress, levels, xp_sources: sources } = shop
  const crops = cropsByLevel(shop.categories)
  const limit = source => source.kind === 'streak7' ? t('farm.xpGuide.perStreak') : source.per_day ? t('farm.xpGuide.perDay', { count: source.per_day }) : t('farm.xpGuide.noLimit')
  const amount = source => source.by_rating
    ? Object.entries(source.by_rating).sort(([a], [b]) => b - a).map(([stars, xp]) => t('farm.xpGuide.stars', { stars, xp })).join(t('farm.fx.listJoin'))
    : `+${source.xp}`
  return <Modal onClose={onClose} title={t('farm.xpGuide.title')} size="modal-lg">
    {({ titleId }) => <>
      <div className="modal-header">
        <h5 className="modal-title fw-semibold" id={titleId} style={{ fontSize: '1rem' }}>{t('farm.xpGuide.title')}</h5>
        <button type="button" className="btn-close" aria-label={t('common.close')} onClick={onClose} />
      </div>
      <div className="modal-body farm-xp-guide" tabIndex={0}>
        <p>{t('farm.xpGuide.intro')}</p>
        <table>
          <caption>{t('farm.xpGuide.sources')}</caption>
          <thead><tr><th scope="col">{t('farm.xpGuide.action')}</th><th scope="col">{t('farm.xpGuide.xp')}</th><th scope="col">{t('farm.xpGuide.limit')}</th></tr></thead>
          <tbody>{sources.map(source => <tr key={source.kind} data-xp-source={source.kind}><th scope="row">{t(`farm.xpGuide.kind.${source.kind}`)}</th><td>{amount(source)}</td><td>{limit(source)}</td></tr>)}</tbody>
        </table>
        <table>
          <caption>{t('farm.xpGuide.levels')}</caption>
          <thead><tr><th scope="col">{t('farm.xpGuide.level')}</th><th scope="col">{t('farm.xpGuide.need')}</th><th scope="col">{t('farm.xpGuide.unlocks')}</th></tr></thead>
          <tbody>{levels.map(row => <tr key={row.level} aria-current={row.level === progress.level || undefined}>
            <th scope="row">{row.level} · {levelName(row, lang)}{row.level === progress.level && <span className="farm-badge">{t('farm.xpGuide.here')}</span>}</th>
            <td>{row.xp}</td>
            <td>{(crops[row.level] || []).map(slug => t(`farm.crop.${slug}`)).join(t('farm.fx.listJoin')) || '—'}</td>
          </tr>)}</tbody>
        </table>
      </div>
      <div className="modal-footer"><button type="button" className="btn btn-secondary" onClick={onClose}>{t('common.close')}</button></div>
    </>}
  </Modal>
}
