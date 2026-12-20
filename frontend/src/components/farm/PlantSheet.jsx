import React from 'react'
import Modal from '../Modal'
import { useI18n } from '../../i18n'
import CropArt from './CropArt'

export default function PlantSheet({ slot, crops, me, busy, notice, onPlant, onClose }) {
  const { t } = useI18n()
  return <Modal title={t('farm.plantTitle', { n: slot + 1 })} onClose={busy ? () => {} : onClose} className="farm-sheet">
    {({ titleId }) => <>
      <div className="modal-header"><h2 id={titleId} className="modal-title">{t('farm.plantTitle', { n: slot + 1 })}</h2><button className="btn-close" aria-label={t('common.close')} disabled={busy} onClick={onClose} /></div>
      <div className="modal-body farm-ui farm-plant-list">
        {notice && <p role="alert">{notice}</p>}
        {crops.filter(c => me.unlocked.includes(c.slug)).map(c => {
          const free = (me.free_seeds?.[c.slug] || 0) > 0
          return <div className="farm-row" key={c.slug}>
            <CropArt crop={c.slug} stage="ripe" size={60} /><div className="farm-row-copy"><h3>{t(`farm.crop.${c.slug}`)}</h3><p>{t('farm.seedInfo', { coins: free ? 0 : c.seed, hours: c.hours })}</p><small>{t('farm.planted', { n: c.planted_now, limit: c.limit })}</small>{free && <p>{t('farm.freeSapling')}</p>}</div>
            <button disabled={busy || c.planted_now >= c.limit || (!free && me.coins < c.seed)} onClick={() => onPlant(slot, c.slug)}>{t('farm.plant')}</button>
          </div>
        })}
      </div>
    </>}
  </Modal>
}
