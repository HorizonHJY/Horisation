import React from 'react'
import { useI18n } from '../../i18n'
import CropArt from '../../components/farm/CropArt'
import '../Farm.css'

// Development only: every crop at every stage, at plot size and at shop-icon size.
const CROPS = 'carrot wheat soybean corn rapeseed sunflower cotton strawberry watermelon grape mango durian'.split(' ')
const STAGES = ['sprout', 'growing', 'ripe']
export default function FarmPreview() {
  const { t } = useI18n()
  return <div className="farm-page farm-ui farm-preview">
    <h1>{t('nav.farm')}</h1>
    <table className="farm-preview-table"><thead><tr><th />{STAGES.map(stage => <th key={stage}>{t(`farm.stage.${stage}`)}</th>)}<th>{t('farm.detail.wilting', { time: '' })}</th><th>40px</th></tr></thead>
      <tbody>{CROPS.map(crop => <tr key={crop} data-crop={crop}><th>{t(`farm.crop.${crop}`)}</th>
        {STAGES.map(stage => <td key={stage}><CropArt crop={crop} stage={stage} size={112} /></td>)}
        <td><CropArt crop={crop} stage="ripe" wilt size={112} /></td>
        <td>{STAGES.map(stage => <CropArt key={stage} crop={crop} stage={stage} size={40} />)}</td></tr>)}</tbody></table>
  </div>
}
