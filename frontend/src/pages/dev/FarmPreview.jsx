import React from 'react'
import { useI18n } from '../../i18n'
import CropArt from '../../components/farm/CropArt'
import TreeArt from '../../components/farm/TreeArt'
import { plantArt } from '../../lib/farmArt'
import '../Farm.css'

// Development only: every crop at every stage, its icon and its seed packet.
const CROPS = 'carrot wheat soybean corn rapeseed sunflower cotton strawberry watermelon grape mango durian'.split(' ')
const STAGES = ['sprout', 'growing', 'ripe']
export default function FarmPreview() {
  const { t } = useI18n()
  return <div className="farm-page farm-ui farm-preview">
    <h1>{t('nav.farm')}</h1>
    <table className="farm-preview-table"><thead><tr><th />{STAGES.map(stage => <th key={stage}>{t(`farm.stage.${stage}`)}</th>)}<th /></tr></thead>
      <tbody>{CROPS.map(crop => <tr key={crop} data-crop={crop}><th>{t(`farm.crop.${crop}`)}</th>
        {STAGES.map(stage => <td key={stage}>{plantArt(crop, 'ripe') ? <img src={plantArt(crop, stage)} alt="" width="112" height="112" /> : <TreeArt crop={crop} stage={stage} />}</td>)}
        <td><CropArt crop={crop} size={96} /><CropArt crop={crop} size={140} packet /><CropArt crop={crop} size={40} /></td></tr>)}</tbody></table>
  </div>
}
