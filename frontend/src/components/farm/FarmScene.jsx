import React from 'react'
import { useI18n } from '../../i18n'
import { chicagoDayPhase } from '../../lib/farm'

export default function FarmScene({ now, children }) {
  const { t } = useI18n()
  const phase = chicagoDayPhase(now)
  return <section className={`farm-scene farm-scene--${phase}`} aria-label={t(`farm.scene.${phase}`)}>
    <div className="farm-scenery" aria-hidden="true"><div className="farm-sky-orb" /><div className="farm-hills" /><div className="farm-fence" /></div>
    <div className="farm-field">{children}</div>
  </section>
}
