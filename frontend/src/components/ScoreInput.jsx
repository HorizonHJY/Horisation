import React from 'react'
import { useI18n } from '../i18n'
import { PARTS, weightedScore } from '../lib/rating'
import StarRating, { StarInput } from './StarRating'
import Verdict from './verdict/Verdict'
import './ScoreInput.css'

/**
 * Stars to fill in. With `weights`: the three parts and their live total
 * (`fallback` until a part is filled). Without: one `score`. The verdict is
 * stamped on once nothing is left to fill. `children` go under the total.
 */
export default function ScoreInput({ id, value, weights, fallback = null, hints = {}, required, onChange, children }) {
  const { t } = useI18n()
  const field = (key, label) => <StarInput key={key} id={`${id}-${key}`} label={label} hint={hints[key]}
    value={value[key]} required={required} onChange={n => onChange(key, n)} />
  const parts = weights ? weightedScore(value, weights) : value.score, total = parts ?? fallback
  const done = parts == null || !weights || PARTS.every(key => value[key] != null)
  const stamp = total != null && done && <Verdict score={total} press />
  return <>
    {weights && PARTS.map(key => field(key, t(`places.part.${key}`)))}
    <div className="score-total">
      {weights ? <>
        <span className="score-total__label" aria-hidden="true">{t('places.score')}</span>
        <output htmlFor={PARTS.map(key => `${id}-${key}`).join(' ')} aria-live="polite">
          {total == null ? <span className="score-total__none">{t('rating.none')}</span>
            : <StarRating value={total} label={t('places.score')} />}
          {stamp}
        </output>
      </> : <>{field('score', t('places.score'))}{stamp}</>}
      {children}
    </div>
  </>
}
