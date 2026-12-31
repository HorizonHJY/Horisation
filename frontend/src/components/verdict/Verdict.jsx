import React from 'react'
import { useI18n } from '../../i18n'
import { verdictTier } from '../../lib/rating'
import './Verdict.css'

/** Horizon's one-word verdict on a total, brushed in a ring. Chinese only:
 *  the English texts are empty, and an empty one shows nothing. */
export default function Verdict({ score }) {
  const { t } = useI18n()
  const tier = verdictTier(score), word = t(`places.verdict.${tier}`)
  return word && <span className="verdict" data-tier={tier}>{word}</span>
}
