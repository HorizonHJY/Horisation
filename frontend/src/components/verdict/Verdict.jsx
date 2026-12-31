import React from 'react'
import { useI18n } from '../../i18n'
import { verdictTier } from '../../lib/rating'
import './Verdict.css'

// One picture per tier: replace <tier>.webp and nothing else to change the art.
const ART = import.meta.glob('./*.webp', { eager: true, import: 'default' })

/** The verdict on a score, stamped over the corner of what holds it. `press`
 *  plays the stamping, again when the tier changes. Chinese only: the English
 *  words are empty, and an empty one shows nothing. */
export default function Verdict({ score, press = false }) {
  const { t } = useI18n()
  const tier = verdictTier(score), word = t(`places.verdict.${tier}`)
  return word && <img key={tier} className={`verdict${press ? ' verdict--press' : ''}`} src={ART[`./${tier}.webp`]} alt={word} />
}
