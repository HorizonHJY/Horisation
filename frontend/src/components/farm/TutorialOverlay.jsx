import React from 'react'
import { Sprout } from 'lucide-react'
import { useI18n } from '../../i18n'

export const TUTORIAL_KEY = 'farm.tutorial.v1'
export function loadTutorial() {
  try { return localStorage.getItem(TUTORIAL_KEY) } catch { return null }
}
export function saveTutorial(value) {
  try { localStorage.setItem(TUTORIAL_KEY, value) } catch { /* Session-only guide if storage is unavailable. */ }
}

export default function TutorialOverlay({ step, countdown, tab, busy, onNext, onSkip }) {
  const { t } = useI18n()
  return <aside className="farm-tutorial" aria-label={t('farm.tutorial.title')} data-step={step}>
    <Sprout size={28} aria-hidden="true" />
    <div className="farm-row-copy"><h2>{t('farm.tutorial.title')}</h2><p role="status">{t(`farm.tutorial.${step}`)}</p>{step === 'grow' && <p className="farm-countdown">{countdown}</p>}</div>
    {(tab !== 'my' && step !== 'sell' || step === 'plant' || step === 'sell' && tab !== 'warehouse') && <button disabled={busy} onClick={onNext}>{t(step === 'sell' ? 'farm.tutorial.goWarehouse' : 'farm.tutorial.next')}</button>}
    <button disabled={busy} onClick={onSkip}>{t('farm.tutorial.skip')}</button>
  </aside>
}
