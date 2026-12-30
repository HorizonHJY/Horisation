import React, { useEffect, useState } from 'react'
import { createPortal } from 'react-dom'
import { Link } from 'react-router-dom'
import Modal from './Modal'
import { useI18n } from '../i18n'
import { LEGAL_UPDATED, blockKind, legalPath, loadLegal } from '../lib/legal'

/* Terms and Privacy Policy as they are read: on their pages (pages/Legal.jsx),
   and in a dialog from the sign-up form and the consent gate, where leaving
   the page would lose what was typed. The text is fetched on first use. */

export function useLegalDoc(doc) {
  const { lang } = useI18n()
  const [state, setState] = useState({ lang: null, content: null, failed: false })
  useEffect(() => {
    let stale = false
    loadLegal(lang)
      .then(all => { if (!stale) setState({ lang, content: all, failed: false }) })
      .catch(() => { if (!stale) setState({ lang, content: null, failed: true }) })
    return () => { stale = true }
  }, [lang])
  return { content: state.lang === lang ? state.content?.[doc] : null, failed: state.failed }
}

export function LegalText({ doc, headingLevel = 2 }) {
  const { t, fmt } = useI18n()
  const { content, failed } = useLegalDoc(doc)
  const H = `h${headingLevel}`
  if (failed) return <p style={{ color: 'var(--danger-text)' }} role="alert">{t('legal.loadFailed')}</p>
  if (!content) return <p className="text-muted" aria-busy="true">{t('common.loading')}</p>
  return (
    <div className="legal-text" data-legal={doc}>
      <p className="legal-text__updated">{t('legal.updated', { date: fmt.date(`${LEGAL_UPDATED}T12:00:00Z`, 'long') })}</p>
      <p>{content.intro}</p>
      {content.sections.map(section => (
        <section key={section.h}>
          <H className="legal-text__h">{section.h}</H>
          {section.body.map((block, i) => (blockKind(block) === 'list'
            ? <ul key={i}>{block.map(item => <li key={item}>{item}</li>)}</ul>
            : <p key={i}>{block}</p>))}
        </section>
      ))}
    </div>
  )
}

/** One document in a dialog. The gate and the AI question show it in their
 *  own place, never on top of themselves. */
export function LegalDialog({ doc, onClose }) {
  const { t } = useI18n()
  return createPortal(
    <Modal onClose={onClose} title={t(`legal.${doc}`)} size="modal-lg" className="legal-dialog" backdropClassName="modal-over">
      {({ titleId }) => (
        <>
          <div className="modal-header">
            <h5 className="modal-title fw-semibold" id={titleId} style={{ fontSize: '1rem' }}>{t(`legal.${doc}`)}</h5>
            <button type="button" className="btn-close" aria-label={t('common.close')} onClick={onClose} />
          </div>
          <div className="modal-body"><LegalText doc={doc} headingLevel={3} /></div>
          <div className="modal-footer">
            <button type="button" className="btn btn-primary" onClick={onClose}>{t('common.close')}</button>
          </div>
        </>
      )}
    </Modal>,
    document.body,
  )
}

/** "I am 18 or older and agree to the Terms and the Privacy Policy", the two
 *  names calling `onOpen(doc)`. Used beside the sign-up box and in the gate. */
export function AgreeSentence({ onOpen }) {
  const { t } = useI18n()
  const name = doc => (
    <button type="button" className="legal-inline" data-legal-open={doc} onClick={() => onOpen(doc)}>
      {t(`legal.${doc}`)}
    </button>
  )
  return (
    <>
      {t('legal.agree.before')}{name('terms')}{t('legal.agree.between')}
      {/* The closing full stop never starts a line of its own. */}
      <span className="legal-nowrap">{name('privacy')}{t('legal.agree.after')}</span>
    </>
  )
}

/** The two links, for the foot of a page. */
export default function LegalLinks({ className = '' }) {
  const { t } = useI18n()
  return (
    <nav className={`legal-links ${className}`.trim()} aria-label={t('legal.linksLabel')}>
      <Link to={legalPath('terms')}>{t('legal.terms')}</Link>
      <span aria-hidden="true">·</span>
      <Link to={legalPath('privacy')}>{t('legal.privacy')}</Link>
    </nav>
  )
}
