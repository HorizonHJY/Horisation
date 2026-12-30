import React from 'react'
import { Link } from 'react-router-dom'
import { pick, useI18n } from '../i18n'
import Modal from './Modal'

/** The moment a flip wins upgraded faces: each one turns over from the card
 *  back. `cards` is `won` from POST /api/tarot/daily/reveal, usually one, two
 *  when a first flip falls on a streak day. */
export default function FaceReward({ cards, onClose }) {
  const { t, lang } = useI18n()
  const title = t('tarot.faces.wonTitle', { count: cards.length })
  return (
    <Modal onClose={onClose} title={title} className="face-dialog">
      {({ titleId }) => (
        <div className="face-reward tarot-night daily-night">
          <h2 className="face-dialog__title" id={titleId}>{title}</h2>
          <div className="face-reward__cards">
            {cards.map(c => (
              <figure key={c.id} className="face-reward__card">
                <span className="tarot-flip is-revealed">
                  <span className="tarot-flip__inner">
                    <span className="tarot-flip__face tarot-flip__back" />
                    <span className="tarot-flip__face tarot-flip__front">
                      <img src={`/tarot/${c.upgraded_img}`} alt="" draggable="false" />
                    </span>
                  </span>
                </span>
                <figcaption>{pick(c, lang, 'name')}</figcaption>
              </figure>
            ))}
          </div>
          <p className="face-reward__hint">{t('tarot.faces.wonHint')}</p>
          <div className="face-reward__actions">
            <button type="button" className="face-btn" onClick={onClose}>{t('tarot.faces.keep')}</button>
            <Link to="/tarot/deck" className="face-btn face-btn--quiet">{t('tarot.faces.seeDeck')}</Link>
          </div>
        </div>
      )}
    </Modal>
  )
}
