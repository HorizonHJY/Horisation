import React, { useState } from 'react'
import { Link } from 'react-router-dom'
import { pick, useI18n } from '../i18n'
import GiveFace from './GiveFace'
import Modal from './Modal'

/** The moment a flip wins upgraded faces: each one turns over from the card
 *  back. `cards` is `won` from POST /api/tarot/daily/reveal, usually one, two
 *  when a first flip falls on a streak day. A card they already had carries
 *  the id of the `spare`, which they can give to a friend right here. */
export default function FaceReward({ cards, onClose }) {
  const { t, lang } = useI18n()
  const [giving, setGiving] = useState(false)
  const extra = cards.find(c => c.spare)
  const title = extra
    ? t('tarot.faces.wonAgain', { name: pick(extra, lang, 'name') })
    : t('tarot.faces.wonTitle', { count: cards.length })
  if (giving) return <GiveFace face={extra} spare={extra.spare} onClose={onClose} />
  return (
    <Modal onClose={onClose} title={title} className="face-dialog">
      {({ titleId }) => (
        <div className="face-reward tarot-night daily-night">
          <h2 className="face-dialog__title" id={titleId}>{title}</h2>
          <div className="face-reward__cards">
            {cards.map((c, i) => (      /* the second of two can be the first one again */
              <figure key={i} className="face-reward__card">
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
          <div className="face-reward__actions">
            {extra && <button type="button" className="face-btn" onClick={() => setGiving(true)}>{t('tarot.faces.give')}</button>}
            <button type="button" className={`face-btn${extra ? ' face-btn--quiet' : ''}`} onClick={onClose}>{t('tarot.faces.keep')}</button>
            {!extra && <Link to="/tarot/deck" className="face-btn face-btn--quiet">{t('tarot.faces.seeDeck')}</Link>}
          </div>
        </div>
      )}
    </Modal>
  )
}
