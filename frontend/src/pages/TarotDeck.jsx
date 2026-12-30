import React, { useEffect, useState } from 'react'
import { Link } from 'react-router-dom'
import { api } from '../api'
import { pick, useI18n } from '../i18n'
import { pageIcon } from '../nav'
import GiveFace from '../components/GiveFace'
import LoadState, { useLoad } from '../components/LoadState'
import Modal from '../components/Modal'
import { PageIcon } from '../components/PageShell'

/**
 * The deck: every card with the face it shows this person, and the choice, per
 * card, between the Ink series face and the classic one. A face not won yet is
 * a grey silhouette. The server swaps the image everywhere the card is drawn,
 * so this page only shows and sets the choice.
 */

/** The seven days of a round, with a small card on the days that win one. */
function Streak({ step, due, all, reward_days: rewardDays }) {
  const { t } = useI18n()
  const label = [step > 0 && t('tarot.faces.stepAria', { n: step }), t('tarot.faces.short')].filter(Boolean).join(' · ')
  return (
    <section className="tarot-night daily-night face-streak">
      <ol className="face-streak__days" aria-label={label}>
        {[1, 2, 3, 4, 5, 6, 7].map(d => (
          <li key={d} className={`face-streak__day${d <= step ? ' is-on' : ''}${rewardDays.includes(d) ? ' is-reward' : ''}`}>
            <span className="face-streak__mark" aria-hidden="true">
              {d <= step && <i className="fas fa-check" />}
            </span>
            {t('tarot.faces.day', { n: d })}
          </li>
        ))}
      </ol>
      {all && <p className="face-streak__all">{t('tarot.faces.all')}</p>}
      {due && <Link to="/home" className="face-btn">{t('tarot.faces.goFlip')}</Link>}
    </section>
  )
}

function FacePicker({ face, onChange, onGive, onClose }) {
  const { t, lang } = useI18n()
  const [busy, setBusy] = useState(false)
  const [failed, setFailed] = useState(false)
  const name = pick(face, lang, 'name')

  const choose = async (in_use) => {
    if (busy || in_use === face.in_use) return
    setBusy(true); setFailed(false)
    const d = await api.put(`/api/tarot/faces/${face.id}`, { in_use })
    setBusy(false)
    if (d.ok) onChange({ ...face, in_use })
    else setFailed(true)
  }

  return (
    <Modal onClose={onClose} title={name} className="face-dialog">
      {({ titleId }) => (
        <div className="face-picker">
          <div className="face-picker__head">
            <h2 className="face-dialog__title" id={titleId}>{name}</h2>
            <button type="button" className="btn-close" aria-label={t('common.close')} onClick={onClose} />
          </div>
          <div className="face-picker__options">
            {[true, false].map(upgraded => (
              <button
                key={String(upgraded)}
                type="button"
                className="face-option"
                aria-pressed={face.in_use === upgraded}
                disabled={upgraded && !face.won}
                onClick={() => choose(upgraded)}
              >
                <img src={`/tarot/${!upgraded ? face.img : face.upgraded_img || `silhouette/${face.id}.webp`}`} alt="" draggable="false" />
                <span>
                  {face.in_use === upgraded && <i className="fas fa-check" aria-hidden="true" />}
                  {upgraded && !face.won && <i className="fas fa-lock" role="img" aria-label={t('tarot.faces.locked')} />}
                  {t(upgraded ? 'tarot.faces.upgraded' : 'tarot.faces.classic')}
                </span>
              </button>
            ))}
          </div>
          {failed && <p className="face-picker__note" role="alert">{t('tarot.feedback.saveFailed')}</p>}
          {face.spares.length > 0 && (
            <button type="button" className="btn btn-primary face-picker__give" onClick={onGive}>
              <i className="fas fa-gift" aria-hidden="true" /> {t('tarot.faces.give')}
            </button>
          )}
        </div>
      )}
    </Modal>
  )
}

export default function TarotDeck() {
  const { t, lang } = useI18n()
  const deck = useLoad(d => d)
  const { data, setData, load } = deck
  const [openId, setOpenId] = useState(null)
  const [giving, setGiving] = useState(null)      // the card and the copy of it to give
  useEffect(() => { load('/api/tarot/faces') }, [load])

  const open = data?.faces.find(f => f.id === openId)

  return (
    <div className="tarot">
      <div className="tarot__inner">
        <div className="tarot__head">
          <h1 className="tarot__title"><PageIcon icon={pageIcon('/tarot/deck')} inline />{t('tarot.faces.title')}</h1>
          <Link to="/tarot" className="tarot__head-link">
            <i className="fas fa-arrow-left" aria-hidden="true" /> {t('tarot.page.title')}
          </Link>
        </div>

        {!data ? <LoadState of={deck} /> : (
          <>
            <Streak {...data} all={data.faces.every(f => f.won)} />

            <h2 className="face-group">{t('tarot.faces.upgraded')} <span>{data.faces.filter(f => f.won).length} / {data.faces.length}</span></h2>
            <div className="face-grid">
              {data.faces.map(f => (
                <button type="button" key={f.id} className="face-tile" onClick={() => setOpenId(f.id)}>
                  <img src={`/tarot/${f.in_use ? f.upgraded_img : f.img}`} alt="" loading="lazy" draggable="false" />
                  {f.spares.length > 0 && <span className="face-tile__count">×{f.spares.length + 1}</span>}
                  <span>
                    {f.won && <i className="fas fa-star" role="img" aria-label={t('tarot.faces.won')} />}
                    {pick(f, lang, 'name')}
                  </span>
                </button>
              ))}
            </div>
          </>
        )}
      </div>

      {open && (
        <FacePicker
          face={open}
          onChange={next => setData(d => ({ ...d, faces: d.faces.map(f => (f.id === next.id ? next : f)) }))}
          onGive={() => { setOpenId(null); setGiving({ face: open, spare: open.spares[0] }) }}
          onClose={() => setOpenId(null)}
        />
      )}
      {giving && <GiveFace {...giving} onGiven={() => load('/api/tarot/faces')} onClose={() => setGiving(null)} />}
    </div>
  )
}
