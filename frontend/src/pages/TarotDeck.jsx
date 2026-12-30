import React, { useEffect, useState } from 'react'
import { Link } from 'react-router-dom'
import { api } from '../api'
import { pick, useI18n } from '../i18n'
import { pageIcon } from '../nav'
import LoadState, { useLoad } from '../components/LoadState'
import Modal from '../components/Modal'
import { PageIcon } from '../components/PageShell'

/**
 * The deck: the upgraded card faces this person has won, and the choice, per
 * card, between the new face and the classic one. The server swaps the image
 * everywhere the card is drawn, so this page only shows and sets the choice.
 */

/** The seven days of a round, with a small card on the days that win one. */
function Streak({ step, due, next_in: nextIn, reward_days: rewardDays }) {
  const { t } = useI18n()
  return (
    <section className="tarot-night daily-night face-streak">
      <ol className="face-streak__days" aria-label={step ? t('tarot.faces.stepAria', { n: step }) : undefined}>
        {[1, 2, 3, 4, 5, 6, 7].map(d => (
          <li key={d} className={`face-streak__day${d <= step ? ' is-on' : ''}${rewardDays.includes(d) ? ' is-reward' : ''}`}>
            <span className="face-streak__mark" aria-hidden="true">
              {d <= step && <i className="fas fa-check" />}
            </span>
            {t('tarot.faces.day', { n: d })}
          </li>
        ))}
      </ol>
      <div>
        <p className="face-streak__next">
          {nextIn == null ? t('tarot.faces.all') : due ? t('tarot.faces.due') : t('tarot.faces.next', { count: nextIn })}
        </p>
        <p className="face-streak__rule">{t('tarot.faces.rule')}</p>
        {due && <Link to="/home" className="face-btn">{t('tarot.faces.goFlip')}</Link>}
      </div>
    </section>
  )
}

function FacePicker({ face, onChange, onClose }) {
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
                onClick={() => choose(upgraded)}
              >
                <img src={`/tarot/${upgraded ? face.upgraded_img : face.img}`} alt="" draggable="false" />
                <span>
                  {face.in_use === upgraded && <i className="fas fa-check" aria-hidden="true" />}
                  {t(upgraded ? 'tarot.faces.upgraded' : 'tarot.faces.classic')}
                </span>
              </button>
            ))}
          </div>
          <p className="face-picker__note" role={failed ? 'alert' : undefined}>
            {t(failed ? 'tarot.feedback.saveFailed' : 'tarot.faces.pickHint')}
          </p>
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
  useEffect(() => { load('/api/tarot/faces') }, [load])

  const won = data?.faces.filter(f => f.won) || []
  const locked = data?.faces.filter(f => !f.won) || []
  const open = won.find(f => f.id === openId)

  return (
    <div className="tarot">
      <div className="tarot__inner">
        <div className="tarot__head">
          <div>
            <h1 className="tarot__title"><PageIcon icon={pageIcon('/tarot/deck')} inline />{t('tarot.faces.title')}</h1>
            <p className="tarot__subtitle">{t('tarot.faces.subtitle')}</p>
          </div>
          <Link to="/tarot" className="tarot__head-link back-on-desktop">
            <i className="fas fa-arrow-left" aria-hidden="true" /> {t('tarot.page.title')}
          </Link>
        </div>

        {!data ? <LoadState of={deck} /> : (
          <>
            <Streak {...data} />

            <h2 className="face-group">{t('tarot.faces.won')} <span>{won.length} / {data.faces.length}</span></h2>
            {won.length === 0 && <p className="face-empty">{t('tarot.faces.empty')}</p>}
            <div className="face-grid">
              {won.map(f => (
                <button type="button" key={f.id} className="face-tile" onClick={() => setOpenId(f.id)}>
                  <img src={`/tarot/${f.in_use ? f.upgraded_img : f.img}`} alt="" loading="lazy" draggable="false" />
                  <span className="face-tile__name">{pick(f, lang, 'name')}</span>
                  <span className="face-tile__state">{t(f.in_use ? 'tarot.faces.upgraded' : 'tarot.faces.classic')}</span>
                </button>
              ))}
            </div>

            {locked.length > 0 && (
              <>
                <h2 className="face-group">{t('tarot.faces.locked')} <span>{locked.length}</span></h2>
                <div className="face-grid">
                  {locked.map(f => (
                    <div key={f.id} className="face-tile is-locked">
                      <span className="face-tile__back" aria-hidden="true" />
                      <span className="face-tile__name">{pick(f, lang, 'name')}</span>
                    </div>
                  ))}
                </div>
              </>
            )}
          </>
        )}
      </div>

      {open && (
        <FacePicker
          face={open}
          onChange={next => setData(d => ({ ...d, faces: d.faces.map(f => (f.id === next.id ? next : f)) }))}
          onClose={() => setOpenId(null)}
        />
      )}
    </div>
  )
}
