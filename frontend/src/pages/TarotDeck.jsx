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
 * Two pages over the same 78 cards. The deck in use: each card with the face it
 * shows this person. The album: each series on its own, with how much of it is
 * collected and ×N on a face they have more than once; a face not won yet is a
 * grey silhouette. Tapping a card on either one picks its face, or gives a spare
 * of it to a friend. The server swaps the image everywhere the card is drawn,
 * so these pages only show and set the choice.
 */

const upgradedSrc = f => f.upgraded_img || `silhouette/${f.id}.webp`

/** The album shows 156 small cards, so it takes them from thumb/. */
const thumb = src => (src.startsWith('silhouette/') ? src : `thumb/${src.replace('.jpg', '.webp')}`)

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
                <img src={`/tarot/${!upgraded ? face.img : upgradedSrc(face)}`} alt="" draggable="false" />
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

function Album({ faces, onOpen }) {
  const { t, lang } = useI18n()
  const copies = f => f.spares.length > 0 && `×${f.spares.length + 1}`
  return [['classic', f => f.img, () => true, () => false], ['upgraded', upgradedSrc, f => f.won, copies]].map(([series, src, owned, count]) => {
    const got = faces.filter(owned).length
    return (
      <section key={series}>
        <h2 className="face-group">{t(`tarot.faces.${series}`)} <span>{got} / {faces.length}</span></h2>
        <div className="face-progress" aria-hidden="true"><i style={{ width: `${100 * got / faces.length}%` }} /></div>
        <div className="face-grid face-grid--small">
          {faces.map(f => (
            <button
              type="button"
              key={f.id}
              className="face-tile"
              aria-label={[pick(f, lang, 'name'), !owned(f) && t('tarot.faces.locked'), count(f)].filter(Boolean).join(' · ')}
              onClick={() => onOpen(f.id)}
            >
              <img src={`/tarot/${thumb(src(f))}`} alt="" loading="lazy" draggable="false" />
              {count(f) && <span className="face-tile__count">{count(f)}</span>}
            </button>
          ))}
        </div>
      </section>
    )
  })
}

export default function TarotDeck({ album = false }) {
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
          {album
            ? <h1 className="tarot__title"><PageIcon icon={pageIcon('/tarot/album')} inline />{t('tarot.faces.album')}</h1>
            : <h1 className="tarot__title"><PageIcon icon={pageIcon('/tarot/deck')} inline />{t('tarot.faces.title')}</h1>}
          <div className="tarot__head-links">
            {!album && (
              <Link to="/tarot/album" className="tarot__head-link">
                <i className="fas fa-book-open" aria-hidden="true" /> {t('tarot.faces.album')}
              </Link>
            )}
            <Link to={album ? '/tarot/deck' : '/tarot'} className="tarot__head-link back-on-desktop">
              <i className="fas fa-arrow-left" aria-hidden="true" /> {t(album ? 'tarot.faces.title' : 'tarot.page.title')}
            </Link>
          </div>
        </div>

        {!data ? <LoadState of={deck} /> : album ? <Album faces={data.faces} onOpen={setOpenId} /> : (
          <>
            <Streak {...data} all={data.faces.every(f => f.won)} />

            <div className="face-grid">
              {data.faces.map(f => (
                <button type="button" key={f.id} className="face-tile" onClick={() => setOpenId(f.id)}>
                  <img src={`/tarot/${f.in_use ? f.upgraded_img : f.img}`} alt="" loading="lazy" draggable="false" />
                  <span>{pick(f, lang, 'name')}</span>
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
