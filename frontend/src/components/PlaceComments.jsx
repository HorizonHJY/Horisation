import React, { useEffect, useRef, useState } from 'react'
import { ChevronDown, ChevronUp, ThumbsDown, ThumbsUp } from 'lucide-react'
import { api } from '../api'
import { useAuth } from '../App'
import { errText, useI18n } from '../i18n'
import { PARTS } from '../lib/rating'
import { RowMenu } from './ChatParts'
import Modal, { ConfirmDialog } from './Modal'
import ReportDialog from './ReportDialog'
import ScoreInput from './ScoreInput'
import SellerAvatar from './SellerAvatar'
import StarRating from './StarRating'
import Verdict from './verdict/Verdict'
import './PlaceComments.css'

const SHOWN = 3, LIMIT = 500
const VOTES = [[1, 'like', 'likes', ThumbsUp], [-1, 'dislike', 'dislikes', ThumbsDown]]

function Avatar({ person, size = 40 }) {
  const { t } = useI18n()
  return <SellerAvatar displayName={person.display_name || t('common.member')} avatarUrl={person.avatar_url} size={size} />
}

/** Who liked and disliked a comment. Horizon only, as the server enforces. */
function VotesDialog({ comment, onClose }) {
  const { t } = useI18n()
  const [result, setResult] = useState(null)
  useEffect(() => { api.get(`/api/places/comments/${comment.id}/votes`).then(setResult) }, [comment.id])
  const title = t('places.comments.votes')
  return <Modal title={title} onClose={onClose}>
    {({ titleId }) => <>
      <div className="modal-header">
        <h2 className="modal-title fs-6 fw-semibold" id={titleId}>{title}</h2>
        <button type="button" className="btn-close" aria-label={t('common.close')} onClick={onClose} />
      </div>
      <div className="modal-body pc-votes">
        {!result ? t('common.loading') : !result.ok ? errText(result, t)
          : VOTES.map(([value, key, , Icon]) => {
            const people = result.votes.filter(v => v.value === value)
            return <section key={key}>
              <h3><Icon size={16} strokeWidth={2} aria-hidden="true" />{t(`places.comments.${key}`)} <span>{people.length}</span></h3>
              {people.map(v => <p key={v.username}><Avatar person={v} size={32} />{v.display_name || t('common.member')}</p>)}
            </section>
          })}
      </div>
    </>}
  </Modal>
}

/**
 * A place's comments: the three most liked, the rest behind a button. One per
 * member, each with a score that counts in the place's total (restaurants: from
 * the three parts, weighted as Horizon's). The server sends them in order;
 * `onChange` takes what it answers (`{place, comments}`).
 */
export default function PlaceComments({ place, weights, comments, onChange, showToast }) {
  const { user } = useAuth()
  const { t, fmt } = useI18n()
  const [draft, setDraft] = useState(null)     // {score or the parts, text} while writing
  const [all, setAll] = useState(false)
  const [busy, setBusy] = useState(false)
  const [dialog, setDialog] = useState(null)   // {kind, comment}
  const isHorizon = user.role === 'horizon'
  const mine = comments.find(c => c.username === user.username)
  const keys = place.category === 'restaurant' ? PARTS : ['score']
  // From before the parts: its score stays until all three are given.
  const old = mine && keys === PARTS && mine.rating_taste == null ? mine.score : null
  const scored = draft && (keys.every(key => draft[key] != null) || (old != null && keys.every(key => draft[key] == null)))
  const write = () => setDraft(d => d ?? { ...Object.fromEntries(keys.map(key => [key, mine?.[key] ?? null])), text: mine?.text ?? '' })
  const close = () => setDialog(null)
  const writing = !!draft, wrote = useRef(false)
  useEffect(() => {   // focus follows the form as it opens and closes
    if (writing || wrote.current) document.getElementById(writing ? `pc-${keys[0]}` : 'pc-write').focus()
    wrote.current = writing
  }, [writing])
  const send = async (request, done) => {
    setBusy(true)
    const result = await request
    setBusy(false)
    if (result.ok) done(result)
    else showToast(errText(result, t), 'danger')
  }
  const save = e => {
    e.preventDefault()
    send(api.put(`/api/places/${place.id}/comment`, draft), result => { onChange(result); setDraft(null); setAll(true) })
  }
  const remove = () => send(api.delete(`/api/places/comments/${dialog.comment.id}`), result => {
    onChange(result); close()
    if (dialog.comment.id === mine?.id) setDraft(null)
  })
  // The voted comment changes in place; the order waits for the next visit.
  const vote = (comment, value) => busy || send(
    api.put(`/api/places/comments/${comment.id}/vote`, { value: comment.my_vote === value ? 0 : value }),
    result => onChange({ comments: comments.map(c => c.id === comment.id ? result.comment : c) }))
  const menu = comment => {
    const own = comment.username === user.username
    const open = kind => () => setDialog({ kind, comment })
    return [
      own && { icon: 'fa-pen', label: t('common.edit'), onClick: write },
      isHorizon && { icon: 'fa-users', label: t('places.comments.votes'), onClick: open('votes') },
      !own && { icon: 'fa-flag', label: t('moderation.report.action'), onClick: open('report') },
      (own || isHorizon) && { icon: 'fa-trash', label: t('common.delete'), danger: true, onClick: open('delete') },
    ].filter(Boolean)
  }
  return <section className="pc">
    <h2>{t('places.comments.title')} <span>{fmt.number(comments.length)}</span></h2>
    {draft ? <form className="pc-form" onSubmit={save}>
      <ScoreInput id="pc" value={draft} weights={keys === PARTS ? weights : null} fallback={old} required={old == null}
        onChange={(key, value) => setDraft(d => ({ ...d, [key]: value }))} />
      <textarea className="form-control" rows={4} maxLength={LIMIT} required aria-label={t('places.comments.title')} placeholder={t('places.comments.write')}
        value={draft.text} onChange={e => setDraft(d => ({ ...d, text: e.target.value }))} />
      <div className="pc-form__actions">
        <button type="button" className="pc-quiet" disabled={busy} onClick={() => setDraft(null)}>{t('common.cancel')}</button>
        <button type="submit" className="btn btn-primary" disabled={busy || !scored || !draft.text.trim()}>{t(mine ? 'common.save' : 'places.comments.post')}</button>
      </div>
    </form> : <button type="button" id="pc-write" className="pc-write" onClick={write}>
      <Avatar person={user} /><span>{t(mine ? 'places.comments.editMine' : 'places.comments.write')}</span>
    </button>}
    <ul>{(all ? comments : comments.slice(0, SHOWN)).map(c => <li key={c.id}>
      <Avatar person={c} />
      <div>
        <Verdict score={c.score} />
        <div className="pc-head">
          <b>{c.display_name || t('common.member')}</b><time dateTime={c.created_at}>{fmt.date(c.created_at)}</time>
        </div>
        <StarRating value={c.score} label={t('places.score')} />
        <p>{c.text}</p>
        <div className="pc-votes-row">{VOTES.map(([value, key, count, Icon]) => <button key={key} type="button" aria-pressed={c.my_vote === value}
          aria-label={`${t(`places.comments.${key}`)} ${c[count]}`} disabled={c.username === user.username} onClick={() => vote(c, value)}>
          <Icon size={18} strokeWidth={1.75} aria-hidden="true" />{c[count] > 0 && fmt.number(c[count])}
        </button>)}
          <RowMenu label={t('places.comments.more')} items={menu(c)} />
        </div>
      </div>
    </li>)}</ul>
    {comments.length > SHOWN && <button type="button" className="pc-quiet pc-fold" aria-expanded={all} onClick={() => setAll(!all)}>
      {all ? t('places.comments.fold') : t('places.comments.showAll', { n: fmt.number(comments.length) })}
      {all ? <ChevronUp size={16} aria-hidden="true" /> : <ChevronDown size={16} aria-hidden="true" />}
    </button>}
    {dialog?.kind === 'votes' && <VotesDialog comment={dialog.comment} onClose={close} />}
    {dialog?.kind === 'report' && <ReportDialog target={{ type: 'place_comment', id: dialog.comment.id }} onClose={close}
      onDone={message => { close(); showToast(message) }} />}
    {dialog?.kind === 'delete' && <ConfirmDialog title={t('places.comments.deleteTitle')} message={t('common.cannotUndo')}
      busy={busy} onConfirm={remove} onClose={close} />}
  </section>
}
