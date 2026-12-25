import React, { useState } from 'react'
import { useNavigate } from 'react-router-dom'
import { isImeEnter } from '../lib/enterSubmit'
import { useI18n } from '../i18n'

/* Everyone on a bill, in one table.

   Two kinds of row share it, and the Type column is what tells them apart.
   An **account** can open this ledger from its own bill list; its name and
   picture are its profile's, so neither is editable here — a ledger-only
   alias would make one person read as two across the app. A **guest** is a
   name somebody typed: it can be renamed, and renaming it moves that
   person's expenses with it.

   Removing a row removes what the row is: a guest loses their name, an
   account loses its access as well. The creator's row has neither control —
   the bill is theirs. Every one of these rules is enforced again by the
   server; the disabled buttons here are only there to stop a person from
   asking for something that cannot happen.

   Who is looking decides which controls exist at all. The ledger belongs to
   whoever created it: only they rename guests or remove other people. Anybody
   else sees one control, Remove on their own account row, which is how they
   leave the bill. A bill is shared by a short id, so this is a real rule and
   not a tidier screen — the server answers 403 to the same request. */
export default function BillMembersTable({ rows, closed, viewer, createdBy, inUse, onRename, onDelete }) {
  const { t } = useI18n()
  const navigate = useNavigate()
  const [editing, setEditing] = useState(null)   // participant_name being renamed
  const [draft, setDraft] = useState('')
  const [busy, setBusy] = useState(null)         // row key currently in flight

  function startEdit(row) {
    setEditing(row.participant_name)
    setDraft(row.display_name)
  }

  async function commit(row) {
    const next = draft.trim()
    if (!next || next === row.participant_name) { setEditing(null); return }
    setBusy(row.participant_name)
    const ok = await onRename(row, next)
    setBusy(null)
    if (ok) setEditing(null)
  }

  async function remove(row) {
    setBusy(row.participant_name || row.display_name)
    await onDelete(row)
    setBusy(null)
  }

  if (!rows.length) return <p className="text-muted small mb-0">{t('bill.members.empty')}</p>

  /* An older payload carries no `created_by`; treating the viewer as the
     creator then keeps the controls where they were, and the server is still
     the one that decides. */
  const isCreator = !createdBy || (!!viewer && viewer === createdBy)
  const mayRename = (row) => row.can_rename && isCreator
  const mayDelete = (row) => row.can_delete
    && (isCreator || (row.kind === 'account' && !!viewer && row.username === viewer))

  return (
    <div className="bill-members__wrap">
      <table className="bill-members__table">
        <thead>
          <tr>
            <th scope="col"><span className="visually-hidden">{t('bill.members.colAvatar')}</span></th>
            <th scope="col">{t('bill.members.colName')}</th>
            <th scope="col">{t('bill.members.colType')}</th>
            <th scope="col" className="bill-members__actions-col">
              <span className="visually-hidden">{t('bill.members.colActions')}</span>
            </th>
          </tr>
        </thead>
        <tbody>
          {rows.map(row => {
            const key = row.username || `guest:${row.participant_name}`
            const isEditing = row.kind === 'guest' && editing === row.participant_name
            const working = busy === (row.participant_name || row.display_name)
            const used = inUse(row.participant_name)
            return (
              <tr key={key}>
                <td className="bill-members__avatar-cell">
                  <img className="bill-members__avatar" src={row.avatar_url} alt="" />
                </td>
                <td className="bill-members__name-cell">
                  {isEditing ? (
                    <input className="form-control form-control-sm bill-members__input"
                      value={draft} autoFocus disabled={working}
                      aria-label={t('bill.members.renameAria', { name: row.display_name })}
                      onChange={e => setDraft(e.target.value)}
                      onKeyDown={e => {
                        if (e.key === 'Enter' && !isImeEnter(e)) commit(row)
                        if (e.key === 'Escape') setEditing(null)
                      }} />
                  ) : row.kind === 'account' ? (
                    /* The name is the profile's; tapping it goes there, which
                       is also where it can be changed. */
                    <button type="button" className="bill-members__profile"
                      title={t('bill.member.viewProfile')}
                      onClick={() => navigate(`/u/${encodeURIComponent(row.username)}`)}>
                      {row.display_name}
                    </button>
                  ) : (
                    <span className="bill-members__plain">{row.display_name}</span>
                  )}
                  {row.is_owner && (
                    <span className="bill-members__owner">{t('bill.member.owner')}</span>
                  )}
                  {row.ledger_name && (
                    <span className="bill-members__ledger-name">
                      {t('bill.members.ledgerName', { name: row.ledger_name })}
                    </span>
                  )}
                </td>
                <td>
                  <span className={`bill-members__type bill-members__type--${row.kind}`}>
                    {t(row.kind === 'account' ? 'bill.members.typeAccount' : 'bill.members.typeGuest')}
                  </span>
                </td>
                <td className="bill-members__actions-col">
                  {isEditing ? (
                    <div className="bill-members__actions">
                      <button type="button" className="btn btn-sm btn-primary"
                        disabled={working || !draft.trim()} onClick={() => commit(row)}>
                        {t('common.save')}
                      </button>
                      <button type="button" className="btn btn-sm btn-outline-secondary"
                        disabled={working} onClick={() => setEditing(null)}>
                        {t('common.cancel')}
                      </button>
                    </div>
                  ) : (
                    <div className="bill-members__actions">
                      {mayRename(row) && !closed && (
                        <button type="button" className="btn btn-sm btn-outline-secondary"
                          aria-label={t('bill.members.renameAria', { name: row.display_name })}
                          title={t('common.edit')} disabled={working}
                          onClick={() => startEdit(row)}>
                          <i className="fas fa-pen" aria-hidden="true" />
                        </button>
                      )}
                      {mayDelete(row) && !closed && (
                        <button type="button" className="btn btn-sm btn-outline-danger"
                          aria-label={t('bill.members.removeAria', { name: row.display_name })}
                          /* A name an expense points at cannot go: the money
                             would be re-split between the people left. */
                          title={used ? t('bill.members.inUse', { name: row.display_name })
                                     : t('common.delete')}
                          disabled={working || used}
                          onClick={() => remove(row)}>
                          <i className="fas fa-trash" aria-hidden="true" />
                        </button>
                      )}
                    </div>
                  )}
                </td>
              </tr>
            )
          })}
        </tbody>
      </table>
    </div>
  )
}
