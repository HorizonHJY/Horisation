# 2026-12-24 — Bill members table redesign

Context: follow-up to PR #41 (`feat/bill-friend-picker`). Horizon reviewed the screenshots: the current layout is confusing, the "who can access this ledger" block and the chip/badge rows should become one Members table. PR #41 did **not** get a frontend/taste reviewer; this plan must.

## 1. Requirements review (from Horizon, 2026-12-24)

1. Remove the top "谁可以访问这个账本 / who can access this ledger" block and `MemberChips` there. Everything lives in one Members section.
2. Members section is a simple, real table (not chips with tiny `×` controls). Each row shows avatar + name + actions. Mobile stacks or scrolls cleanly.
3. Two ways to add:
   - pick a system friend from `/api/friends/list` (existing PR #41 route), and the friend appears in the table with their account/avatar;
   - type a custom name ("guest" member), give them a default random avatar, and put them in the same table.
   - System-account members should appear above guest/custom names.
4. Actions: edit (rename) or delete. No separate "guest area"; custom names participate in the same settlement page.
5. Keep manual name input and friend selection; no username visible anywhere. Blank display name uses the neutral `Member` fallback (PR #41 already fixed this).
6. After implementation, run `frontend-reviewer` and `taste-reviewer` (or equivalent frontend skill review) plus 390/1440 screenshots before asking Horizon to merge.

## 2. Current state (PR #41)

- `BillSplit.jsx` `ParticipantsPanel`: top `MemberChips` under `bill.members.whoCanAccess`; below it a text input + `FriendPicker`; then participant chips in badges.
- Backend: `bill_members` has `username/display_name/avatar_url/is_owner`; `bill_participants` has only `name` (free-text). Friends endpoint returns `display_name_raw`; friend add writes participant + member (with display-name and collision guard); manual add writes participant name only.
- `settlement` and `ExpenseForm` use participant **names** as keys. Renaming a participant must update historical expense `paid_by` and `split_among` references or settlements break.

## 3. Proposed UX

Single card "Members":
- Header row: `Members (N)` + `Add member` actions.
- Add form: two tabs/buttons inside the same add bar: `From friends` (picker like PR #41) and `Custom name` (text input + Add). Both disabled when bill closed.
- Table columns: Avatar | Name | Type (Account / Guest, small muted label) | Actions (Edit / Delete). Owner row has Owner tag and no delete; optionally no edit for account display name.
- System-account rows sorted first, then custom names; stable alphabetic within each group.
- Avatars: account → `avatar_url || /avatars/fox.svg`; guest → deterministic default avatar derived from name (same choice on every reload, not a different random image each render).
- Delete: remove guest/account from the member table. If account, also revoke that account's `bill_members` access (except creator). If the person is referenced by expenses, show a clear blocked message or confirm cascade; do not silently lose expense references.
- Edit: rename a guest/participant and update every historical expense `paidBy` / `splitAmong` reference atomically; account member display name comes from the account, not editable here (show profile link/avatar instead). A rename collision gets 409 with a clear message.
- Settlement page keeps showing everyone who appears in expenses; guests are not a separate section there.

## 4. Data/API plan

- `GET /api/bill/bills/<id>` returns a combined list, e.g. `members_view`: `[{kind:'account', username, display_name, avatar_url, is_owner, participant_name}, {kind:'guest', participant_name, avatar_url:null}]`. `bill.members`/`bill.participants` remain for compatibility.
- To identify account↔participant without name guessing, add nullable `bill_participants.username` (startup migration + backfill by case-insensitive display_name match where unambiguous). New friend add sets both `name` (display name) and `username`; manual add leaves `username=NULL`.
- Add/rename/delete endpoints:
  - existing `POST /participants` for custom names; existing `POST /participants/friend` for friends;
  - new `PATCH /participants/<name>` (rename; transaction updates expenses too);
  - `DELETE /participants/<name>` also removes the linked `bill_members` row for an account (not creator) when deleting a member row;
  - all reject closed bills with 409 and owner mutation appropriately.
- Never expose username in UI; avatars/links may use it internally as existing MemberChips did.
- All handlers keep current login protection, idempotency, friend check, and display-name raw/neutral fallback rules.

## 5. Tests and acceptance

- Backend: table union (account/guest), friend add appears as account with avatar, manual add appears as guest with deterministic avatar, rename cascades through expenses, delete removes participant + linked member, owner protection, closed bill 409, duplicate/guest-name collisions, no username in member labels.
- Frontend: 390/1440 screenshots for empty, mixed accounts/guests, add-from-friends, add-custom, edit, delete; table no horizontal page overflow; contrast AA; no page/console errors; i18n en/zh.
- Review: Opus 5 implementation (or Codex) + Fable 5.1 code review; plus `frontend-reviewer` / `taste-reviewer` review. Screenshots sent to Horizon before merge.
- Not in scope: splitting guests into a separate page, changing settlement algorithm, billing semantics, or model routing.

## 6. Open questions for Horizon

1. Delete an account member: confirm revoking `bill_members` access (except creator) is intended.
2. Edit a custom participant with existing expenses: confirm cascade rename is preferred; otherwise block rename when used.
3. Account display names: keep read-only from account profile (recommended) or allow a ledger-only label?
