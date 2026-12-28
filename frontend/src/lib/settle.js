/* Who gives whom, from a set of balances. No React, no DOM.

   The pairing the bill pages use (BillSplit.jsx and TravelPlanner.jsx
   `calcSettlement`, bill_db.compute_settlement on the server): sort who is
   owed and who owes, largest first, and let the largest debtor pay the
   largest creditor until one of the two is square. It gives at most
   (people - 1) transfers.

   `balances` maps a key to what that person ends up with: positive is owed,
   negative owes. `round` keeps the arithmetic on the unit in use (cents for
   money, whole chips for a card table) and `eps` is "square" in that unit.
   When the balances do not add up to zero the surplus side is simply left
   over; the caller decides how to say so. */
export function settleBalances(balances, { round = (n) => n, eps = 0.01 } = {}) {
  const creditors = []
  const debtors = []
  for (const [key, raw] of Object.entries(balances)) {
    const bal = round(Number(raw) || 0)
    if (bal > 0) creditors.push({ key, bal })
    if (bal < 0) debtors.push({ key, bal })
  }
  creditors.sort((a, b) => b.bal - a.bal)
  debtors.sort((a, b) => a.bal - b.bal)
  const txns = []
  let ci = 0, di = 0
  while (ci < creditors.length && di < debtors.length) {
    const c = creditors[ci], d = debtors[di]
    const transfer = Math.min(c.bal, -d.bal)
    txns.push({ from: d.key, to: c.key, amount: round(transfer) })
    c.bal = round(c.bal - transfer)
    d.bal = round(d.bal + transfer)
    if (Math.abs(c.bal) < eps) ci++
    if (Math.abs(d.bal) < eps) di++
  }
  return txns
}
