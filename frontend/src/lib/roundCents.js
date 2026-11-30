// Decimal half-up (ties away from zero), matching the backend's roundCents.
export function roundCents(amount) {
  const [coefficient, exponent = '0'] = String(Math.abs(amount)).split('e')
  return Math.sign(amount) * Math.round(Number(`${coefficient}e${Number(exponent) + 2}`)) / 100
}
