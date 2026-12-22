export function chicagoHour() {
  return Number(
    new Date().toLocaleString('en-US', {
      timeZone: 'America/Chicago',
      hour: 'numeric',
      hourCycle: 'h23',
    }),
  )
}

export function greetingKey(h) {
  if (h < 12) return 'weather.greetingMorning'
  if (h < 18) return 'weather.greetingAfternoon'
  return 'weather.greetingEvening'
}
