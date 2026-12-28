const LOCALES = { en: 'en-US', zh: 'zh-CN' }
const TZ = 'America/Chicago'
const HAS_ZONE = /(?:[zZ]|[+-]\d\d:?\d\d)$/
const DATE_ONLY = /^\d{4}-\d{2}-\d{2}$/

/** Server timestamps are UTC unless already zoned; date-only values use
 *  UTC noon to keep their calendar day in Chicago. Invalid input stays NaN. */
export function parseTs(value) {
  if (value instanceof Date) return value
  if (value == null || value === '') return new Date(NaN)
  if (typeof value === 'number') return new Date(value)
  const s = String(value).trim()
  if (DATE_ONLY.test(s)) return new Date(`${s}T12:00:00Z`)
  if (HAS_ZONE.test(s)) return new Date(s)
  return new Date(s.replace(' ', 'T') + 'Z')
}

export function makeFmt(lang) {
  const locale = LOCALES[lang] || 'en-US'

  return {
    date(iso, style = 'medium') {
      if (!iso) return ''
      try {
        const d = parseTs(iso)
        if (Number.isNaN(d.getTime())) return String(iso)
        return new Intl.DateTimeFormat(locale, { dateStyle: style, timeZone: TZ })
          .format(d)
      } catch { return String(iso) }
    },

    time(iso) {
      if (!iso) return ''
      try {
        const d = parseTs(iso)
        if (Number.isNaN(d.getTime())) return String(iso)
        return new Intl.DateTimeFormat(locale, {
          hour: '2-digit', minute: '2-digit', hour12: false, timeZone: TZ,
        }).format(d)
      } catch { return String(iso) }
    },

    datetime(iso, dateStyle = 'medium') {
      if (!iso) return ''
      try {
        const d = parseTs(iso)
        if (Number.isNaN(d.getTime())) return String(iso)
        return new Intl.DateTimeFormat(locale, {
          dateStyle, timeStyle: 'short', hour12: false, timeZone: TZ,
        }).format(d)
      } catch { return String(iso) }
    },

    /** Month and day without the year ("Dec 8" / "12月8日"); chat day separators and list dates. */
    monthDay(iso) {
      if (!iso) return ''
      try {
        const d = parseTs(iso)
        if (Number.isNaN(d.getTime())) return String(iso)
        return new Intl.DateTimeFormat(locale, { month: 'short', day: 'numeric', timeZone: TZ })
          .format(d)
      } catch { return String(iso) }
    },

    /** Month and year ("December 2026" / "2026年12月"); month group headings. */
    monthYear(iso) {
      if (!iso) return ''
      try {
        const d = parseTs(iso)
        if (Number.isNaN(d.getTime())) return String(iso)
        return new Intl.DateTimeFormat(locale, { year: 'numeric', month: 'long', timeZone: TZ })
          .format(d)
      } catch { return String(iso) }
    },

    /** Short weekday ("Fri" / "周五"). */
    weekday(iso) {
      if (!iso) return ''
      try {
        const d = parseTs(iso)
        if (Number.isNaN(d.getTime())) return String(iso)
        return new Intl.DateTimeFormat(locale, { weekday: 'short', timeZone: TZ }).format(d)
      } catch { return String(iso) }
    },

    /** Weekday + month + day without the year ("Mon, Dec 8" / "12月8日周一"). */
    weekdayDate(iso) {
      if (!iso) return ''
      try {
        const d = parseTs(iso)
        if (Number.isNaN(d.getTime())) return String(iso)
        return new Intl.DateTimeFormat(locale, {
          weekday: 'short', month: 'short', day: 'numeric', timeZone: TZ,
        }).format(d)
      } catch { return String(iso) }
    },

    /** Month, day and 24-hour time without the year ("Dec 8, 15:30"), in the language's own order. */
    dayTime(iso) {
      if (!iso) return ''
      try {
        const d = parseTs(iso)
        if (Number.isNaN(d.getTime())) return String(iso)
        return new Intl.DateTimeFormat(locale, {
          month: 'short', day: 'numeric', hour: '2-digit', minute: '2-digit', hour12: false, timeZone: TZ,
        }).format(d)
      } catch { return String(iso) }
    },

    /** Short weekday name for an ISO weekday 1 (Mon) … 7 (Sun): "Mon" / "周一".
     *  Anchored on a known Monday at UTC noon so no time zone can shift the day. */
    weekdayShort(isoDay) {
      const n = Number(isoDay)
      if (!(n >= 1 && n <= 7)) return ''
      try {
        return new Intl.DateTimeFormat(locale, { weekday: 'short', timeZone: 'UTC' })
          .format(new Date(Date.UTC(2024, 0, n, 12)))   // 2024-01-01 is a Monday
      } catch { return String(n) }
    },

    number(n) {
      try { return new Intl.NumberFormat(locale).format(n) } catch { return String(n) }
    },

    /** One decimal, always shown ("4.0"), for ratings. */
    decimal(n) {
      return new Intl.NumberFormat(locale, { minimumFractionDigits: 1, maximumFractionDigits: 1 }).format(n)
    },

    /** Always $12.00 regardless of language. */
    money(n) {
      return `$${Number(n).toFixed(2)}`
    },

    relative(ms) {
      try {
        const rtf = new Intl.RelativeTimeFormat(locale, { numeric: 'auto' })
        const s = ms / 1000
        if (Math.abs(s) < 60) return rtf.format(Math.round(s), 'second')
        if (Math.abs(s) < 3600) return rtf.format(Math.round(s / 60), 'minute')
        if (Math.abs(s) < 86400) return rtf.format(Math.round(s / 3600), 'hour')
        return rtf.format(Math.round(s / 86400), 'day')
      } catch { return '' }
    },
  }
}
