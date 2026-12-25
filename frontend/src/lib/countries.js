/* Country names come from the browser, so the app stores only the two-letter
   code. Safari 14.0 has no Intl.DisplayNames and shows the code. */
const LOCALE = { zh: 'zh-CN', en: 'en-US' }

export function countryName(code, lang) {
  try {
    return new Intl.DisplayNames([LOCALE[lang] || 'en-US'], { type: 'region' }).of(code) || code
  } catch { return code }
}

/** [{ code, name }] in the reader's own alphabetical order. */
export function countryOptions(codes, lang) {
  return codes.map(code => ({ code, name: countryName(code, lang) }))
    .sort((a, b) => a.name.localeCompare(b.name, LOCALE[lang] || 'en-US'))
}
