/* Dev-only: transforms en strings to find truncation and hard-coded text.
   Enable via localStorage.setItem('archbay.lang', 'pseudo') or ?lang=pseudo. */

const ACC = { a:'à',e:'é',i:'ì',o:'ô',u:'ù',A:'À',E:'É',I:'Ì',O:'Ô',U:'Ù' }

export function pseudoify(str) {
  // Split on {placeholder} tokens; only transform literal segments.
  const parts = str.split(/(\{\w+\})/g)
  const body = parts.map((p, i) => {
    if (i % 2 === 1) return p // keep placeholder intact
    const accented = p.replace(/[aeiouAEIOU]/g, m => ACC[m] || m)
    const pad = 'ëë'.slice(0, Math.ceil(p.length * 0.35))
    return accented + pad
  }).join('')
  return `⟦${body}⟧`
}

/** Build a pseudo-dict from an en flat dict. */
export function makePseudoDict(flatEn) {
  const out = {}
  for (const [k, v] of Object.entries(flatEn)) {
    out[k] = typeof v === 'string' ? pseudoify(v) : v
  }
  return out
}
