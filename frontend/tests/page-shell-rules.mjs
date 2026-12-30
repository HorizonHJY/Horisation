// What "one page shell" means, as assertions over the rows that
// page-shell-check.mjs measures. Kept apart from the browser script so the
// rules can be read (and changed) without reading Playwright code.
//
// Three kinds of page:
// - standard: `.page-shell` + `PageHead`. The outer block fills the content
//   area, one h1.page-title at the left edge, shared size and top.
// - surface: a page that paints its own full-bleed table (Tarot, Tarot
//   history, BaZi). It runs past the content padding on purpose and keeps its
//   own typeface; its title still starts at the content area's left edge.
// - app: a page that is one two-pane tool with its title inside a pane
//   (Memo): it has no page title, so no title icon either. Farm is measured
//   for width and for its title icon; its header is its own.
export const KIND = {
  tarot: 'surface', 'tarot-history': 'surface', 'tarot-deck': 'surface', bazi: 'surface',
  hormemo: 'app', farm: 'width-only',
}
// The Fun group pages: no title icon, and on a phone the title sits higher.
const COVERS = new Set(['fun-tests', 'fun-games', 'fun-party'])
const DESKTOP = 992
const TITLE_PX = { desktop: 33.6, phone: 27.2 }   // .page-title: 2.1rem / 1.7rem
// The title icon, in em of the title's own font size (index.css, PageIcon).
const ICON = { size: 0.78, gap: 0.4, tolerance: 0.03, mid: 0.1 }

/** One icon at the start of the title, the sidebar's for that route, at the
 *  shared proportion. Applies to every page with a page title: standard,
 *  surface and Farm alike. */
function iconProblems(r, where) {
  const out = []
  if (r.icons !== 1 || !r.icon) { out.push(`${where}: ${r.icons || 0} icon(s) in the title, expected 1`); return out }
  if (r.navIcon && r.icon !== r.navIcon) out.push(`${where}: title icon ${r.icon}, sidebar shows ${r.navIcon}`)
  if (Math.abs(r.iSize - ICON.size) > ICON.tolerance || r.iSquare) out.push(`${where}: icon ${r.iSize}em${r.iSquare ? ', not square' : ''}, expected ${ICON.size}em`)
  if (r.iFirst) out.push(`${where}: icon is not at the start of the title`)
  if (typeof r.iGap !== 'number' || Math.abs(r.iGap - ICON.gap) > ICON.tolerance) out.push(`${where}: ${r.iGap}em between icon and title, expected ${ICON.gap}em`)
  if (typeof r.iMid !== 'number' || Math.abs(r.iMid) > ICON.mid) out.push(`${where}: icon centre is ${r.iMid}em off the title text's centre`)
  return out
}

export function strictProblems(rows) {
  const out = []
  const tops = {}
  for (const r of rows) {
    const where = `${r.page} ${r.at}`
    const width = Number(r.at.split('@')[1])
    const kind = KIND[r.page] || 'standard'
    if (r.note) { out.push(`${where}: ${r.note}`); continue }
    if (r.errors) out.push(`${where}: ${r.errors} console / page error(s)`)
    if (r.overflow && kind !== 'surface') out.push(`${where}: horizontal overflow`)
    if (kind === 'app') continue
    if (!COVERS.has(r.page)) out.push(...iconProblems(r, where))
    else if (r.icons) out.push(`${where}: ${r.icons} icon(s) in the title, expected none`)
    if (kind === 'surface') {
      if (r.h1 !== 1) out.push(`${where}: ${r.h1} visible h1`)
      if (r.page !== 'tarot-history' && Math.abs(r.tLeft) > 1) out.push(`${where}: title starts ${r.tLeft}px from the content edge`)
      continue
    }
    if (r.gapL !== 0 || r.gapR !== 0 || r.maxw !== 'none') out.push(`${where}: outer block ${r.width}px in a ${r.area}px area (max-width ${r.maxw})`)
    if (kind === 'width-only') continue
    if (!r.outer.includes('page-shell')) out.push(`${where}: outer block is ${r.outer}, not .page-shell`)
    if (r.h1 !== 1) out.push(`${where}: ${r.h1} visible h1`)
    if (r.title !== 'h1.page-title') out.push(`${where}: title is ${r.title}`)
    const want = width >= 768 ? TITLE_PX.desktop : TITLE_PX.phone
    if (Math.abs(r.size - want) > 0.2) out.push(`${where}: title ${r.size}px, expected ${want}px`)
    if (Math.abs(r.tLeft) > 1) out.push(`${where}: title starts ${r.tLeft}px from the content edge`)
    if (COVERS.has(r.page) && width < 768) continue
    const key = r.at
    tops[key] ??= []
    tops[key].push([r.page, r.tTop])
  }
  // Same top for every standard title at one width (2px for font metrics).
  for (const [at, list] of Object.entries(tops)) {
    const counts = {}
    for (const [, top] of list) counts[top] = (counts[top] || 0) + 1
    const usual = Number(Object.entries(counts).sort((a, b) => b[1] - a[1])[0][0])
    for (const [page, top] of list) if (Math.abs(top - usual) > 2) out.push(`${page} ${at}: title top ${top}px, the others are at ${usual}px`)
  }
  return out
}
