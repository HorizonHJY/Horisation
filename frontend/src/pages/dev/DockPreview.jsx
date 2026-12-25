import React, { useState } from 'react'
import { DockBar } from '../../components/GlassDock'
import { DOCK_LAYOUTS, dockLayout, saveDockLayout } from '../../lib/dockLayout'
import { NAV_SECTIONS } from '../../nav'
import PageShell from '../../components/PageShell'

/* Development only: the phone's bottom switcher with 2 to 7 made-up pages,
   over photos or a list. The layout picked here is used on every real page of
   this dev server too. Temporary, see lib/dockLayout.js. Developer text, so it
   is not in the dictionary. */
const POOL = NAV_SECTIONS.filter(s => ['fun', 'trade'].includes(s.key)).reverse().flatMap(s => s.items).slice(0, 7)
const NAMES = { ring: 'A · ring', row: 'B · row' }
const CARDS = ['m17', 'w03', 'c06', 's08', 'm18', 'p10', 'm19', 'm00', 'c10', 's09', 'w06', 'm10']

export default function DockPreview() {
  const [layout, setLayout] = useState(dockLayout)
  const [n, setN] = useState(6)
  const [active, setActive] = useState(0)
  const [photos, setPhotos] = useState(true)
  const items = POOL.slice(0, n)
  const Choice = ({ on, onClick, children }) => (
    <button type="button" className={`btn btn-sm ${on ? 'btn-primary' : 'btn-outline-secondary'}`} aria-pressed={on} onClick={onClick}>{children}</button>
  )
  return (
    <PageShell title="Dock preview">
      <div className="d-flex flex-wrap gap-2 mb-2">
        {DOCK_LAYOUTS.map(l => <Choice key={l} on={l === layout} onClick={() => { saveDockLayout(l); setLayout(l) }}>{NAMES[l]}</Choice>)}
        <Choice on={photos} onClick={() => setPhotos(p => !p)}>Photos</Choice>
      </div>
      <div className="d-flex flex-wrap gap-2 mb-3">
        {[2, 3, 4, 5, 6, 7].map(k => <Choice key={k} on={k === n} onClick={() => { setN(k); setActive(a => Math.min(a, k - 1)) }}>{k}</Choice>)}
      </div>
      <p aria-live="polite">Page {active + 1} of {n}</p>
      <div style={{ paddingBottom: 90, display: 'grid', gap: 10, gridTemplateColumns: photos ? '1fr 1fr' : '1fr' }}>
        {photos
          ? CARDS.map(c => <img key={c} src={`/tarot/${c}.jpg`} alt="" style={{ width: '100%', borderRadius: 12 }} />)
          : [...Array(24).keys()].map(i => <div key={i} className="card p-3">Row {i + 1}: something to read behind the glass</div>)}
      </div>
      <DockBar
        key={n}
        dock={{ key: `preview-${n}`, title: 'nav.main', items, activeIndex: active }}
        layout={layout}
        counts={{ [POOL[1].to]: 3 }}
        onPick={(i, e) => { e.preventDefault(); setActive(i) }}
      />
    </PageShell>
  )
}
