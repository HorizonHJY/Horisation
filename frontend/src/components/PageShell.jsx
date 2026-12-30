import React from 'react'

/* The one page frame. Every routed page sits in `.page-shell` (full width of
   the content area, shared top and bottom padding) and opens with a
   `PageHead`: an <h1 class="page-title"> at the left edge, an optional line
   under it, and the page's own actions at the right. The frame and the title
   never narrow. Every title carries the page's icon, the one the sidebar
   shows for it (the three Fun group pages have none). A page whose content is a form, a questionnaire or long text
   adds `page-shell--narrow` (and may set `--page-body-max`): everything under
   the head is then held to that width and centred, the head is not.
   Styles: index.css, "Page shell". Check: tests/page-shell-check.mjs. */

/** The picture beside a page title: a Lucide component, taken from
 *  `pageIcon(route)` in nav.js so it matches the sidebar. Sized in em, so it
 *  follows the title's own size; decorative, the title says the same thing.
 *  `inline` is for a page that draws its own <h1> outside PageHead (Tarot,
 *  BaZi, Farm): the icon then carries its own gap and baseline. */
export function PageIcon({ icon: Icon, inline = false }) {
  if (!Icon || typeof Icon === 'string') return null
  return <Icon className={`page-head__icon${inline ? ' page-head__icon--inline' : ''}`} strokeWidth={1.75} aria-hidden="true" focusable="false" />
}

/** `icon` is a Lucide component (see PageIcon); `after` renders inside the h1
 *  after the title (a count badge, a Latin sub-label); `actions` sits at the
 *  right. */
export function PageHead({ title, sub, icon, after, actions, className = '' }) {
  return (
    <header className={`page-head ${className}`.trim()}>
      <div className="page-head__text">
        <h1 className="page-title">
          <PageIcon icon={icon} />
          <span>{title}</span>
          {after}
        </h1>
        {sub && <p className="page-head__sub">{sub}</p>}
      </div>
      {actions && <div className="page-head__actions">{actions}</div>}
    </header>
  )
}

export default function PageShell({ title, sub, icon, after, actions, narrow = false, bodyMax, className = '', children }) {
  const style = bodyMax ? { '--page-body-max': typeof bodyMax === 'number' ? `${bodyMax}px` : bodyMax } : undefined
  return (
    <div className={`page-shell${narrow ? ' page-shell--narrow' : ''} ${className}`.trim()} style={style}>
      {title != null && <PageHead title={title} sub={sub} icon={icon} after={after} actions={actions} />}
      {children}
    </div>
  )
}
