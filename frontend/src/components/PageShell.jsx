import React from 'react'

/* The one page frame. Every routed page sits in `.page-shell` (full width of
   the content area, shared top and bottom padding) and opens with a
   `PageHead`: an <h1 class="page-title"> at the left edge, an optional line
   under it, and the page's own actions at the right. The frame and the title
   never narrow. A page whose content is a form, a questionnaire or long text
   adds `page-shell--narrow` (and may set `--page-body-max`): everything under
   the head is then held to that width and centred, the head is not.
   Styles: index.css, "Page shell". Check: tests/page-shell-check.mjs. */

/** `icon` is a Font Awesome class list; `after` renders inside the h1 after
 *  the title (a count badge, a Latin sub-label); `actions` sits at the right. */
export function PageHead({ title, sub, icon, after, actions, className = '' }) {
  return (
    <header className={`page-head ${className}`.trim()}>
      <div className="page-head__text">
        <h1 className="page-title">
          {icon && <i className={`${icon} page-head__icon`} aria-hidden="true" />}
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
