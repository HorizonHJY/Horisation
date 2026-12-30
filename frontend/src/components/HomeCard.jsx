import React from 'react'

/** A Home module in its own card: painted icon, title, and the module's tags
 *  at the right (`meta`). The icons are public/home/<art>.webp. */
export default function HomeCard({ art, title, meta, className = '', children, ...rest }) {
  return (
    <section className={`home-card ${className}`.trim()} {...rest}>
      <div className="home-card__head">
        <img src={`/home/${art}.webp`} alt="" width="40" height="40" draggable="false" />
        <h2 className="home-title">{title}</h2>
        {meta}
      </div>
      {children}
    </section>
  )
}
