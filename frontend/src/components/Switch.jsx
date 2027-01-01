import React from 'react'

/** A row that is one on/off switch: its label on the left, the track on the right. */
export default function Switch({ checked, onClick, label, icon, hint }) {
  return (
    <button type="button" role="switch" aria-checked={checked} className="switch-row" onClick={onClick}>
      <span className="switch-row__text">
        <span className="switch-row__label">
          {icon && <i className={`fas ${icon} me-2`} aria-hidden="true" />}
          {label}
        </span>
        {hint && <span className="switch-row__hint">{hint}</span>}
      </span>
      <span className="switch-row__track" aria-hidden="true" />
    </button>
  )
}
