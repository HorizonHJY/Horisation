import React from 'react'

/** A seller's picture, or their initial on the brand green. */
export default function SellerAvatar({ username, displayName, avatarUrl, size = 28 }) {
  const style = { width: size, height: size, borderRadius: '50%', flexShrink: 0 }
  const name = displayName || username || 'Unknown'

  if (avatarUrl) {
    return <img src={avatarUrl} alt="" style={{ ...style, objectFit: 'cover' }} />
  }
  return (
    <span
      aria-hidden="true"
      style={{
        ...style,
        /* --accent-text, not --accent: white on #6b9cdb is 2.84:1 and this
           initial stands in for a real person across every module. */
        background: 'var(--accent-text)', color: '#fff',
        display: 'flex', alignItems: 'center', justifyContent: 'center',
        fontWeight: 700, fontSize: size * 0.42,
      }}
    >
      {name[0]?.toUpperCase() || '?'}
    </span>
  )
}
