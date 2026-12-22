import { Link } from './router'

export function Arrow() {
  return (
    <svg viewBox="0 0 16 16" width="16" height="16" aria-hidden="true">
      <path d="M4.5 11.5 11.5 4.5M5.5 4.5h6v6" fill="none" stroke="currentColor" strokeWidth="1.4" />
    </svg>
  )
}

function PillInner({ children }) {
  return (
    <>
      <span className="pill-label">{children}</span>
      <span className="pill-chip">
        <Arrow />
      </span>
    </>
  )
}

/** In-app page link styled as a pill. */
export function PillLink({ to, children, className = '', ...rest }) {
  return (
    <Link to={to} className={`pill ${className}`} {...rest}>
      <PillInner>{children}</PillInner>
    </Link>
  )
}

/** Link to a server resource (e.g. a PDF) — not routed client-side. */
export function PillAnchor({ href, children, className = '', ...rest }) {
  return (
    <a href={href} className={`pill ${className}`} {...rest}>
      <PillInner>{children}</PillInner>
    </a>
  )
}

export function PillButton({ children, className = '', ...rest }) {
  return (
    <button className={`pill ${className}`} {...rest}>
      <PillInner>{children}</PillInner>
    </button>
  )
}
