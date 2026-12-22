import { useEffect, useState } from 'react'

// Two pages don't justify a routing library: pathname + History API.
// Links like "/#faq" switch page first, then scroll to the anchor.

function scrollToHash(hash) {
  if (!hash) {
    window.scrollTo(0, 0)
    return
  }
  const el = document.getElementById(hash.slice(1))
  if (el) el.scrollIntoView()
}

export function navigate(to) {
  const url = new URL(to, window.location.origin)
  const samePage = url.pathname === window.location.pathname
  window.history.pushState({}, '', url.pathname + url.hash)
  window.dispatchEvent(new Event('vie:navigate'))
  // Let the new page render before looking for the anchor.
  requestAnimationFrame(() => scrollToHash(url.hash || (samePage ? '' : '')))
}

export function usePath() {
  const [path, setPath] = useState(window.location.pathname)
  useEffect(() => {
    const update = () => setPath(window.location.pathname)
    window.addEventListener('popstate', update)
    window.addEventListener('vie:navigate', update)
    // Honour a hash in the URL on first load (e.g. /investigate#archives).
    requestAnimationFrame(() => scrollToHash(window.location.hash))
    return () => {
      window.removeEventListener('popstate', update)
      window.removeEventListener('vie:navigate', update)
    }
  }, [])
  return path
}

export function Link({ to, children, ...rest }) {
  return (
    <a
      href={to}
      onClick={(e) => {
        if (e.defaultPrevented || e.button !== 0 || e.metaKey || e.ctrlKey || e.shiftKey || e.altKey) return
        e.preventDefault()
        navigate(to)
      }}
      {...rest}
    >
      {children}
    </a>
  )
}
