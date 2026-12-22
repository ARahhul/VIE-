import { useEffect, useState } from 'react'
import Cameras from './Cameras'
import ErrorBoundary from './ErrorBoundary'
import Home from './Home'
import Investigate from './Investigate'
import ReportPage from './report/ReportPage'
import { Link, usePath } from './router'
import { PillLink } from './ui'

const PAGES = {
  '/': { component: Home, title: 'VigilNetra Investigation Engine' },
  '/investigate': { component: Investigate, title: 'Upload a clip · VigilNetra' },
  '/cameras': { component: Cameras, title: 'Cameras · VigilNetra' },
}

/** The page for an address, with what it needs to know from it. */
function pageFor(path) {
  const report = /^\/report\/([\w-]+)\/?$/.exec(path)
  if (report) return { component: ReportPage, props: { id: report[1] }, title: 'Report · VigilNetra' }
  return PAGES[path]
}

function Nav({ path }) {
  const onUpload = path === '/investigate'
  const [open, setOpen] = useState(false) // the menu on small screens
  return (
    <header className="nav" onKeyDown={(e) => e.key === 'Escape' && setOpen(false)}>
      <Link className="wordmark" to="/">
        vigilnetra
      </Link>
      <nav className="nav-links" id="main-menu" aria-label="Main" data-open={open} onClick={() => setOpen(false)}>
        <Link to="/#pipeline">Pipeline</Link>
        <Link to="/#principles">Principles</Link>
        <Link to="/#faq">FAQ</Link>
        <Link to="/investigate#raspberry-pi">Raspberry Pi</Link>
        <Link to="/investigate#archives" aria-current={onUpload ? 'page' : undefined}>
          Past investigations
        </Link>
        <Link to="/cameras" aria-current={path === '/cameras' ? 'page' : undefined}>
          Cameras
        </Link>
      </nav>
      <div className="nav-actions">
        {!onUpload && <PillLink to="/investigate">Upload a clip</PillLink>}
        <button type="button" className="nav-menu" aria-expanded={open} aria-controls="main-menu" onClick={() => setOpen((o) => !o)}>
          {open ? 'Close' : 'Menu'}
        </button>
      </div>
    </header>
  )
}

function Footer() {
  return (
    <footer className="footer">
      <div className="footer-top">
        <p className="footer-mark">vigilnetra</p>
        <nav className="footer-links" aria-label="Footer">
          <Link to="/investigate">Upload a clip</Link>
          <Link to="/investigate#archives">Past investigations</Link>
          <Link to="/cameras">Cameras</Link>
          <Link to="/#pipeline">Pipeline</Link>
          <Link to="/#principles">Principles</Link>
          <a href="/docs">API docs</a>
        </nav>
      </div>
      <p className="footer-note">
        Reports are AI-assisted drafts. They are not certified forensic or legal documents. © 2026 VigilNetra
      </p>
    </footer>
  )
}

function NotFound() {
  return (
    <section className="section page-top">
      <div className="section-head">
        <h1 className="page-title">This page doesn’t exist</h1>
        <p>Check the address, or start from the home page.</p>
        <PillLink to="/">Go to the home page</PillLink>
      </div>
    </section>
  )
}

export default function App() {
  const path = usePath()
  const page = pageFor(path)
  const Page = page?.component ?? NotFound
  const title = page?.title ?? 'Page not found · VigilNetra'

  useEffect(() => {
    document.title = title
  }, [title, path])

  return (
    <>
      <a className="skip" href="#main">
        Skip to content
      </a>
      <Nav path={path} />
      <main id="main">
        <ErrorBoundary key={path}>
          <Page {...page?.props} />
        </ErrorBoundary>
      </main>
      <Footer />
    </>
  )
}
