import { useEffect } from 'react'
import ErrorBoundary from './ErrorBoundary'
import Home from './Home'
import Investigate from './Investigate'
import { Link, usePath } from './router'
import { PillLink } from './ui'

const PAGES = {
  '/': { component: Home, title: 'VigilNetra Investigation Engine' },
  '/investigate': { component: Investigate, title: 'Upload a clip · VigilNetra' },
}

function Nav({ path }) {
  const onUpload = path === '/investigate'
  return (
    <header className="nav">
      <Link className="wordmark" to="/">
        vigilnetra
      </Link>
      <nav className="nav-links" aria-label="Main">
        <Link to="/#pipeline">Pipeline</Link>
        <Link to="/#principles">Principles</Link>
        <Link to="/#faq">FAQ</Link>
        <Link to="/investigate#archives" aria-current={onUpload ? 'page' : undefined}>
          Past investigations
        </Link>
      </nav>
      <div className="nav-actions">
        {!onUpload && <PillLink to="/investigate">Upload a clip</PillLink>}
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
  const page = PAGES[path]
  const Page = page?.component ?? NotFound

  useEffect(() => {
    document.title = page?.title ?? 'Page not found · VigilNetra'
  }, [page])

  return (
    <>
      <a className="skip" href="#main">
        Skip to content
      </a>
      <Nav path={path} />
      <main id="main">
        <ErrorBoundary key={path}>
          <Page />
        </ErrorBoundary>
      </main>
      <Footer />
    </>
  )
}
