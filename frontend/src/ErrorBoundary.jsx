import { Component } from 'react'

// A rendering bug shouldn't blank the whole page. Shows a way back instead.
export default class ErrorBoundary extends Component {
  state = { failed: false }

  static getDerivedStateFromError() {
    return { failed: true }
  }

  componentDidCatch(error, info) {
    console.error('Page crashed:', error, info.componentStack)
  }

  render() {
    if (!this.state.failed) return this.props.children
    return (
      <section className="section page-top">
        <div className="section-head">
          <h1 className="page-title">This page stopped working</h1>
          <p>Something went wrong while showing it. Reload to try again; uploads already started keep running on the server.</p>
          <button type="button" className="pill pill-solid" onClick={() => window.location.reload()}>
            <span className="pill-label">Reload the page</span>
          </button>
        </div>
      </section>
    )
  }
}
