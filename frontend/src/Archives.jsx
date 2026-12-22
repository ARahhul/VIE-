import { useEffect, useState } from 'react'
import { request } from './api'

function formatDate(iso) {
  const d = new Date(iso)
  return Number.isNaN(d.getTime()) ? '—' : d.toLocaleString(undefined, { dateStyle: 'medium', timeStyle: 'short' })
}

export default function Archives({ version }) {
  const [incidents, setIncidents] = useState(null)
  const [error, setError] = useState(null)
  const [attempt, setAttempt] = useState(0)

  useEffect(() => {
    let cancelled = false
    request('/incidents')
      .then((rows) => {
        if (cancelled) return
        setIncidents(Array.isArray(rows) ? rows : [])
        setError(null)
      })
      .catch((err) => {
        if (!cancelled) setError(`Couldn’t load past investigations. ${err.message}`)
      })
    return () => {
      cancelled = true
    }
  }, [version, attempt])

  return (
    <section className="section" id="archives">
      <div className="section-head">
        <h2>Past investigations</h2>
        <p>Every clip run through the engine, newest first. Reports stay available to download.</p>
      </div>

      <div className="archive card">
        {error && (
          <div className="notice notice-error" role="alert">
            <p>{error}</p>
            <button type="button" className="text-button" onClick={() => setAttempt((a) => a + 1)}>
              Try again
            </button>
          </div>
        )}
        {!error && incidents === null && <p className="muted">Loading investigations…</p>}
        {incidents?.length === 0 && (
          <p className="muted">
            No investigations yet. <a href="#investigate">Upload your first clip</a> to see it here.
          </p>
        )}

        {incidents?.length > 0 && (
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th scope="col">Incident</th>
                  <th scope="col">Clip</th>
                  <th scope="col">Device</th>
                  <th scope="col" className="num">
                    Tracked
                  </th>
                  <th scope="col">Status</th>
                  <th scope="col">Report</th>
                </tr>
              </thead>
              <tbody>
                {incidents.map((row) => (
                  <tr key={row.incident_id}>
                    <td>
                      <span className="mono">{String(row.incident_id).slice(0, 8)}</span>
                      <span className="muted cell-sub">{formatDate(row.created_at)}</span>
                    </td>
                    <td>{row.original_filename ?? '—'}</td>
                    <td className="mono">{row.device_id ?? '—'}</td>
                    <td className="num">{row.num_tracks ?? '—'}</td>
                    <td>
                      <span className={`status status-${row.job_status ?? 'unknown'}`}>
                        {row.job_status ?? 'unknown'}
                      </span>
                    </td>
                    <td>
                      {row.report_available ? (
                        <a href={`/incidents/${row.incident_id}/report`} target="_blank" rel="noreferrer">
                          Download PDF
                        </a>
                      ) : (
                        <span className="muted">—</span>
                      )}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </section>
  )
}
