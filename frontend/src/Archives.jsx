import { useEffect, useState } from 'react'
import { request } from './api'
import { formatDate } from './format'
import { Link } from './router'

const REFRESH_MS = 5000
const STATUS = { queued: 'Waiting', running: 'Running', completed: 'Done', failed: 'Failed' }

export default function Archives() {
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
  }, [attempt])

  // While one of them runs, the list looks again now and then.
  const active = Boolean(incidents?.some((row) => row.job_status === 'queued' || row.job_status === 'running'))
  useEffect(() => {
    if (!active) return undefined
    const timer = setInterval(() => setAttempt((a) => a + 1), REFRESH_MS)
    return () => clearInterval(timer)
  }, [active])

  return (
    <section className="section" id="archives">
      <div className="section-head">
        <h2>Past investigations</h2>
        <p>Every clip run through the engine, newest first. Open one for its video, events and measurements.</p>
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
        {!error && incidents?.length === 0 && (
          <p className="muted">
            No investigations yet. <a href="#investigate">Upload your first clip</a> to see it here.
          </p>
        )}

        {incidents?.length > 0 && (
          <div className="table-wrap">
            <table className="archive-table">
              <thead>
                <tr>
                  <th scope="col">Clip</th>
                  <th scope="col">Incident</th>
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
                      <Link to={`/report/${row.incident_id}`}>{row.original_filename ?? 'Unnamed clip'}</Link>
                      <span className="muted cell-sub">{formatDate(row.created_at)}</span>
                    </td>
                    <td className="mono">{String(row.incident_id).slice(0, 8)}</td>
                    <td className="mono">{row.device_id ?? '–'}</td>
                    <td className="num">{row.num_tracks ?? '–'}</td>
                    <td>
                      <span className={`status status-${row.job_status ?? 'unknown'}`}>{STATUS[row.job_status] ?? 'Unknown'}</span>
                    </td>
                    <td>
                      {row.report_available ? (
                        <a href={`/incidents/${row.incident_id}/report`} target="_blank" rel="noreferrer">
                          Download PDF
                        </a>
                      ) : (
                        <span className="muted">–</span>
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
