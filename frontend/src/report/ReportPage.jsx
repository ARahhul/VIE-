import { useEffect, useRef, useState } from 'react'
import { formatDate } from '../format'
import { Link } from '../router'
import { PillAnchor, PillLink } from '../ui'
import Desk from './Desk'
import Progress from './Progress'
import './report.css'
import { Confidence, DriverPart, Factors, Limits, Speeds, Stills, Summary } from './Sections'
import { isActive, useInvestigation } from './useInvestigation'

/** The question before an investigation runs once more. */
function RunAgain({ onRun, onClose }) {
  const [error, setError] = useState(null)
  const [busy, setBusy] = useState(false)

  async function run() {
    setBusy(true)
    setError(null)
    try {
      await onRun()
      onClose()
    } catch (err) {
      setError(err.message)
      setBusy(false)
    }
  }

  return (
    <div className="ask" role="group" aria-label="Run it again">
      <p>
        Analyses the stored clip once more, with the current software and camera profile. The AI model is used again, which costs
        credits. This report stays until the new one is done.
      </p>
      {error && (
        <p className="error" role="alert">
          {error}
        </p>
      )}
      <div className="ask-actions">
        <button type="button" className="pill pill-solid" onClick={run} disabled={busy}>
          <span className="pill-label">Run it again</span>
        </button>
        <button type="button" className="text-button" onClick={onClose}>
          Cancel
        </button>
      </div>
    </div>
  )
}

function Report({ incidentId, report }) {
  const desk = useRef(null)
  const { page, boxes } = report
  const show = (t) => desk.current?.show(t)
  return (
    <>
      {page.warnings.map((w) => (
        <div className="notice" key={w}>
          <p>{w}</p>
        </div>
      ))}
      <Desk ref={desk} incidentId={incidentId} page={page} boxes={boxes} />
      <Summary page={page} />
      <Factors page={page} show={show} />
      <Speeds page={page} show={show} />
      <DriverPart page={page} show={show} />
      <Stills incidentId={incidentId} page={page} show={show} />
      <Confidence page={page} />
      <Limits page={page} />
    </>
  )
}

export default function ReportPage({ id }) {
  const { found, report, error, lost, runAgain } = useInvestigation(id)
  const [asking, setAsking] = useState(false)
  const job = found?.job
  const active = isActive(job)
  const failed = job?.status === 'failed'
  const name = found?.original_filename ?? 'Investigation'

  useEffect(() => {
    if (!found) return
    const running = job?.steps.find((s) => s.state === 'running')
    const share = running?.share ? ` ${Math.round(running.share * 100)}%` : ''
    document.title = active ? `Investigating…${share} · VigilNetra` : failed ? 'Investigation failed · VigilNetra' : `${name} · VigilNetra`
  }, [found, job, active, failed, name])

  if (!found && !error) {
    return (
      <div className="report">
        <p className="muted" role="status">
          {lost ? 'Couldn’t reach the investigation engine. Still trying.' : 'Opening the investigation…'}
        </p>
      </div>
    )
  }
  if (!found) {
    return (
      <div className="report">
        <h1 className="report-title">Nothing to show here</h1>
        <p className="muted">{error}</p>
        <PillLink to="/investigate#archives">See past investigations</PillLink>
      </div>
    )
  }

  return (
    <article className="report">
      <header className="report-head">
        <div>
          <Link to="/investigate#archives" className="back">
            Past investigations
          </Link>
          <h1 className="report-title">{name}</h1>
          <p className="muted">
            Uploaded {formatDate(found.created_at)}
            {found.device_id && `, camera ${found.device_id}`}
          </p>
        </div>
        <div className="report-actions">
          {found.report_available && (
            <PillAnchor href={`/incidents/${id}/report`} target="_blank" rel="noreferrer">
              Download PDF
            </PillAnchor>
          )}
          {found.can_run_again && (
            <button type="button" className="text-button" aria-expanded={asking} onClick={() => setAsking((a) => !a)}>
              Run it again
            </button>
          )}
        </div>
      </header>
      {asking && <RunAgain onRun={runAgain} onClose={() => setAsking(false)} />}

      {failed && (
        <div className="notice notice-error" role="alert">
          <p>{job.error ?? 'The investigation stopped because of an internal error.'}</p>
        </div>
      )}
      {job?.warnings.map((w) => (
        <div className="notice" key={w}>
          <p>{w}</p>
        </div>
      ))}
      {error && (
        <div className="notice notice-error" role="alert">
          <p>{error}</p>
        </div>
      )}
      {(active || (failed && job.steps.length > 0)) && <Progress job={job} lost={lost} again={Boolean(report)} />}
      {report && <Report key={report.page.version} incidentId={id} report={report} />}
      {!report && !active && !failed && !error && (
        <p className="muted" role="status">
          Opening the report…
        </p>
      )}
    </article>
  )
}
