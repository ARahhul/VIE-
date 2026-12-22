import { useEffect, useState } from 'react'
import { duration } from '../format'

/** Counts on between two answers of the server. */
function Running({ seconds }) {
  const [extra, setExtra] = useState(0)
  useEffect(() => {
    const started = Date.now()
    const timer = setInterval(() => setExtra((Date.now() - started) / 1000), 1000)
    return () => clearInterval(timer)
  }, [seconds])
  return duration(seconds + extra)
}

const SAYS = {
  queued: 'Waiting to start. Investigations run one after the other.',
  running: 'You can close this page. The work goes on, and this address keeps the result.',
}

/** again: there is a report from before on the page. */
export default function Progress({ job, lost, again }) {
  const before = again && (job.status === 'failed' ? 'The report below is from the run before.' : 'Until it is done, the previous report stays below.')
  return (
    <section className="progress-panel" aria-label="Progress">
      <p className="muted">{[SAYS[job.status], before].filter(Boolean).join(' ')}</p>
      {lost && (
        <div className="notice" role="alert">
          <p>Lost contact with the engine. Trying again… If only the connection dropped, the investigation goes on.</p>
        </div>
      )}
      <ol className="steps">
        {job.steps.map((s) => (
          <li key={s.name} className={`step step-${s.state}`}>
            <span className="step-label">{s.label}</span>
            <span className="step-time">
              {s.state === 'running' && s.share !== null && <strong>{Math.round(s.share * 100)}%</strong>}
              {s.state === 'running' && !lost && <Running seconds={s.seconds} />}
              {s.state === 'done' && duration(s.seconds)}
              {s.state === 'failed' && 'stopped here'}
            </span>
            {s.state === 'running' && s.share !== null && (
              <span className="step-bar">
                <span style={{ width: `${s.share * 100}%` }} />
              </span>
            )}
          </li>
        ))}
      </ol>
      <p className="visually-hidden" role="status">
        {job.steps.find((s) => s.state === 'running')?.label ?? ''}
      </p>
    </section>
  )
}
