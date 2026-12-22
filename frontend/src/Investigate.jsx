import { useCallback, useEffect, useRef, useState } from 'react'
import Archives from './Archives'
import { ApiError, checkFiles, request, uploadClip } from './api'
import { PillAnchor, PillButton } from './ui'

const POLL_MS = 1500
const MAX_POLL_MS = 15000
// After this many failed polls in a row, tell the person the connection dropped.
const LOST_AFTER = 3

const TIME_RE = /^\s*(?:(\d+):)?(\d+):(\d{1,2}(?:\.\d+)?)\s*$|^\s*\d+(?:\.\d+)?\s*s?\s*$/

const STAGE_LABELS = {
  event_detection: 'locating the accident',
  segment: 'cutting the accident window',
  quality_gate: 'preparing the clip',
  detect_and_track: 'tracking road users',
  kinematics: 'estimating speeds',
  claim_verification: 'checking the narrative',
  report_generation: 'writing the PDF',
}

function FilePick({ id, label, hint, accept, file, onFile, large, invalid }) {
  const [over, setOver] = useState(false)
  return (
    <label
      htmlFor={id}
      className={`drop${large ? ' drop-large' : ''}${over ? ' drop-over' : ''}${file ? ' drop-filled' : ''}${invalid ? ' drop-invalid' : ''}`}
      onDragOver={(e) => {
        e.preventDefault()
        setOver(true)
      }}
      onDragLeave={() => setOver(false)}
      onDrop={(e) => {
        e.preventDefault()
        setOver(false)
        const f = e.dataTransfer.files?.[0]
        if (f) onFile(f)
      }}
    >
      <input
        id={id}
        type="file"
        accept={accept}
        className="visually-hidden"
        onChange={(e) => onFile(e.target.files?.[0] ?? null)}
      />
      <span className="drop-label">{label}</span>
      <span className="drop-name">{file ? file.name : hint}</span>
      {file && <span className="drop-size">{(file.size / 1024 / 1024).toFixed(1)} MB</span>}
    </label>
  )
}

function EngineNotice({ health, onRetry }) {
  if (health.state === 'down') {
    return (
      <div className="notice notice-error" role="alert">
        <p>{health.message}</p>
        <button type="button" className="text-button" onClick={onRetry}>
          Check again
        </button>
      </div>
    )
  }
  if (health.state === 'up' && health.narrativeProblem) {
    return (
      <div className="notice">
        <p>Reports will have tracking and speeds but no written account. {health.narrativeProblem}</p>
      </div>
    )
  }
  return null
}

const STAGES = [
  { key: 'uploaded', label: 'Uploaded' },
  { key: 'running', label: 'Investigating' },
  { key: 'completed', label: 'Report ready' },
]

function JobPanel({ job, upload, onCancel, connectionLost }) {
  if (upload) {
    const pct = Math.round(upload.progress * 100)
    return (
      <div className="job" aria-live="polite">
        <p className="job-heading">Uploading…</p>
        <div className="progress" role="progressbar" aria-valuenow={pct} aria-valuemin={0} aria-valuemax={100}>
          <span style={{ width: `${pct}%` }} />
        </div>
        <p className="muted small">
          {pct < 100 ? `${pct}% of ${upload.sizeMb} MB sent` : 'Checking the clip on the server…'}
        </p>
        {pct < 100 && (
          <button type="button" className="text-button" onClick={onCancel}>
            Cancel upload
          </button>
        )}
      </div>
    )
  }

  if (!job.id) {
    return (
      <div className="job job-empty">
        <p className="job-heading">No investigation running</p>
        <p className="muted">
          Choose a clip and start an investigation. Progress shows here, and the report link appears when it’s done.
        </p>
      </div>
    )
  }

  const failed = job.status === 'failed'
  const done = job.status === 'completed'
  const current = done ? 2 : job.status === 'running' ? 1 : 0

  return (
    <div className="job" aria-live="polite">
      <p className="job-heading">{failed ? 'Investigation failed' : done ? 'Report ready' : 'Investigating…'}</p>
      {job.asset && (
        <p className="muted">
          {job.asset.original_filename}, {job.asset.width}×{job.asset.height}, {job.asset.duration_s?.toFixed(1)} s
        </p>
      )}

      <ol className="stages">
        {STAGES.map((s, i) => {
          let cls = 'stage'
          if (i < current || done) cls += ' stage-done'
          else if (i === current && failed) cls += ' stage-failed'
          else if (i === current) cls += ' stage-active'
          return (
            <li key={s.key} className={cls}>
              {s.label}
            </li>
          )
        })}
      </ol>

      <dl className="job-meta">
        <dt>Incident</dt>
        <dd className="mono">{job.incidentId}</dd>
      </dl>

      {failed && (
        <div className="notice notice-error">
          <p>
            {job.stage && STAGE_LABELS[job.stage] ? `Stopped while ${STAGE_LABELS[job.stage]}. ` : ''}
            {job.error || 'The investigation stopped because of an internal error.'}
          </p>
        </div>
      )}
      {job.warnings?.map((w) => (
        <div className="notice" key={w}>
          <p>{w}</p>
        </div>
      ))}
      {connectionLost && !done && !failed && (
        <p className="muted small">Lost contact with the engine. Still trying; the investigation keeps running on the server.</p>
      )}
      {!done && !failed && !connectionLost && (
        <p className="muted small">Keep this page open. The report link appears here when it’s done.</p>
      )}

      {done && (
        <PillAnchor href={`/incidents/${job.incidentId}/report`} target="_blank" rel="noreferrer">
          Download report (PDF)
        </PillAnchor>
      )}
    </div>
  )
}

export default function Investigate() {
  const [video, setVideo] = useState(null)
  const [sensorLog, setSensorLog] = useState(null)
  const [incidentTime, setIncidentTime] = useState('')
  const [deviceId, setDeviceId] = useState('')
  const [upload, setUpload] = useState(null)
  const [error, setError] = useState(null)
  const [job, setJob] = useState({})
  const [connectionLost, setConnectionLost] = useState(false)
  const [archiveVersion, setArchiveVersion] = useState(0)
  const [health, setHealth] = useState({ state: 'checking' })
  const pollTimer = useRef(null)
  const abortUpload = useRef(null)

  const checkHealth = useCallback(() => {
    setHealth({ state: 'checking' })
    request('/health', { timeoutMs: 8000 })
      .then((h) => setHealth({ state: 'up', narrativeProblem: h.narrative_problem }))
      .catch((err) => setHealth({ state: 'down', message: err.message }))
  }, [])

  useEffect(() => {
    checkHealth()
    return () => {
      clearTimeout(pollTimer.current)
      abortUpload.current?.()
    }
  }, [checkHealth])

  const running = job.status === 'queued' || job.status === 'running'
  useEffect(() => {
    if (!job.id) return
    document.title = running
      ? 'Investigating… · VigilNetra'
      : job.status === 'completed'
        ? 'Report ready · VigilNetra'
        : 'Investigation failed · VigilNetra'
  }, [job.id, job.status, running])

  function poll(id) {
    let failures = 0
    const tick = async () => {
      try {
        const body = await request(`/jobs/${id}`)
        failures = 0
        setConnectionLost(false)
        setJob((j) => ({
          ...j,
          status: body.status,
          error: body.error,
          stage: body.error_stage,
          warnings: body.warnings,
        }))
        if (body.status === 'queued' || body.status === 'running') {
          pollTimer.current = setTimeout(tick, POLL_MS)
        } else {
          setArchiveVersion((v) => v + 1)
        }
      } catch (err) {
        if (err instanceof ApiError && err.status === 404) {
          // The job is gone (database reset); polling forever would never succeed.
          setJob((j) => ({ ...j, status: 'failed', error: err.message }))
          return
        }
        failures += 1
        if (failures >= LOST_AFTER) setConnectionLost(true)
        pollTimer.current = setTimeout(tick, Math.min(POLL_MS * 2 ** failures, MAX_POLL_MS))
      }
    }
    tick()
  }

  const timeNeeded = !sensorLog
  const timeInvalid = incidentTime.trim() !== '' && !TIME_RE.test(incidentTime)

  async function handleSubmit(e) {
    e.preventDefault()
    setError(null)
    const problem =
      checkFiles(video, sensorLog) ??
      (timeInvalid ? 'Enter the accident time as minutes:seconds (for example 1:23) or as seconds.' : null) ??
      (timeNeeded && !incidentTime.trim()
        ? 'Analysing a whole clip is too expensive. Attach the sensor log, or enter when the accident happens (for example 1:23).'
        : null)
    if (problem) {
      setError(problem)
      return
    }
    clearTimeout(pollTimer.current)
    setConnectionLost(false)

    const form = new FormData()
    form.append('video', video)
    if (sensorLog) form.append('sensor_log', sensorLog)
    if (incidentTime.trim()) form.append('incident_time', incidentTime.trim())
    if (deviceId.trim()) form.append('device_id', deviceId.trim())

    const { promise, abort } = uploadClip(form, (progress) => setUpload((u) => (u ? { ...u, progress } : u)))
    abortUpload.current = abort
    setUpload({ progress: 0, sizeMb: (video.size / 1024 / 1024).toFixed(0) })
    try {
      const body = await promise
      setJob({ id: body.job.id, incidentId: body.incident_id, status: body.job.status, asset: body.video_asset })
      setArchiveVersion((v) => v + 1)
      poll(body.job.id)
    } catch (err) {
      if (err.code !== 'cancelled') setError(err.message)
      if (err.code === 'network') checkHealth()
    } finally {
      abortUpload.current = null
      setUpload(null)
    }
  }

  const busy = Boolean(upload) || running

  return (
    <>
      <section className="section page-top" id="investigate">
        <div className="section-head">
          <h1 className="page-title">Upload a clip</h1>
          <p>
            Only the minute before the accident and the 15 seconds after it are analysed. The sensor log finds that moment
            for you; without one, tell us when it happens.
          </p>
        </div>

        <EngineNotice health={health} onRetry={checkHealth} />

        <div className="console">
          <form className="console-form" onSubmit={handleSubmit} noValidate>
            <FilePick
              id="video"
              large
              label="Video clip"
              hint="Drop a clip here or click to choose one (MP4, MOV, AVI or MKV, up to 500 MB)"
              accept="video/*"
              file={video}
              onFile={(f) => {
                setVideo(f)
                setError(null)
              }}
            />
            <div className="console-row">
              <FilePick
                id="sensor"
                label="Sensor log"
                hint="JSON from OBD, GPS or IMU. Finds the accident automatically."
                accept="application/json,.json"
                file={sensorLog}
                onFile={(f) => {
                  setSensorLog(f)
                  setError(null)
                }}
              />
              <div className="field">
                <label htmlFor="incident-time">
                  When does the accident happen? {timeNeeded ? '(required without a sensor log)' : '(optional)'}
                </label>
                <input
                  id="incident-time"
                  type="text"
                  inputMode="decimal"
                  value={incidentTime}
                  onChange={(e) => setIncidentTime(e.target.value)}
                  placeholder="1:23"
                  autoComplete="off"
                  aria-invalid={timeInvalid}
                  aria-describedby="incident-time-hint"
                />
                <span className="field-hint" id="incident-time-hint">
                  {timeInvalid
                    ? 'Use minutes:seconds, like 1:23, or seconds, like 83.'
                    : sensorLog
                      ? 'Leave blank to use the impact in the sensor log.'
                      : 'Minutes:seconds into the clip.'}
                </span>
              </div>
            </div>
            <div className="field field-narrow">
              <label htmlFor="device">Device ID (optional)</label>
              <input
                id="device"
                type="text"
                value={deviceId}
                onChange={(e) => setDeviceId(e.target.value)}
                placeholder="vn-unit-001"
                autoComplete="off"
                maxLength={100}
              />
              <span className="field-hint">Links the clip to a calibrated camera profile.</span>
            </div>
            {error && (
              <div className="notice notice-error" role="alert">
                <p>{error}</p>
              </div>
            )}
            <PillButton type="submit" className="pill-solid" disabled={busy || health.state === 'down'}>
              {upload ? 'Uploading…' : running ? 'Investigation running…' : 'Investigate clip'}
            </PillButton>
          </form>
          <JobPanel
            job={job}
            upload={upload}
            onCancel={() => abortUpload.current?.()}
            connectionLost={connectionLost}
          />
        </div>
      </section>
      <Archives version={archiveVersion} />
    </>
  )
}
