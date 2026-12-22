import { useCallback, useEffect, useRef, useState } from 'react'
import Archives from './Archives'
import { checkFiles, request, uploadClip } from './api'
import FilePick from './FilePick'
import { describeCamera } from './lens'
import PiRecordings from './PiRecordings'
import { Link, navigate } from './router'
import { PillButton } from './ui'

const TIME_RE = /^\s*(?:(\d+):)?(\d+):(\d{1,2}(?:\.\d+)?)\s*$|^\s*\d+(?:\.\d+)?\s*s?\s*$/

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

function Upload({ upload, onCancel }) {
  const percent = Math.round(upload.progress * 100)
  return (
    <aside className="job">
      <h2 className="job-heading">Uploading…</h2>
      <div className="progress" role="progressbar" aria-label="Upload" aria-valuenow={percent} aria-valuemin={0} aria-valuemax={100}>
        <span style={{ width: `${percent}%` }} />
      </div>
      <p className="muted small" role="status">
        {percent < 100 ? `${percent}% of ${upload.sizeMb} MB sent` : 'Checking the clip on the server…'}
      </p>
      {percent < 100 && (
        <button type="button" className="text-button job-cancel" onClick={onCancel}>
          Cancel upload
        </button>
      )}
    </aside>
  )
}

function WhatHappens() {
  return (
    <aside className="job">
      <h2 className="job-heading">What happens next</h2>
      <ol className="next">
        <li>The clip is cut to the minute before the accident and the 15 seconds after it.</li>
        <li>Everyone on the road is tracked and measured, and an AI model describes what it sees. It takes a few minutes.</li>
        <li>You get the video with everything marked in it, the events and measurements on one time line, and a PDF.</li>
      </ol>
    </aside>
  )
}

/** The cameras with a profile, for the device field. Without them the field still works. */
function useCameras() {
  const [cameras, setCameras] = useState([])
  useEffect(() => {
    let stopped = false
    request('/device-profiles')
      .then((rows) => !stopped && Array.isArray(rows) && setCameras(rows))
      .catch(() => {})
    return () => {
      stopped = true
    }
  }, [])
  return cameras
}

function DeviceField({ value, onChange }) {
  const cameras = useCameras()
  const typed = value.trim()
  const known = cameras.find((c) => c.device_id === typed)
  return (
    <div className="field">
      <label htmlFor="device">Device ID (optional)</label>
      <input
        id="device"
        type="text"
        list="known-devices"
        value={value}
        onChange={(e) => onChange(e.target.value)}
        placeholder="vn-unit-001"
        autoComplete="off"
        maxLength={100}
        aria-describedby="device-hint"
      />
      <datalist id="known-devices">
        {cameras.map((c) => (
          <option key={c.device_id} value={c.device_id} />
        ))}
      </datalist>
      <span className="field-hint" id="device-hint">
        {known
          ? describeCamera(known)
          : typed
            ? 'A new camera. You can enter its lens and height later, under Cameras.'
            : 'Which camera recorded this. What is known about its lens and height makes speeds more exact. '}
        {!typed && <Link to="/cameras">See cameras</Link>}
      </span>
    </div>
  )
}

export default function Investigate() {
  const [video, setVideo] = useState(null)
  const [sensorLog, setSensorLog] = useState(null)
  const [driverVideo, setDriverVideo] = useState(null)
  const [incidentTime, setIncidentTime] = useState('')
  const [deviceId, setDeviceId] = useState('')
  const [upload, setUpload] = useState(null)
  const [error, setError] = useState(null)
  const [health, setHealth] = useState({ state: 'checking' })
  const abortUpload = useRef(null)

  const checkHealth = useCallback(() => {
    setHealth({ state: 'checking' })
    request('/health', { timeoutMs: 8000 })
      .then((h) => setHealth({ state: 'up', narrativeProblem: h.narrative_problem }))
      .catch((err) => setHealth({ state: 'down', message: err.message }))
  }, [])

  useEffect(() => {
    checkHealth()
    return () => abortUpload.current?.()
  }, [checkHealth])

  const timeNeeded = !sensorLog
  const timeInvalid = incidentTime.trim() !== '' && !TIME_RE.test(incidentTime)

  /** Sets one of the files; whatever was wrong before may be right now. */
  const choose = (set) => (file) => {
    set(file)
    setError(null)
  }

  async function handleSubmit(e) {
    e.preventDefault()
    setError(null)
    const problem =
      checkFiles(video, sensorLog, driverVideo) ??
      (timeInvalid ? 'Enter the accident time as minutes:seconds (for example 1:23) or as seconds.' : null) ??
      (timeNeeded && !incidentTime.trim()
        ? 'Analysing a whole clip is too expensive. Attach the sensor log, or enter when the accident happens (for example 1:23).'
        : null)
    if (problem) {
      setError(problem)
      return
    }

    const form = new FormData()
    form.append('video', video)
    if (sensorLog) form.append('sensor_log', sensorLog)
    if (driverVideo) form.append('driver_video', driverVideo)
    if (incidentTime.trim()) form.append('incident_time', incidentTime.trim())
    if (deviceId.trim()) form.append('device_id', deviceId.trim())

    const { promise, abort } = uploadClip(form, (progress) => setUpload((u) => (u ? { ...u, progress } : u)))
    abortUpload.current = abort
    setUpload({ progress: 0, sizeMb: ((video.size + (driverVideo?.size ?? 0)) / 1024 / 1024).toFixed(0) })
    try {
      const body = await promise
      abortUpload.current = null
      navigate(`/report/${body.incident_id}`)
    } catch (err) {
      abortUpload.current = null
      setUpload(null)
      if (err.code !== 'cancelled') setError(err.message)
      if (err.code === 'network') checkHealth()
    }
  }

  const busy = Boolean(upload)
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

        <PiRecordings
          disabled={busy}
          onUse={(clip, log) => {
            setVideo(clip)
            setSensorLog(log)
            setDriverVideo(null)
            setIncidentTime('')
            setError(null)
            document.getElementById('upload-form')?.scrollIntoView()
          }}
        />

        <div className="console" id="upload-form">
          <form className="console-form" onSubmit={handleSubmit} noValidate>
            <FilePick
              id="video"
              large
              label="Video clip"
              hint="Drop a clip here or click to choose one (MP4, MOV, AVI or MKV, up to 500 MB)"
              accept="video/*"
              file={video}
              onFile={choose(setVideo)}
            />
            <div className="console-row">
              <FilePick
                id="sensor"
                label="Sensor log"
                hint="JSON from OBD, GPS or IMU. Finds the accident automatically."
                accept="application/json,.json"
                file={sensorLog}
                onFile={choose(setSensorLog)}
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
            <div className="console-row">
              <FilePick
                id="driver"
                label="Driver camera (optional)"
                hint="A second clip, facing the driver, that starts at the same moment. Its part around the accident goes to the AI model too."
                accept="video/*"
                file={driverVideo}
                onFile={choose(setDriverVideo)}
              />
              <DeviceField value={deviceId} onChange={setDeviceId} />
            </div>
            {error && (
              <div className="notice notice-error" role="alert">
                <p>{error}</p>
              </div>
            )}
            <PillButton type="submit" className="pill-solid" disabled={busy || health.state === 'down'}>
              {busy ? 'Uploading…' : 'Investigate clip'}
            </PillButton>
          </form>
          {upload ? <Upload upload={upload} onCancel={() => abortUpload.current?.()} /> : <WhatHappens />}
        </div>
      </section>
      <Archives />
    </>
  )
}
