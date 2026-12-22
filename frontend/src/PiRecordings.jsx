import { useEffect, useRef, useState } from 'react'
import { ApiError, request } from './api'
import { fileSize } from './format'
import { PillButton } from './ui'

const ADDRESS_KEY = 'vie.piAddress'

function savedAddress() {
  try {
    return localStorage.getItem(ADDRESS_KEY) ?? ''
  } catch {
    return ''
  }
}

const clock = (s) => `${Math.floor(s / 60)}:${(s % 60).toFixed(1).padStart(4, '0')}`

/** "20261222_100337_switchtest" -> "22 Dec 2026, 10:03" and "switchtest" */
function title(name) {
  const m = /^(\d{4})(\d\d)(\d\d)_(\d\d)(\d\d)(\d\d)_?(.*)$/.exec(name)
  if (!m) return { when: name, tag: '' }
  const day = new Date(+m[1], m[2] - 1, +m[3]).toLocaleDateString('en-GB', { day: 'numeric', month: 'short', year: 'numeric' })
  return { when: `${day}, ${m[4]}:${m[5]}`, tag: m[7] }
}

function facts(r) {
  const hits = r.hits.slice(0, 4).map((h) => `${h.switch} at ${clock(h.t)}`).join(', ')
  return [
    ['Length', r.duration_s ? clock(r.duration_s) : 'unknown'],
    ['Impact switch', hits || 'no hit'],
    ['Motion sensor', r.imu_samples ? `${r.imu_samples.toLocaleString('en')} readings` : 'not recorded'],
    ['GPS', r.gps_samples ? `${r.gps_samples} positions` : 'no position fix'],
    ['Distance ahead', r.depth_readings ? `${r.depth_readings} readings` : 'none'],
  ]
}

async function fetchFile(url, name, type) {
  let res
  try {
    res = await fetch(url)
  } catch {
    throw new ApiError('The connection to the Pi dropped. Try again.')
  }
  if (!res.ok) {
    const body = await res.json().catch(() => null)
    throw new ApiError(body?.detail ?? 'The file couldn’t be copied from the Pi. Try again.')
  }
  try {
    return new File([await res.blob()], name, { type })
  } catch {
    throw new ApiError('The connection to the Pi dropped while copying. Try again.')
  }
}

/** Browse the rig's recordings; onUse(video, sensorLog) puts one in the upload form. */
export default function PiRecordings({ onUse, disabled }) {
  const [address, setAddress] = useState(savedAddress)
  const [state, setState] = useState({ status: 'idle' })
  const [copying, setCopying] = useState(null)
  const [error, setError] = useState(null)
  const alive = useRef(true)
  useEffect(() => {
    alive.current = true
    return () => {
      alive.current = false
    }
  }, [])

  async function connect(e) {
    e?.preventDefault()
    setError(null)
    setState((s) => ({ ...s, status: 'connecting' }))
    const typed = address.trim()
    try {
      const body = await request(`/pi/recordings${typed ? `?host=${encodeURIComponent(typed)}` : ''}`, { timeoutMs: 30000 })
      if (!alive.current) return
      setAddress(body.address)
      setState({ status: 'connected', address: body.address, recordings: body.recordings })
      try {
        localStorage.setItem(ADDRESS_KEY, body.address)
      } catch {
        // Private browsing: the address is simply not remembered.
      }
    } catch (err) {
      if (!alive.current) return
      setState({ status: 'failed' })
      setError(err.message)
    }
  }

  const url = (name, kind, extra = '') =>
    `/pi/recordings/${encodeURIComponent(name)}/${kind}?host=${encodeURIComponent(state.address)}${extra}`

  async function use(r) {
    setError(null)
    setCopying(r.name)
    try {
      const video = await fetchFile(url(r.name, 'video.mp4'), `${r.name}_video.mp4`, 'video/mp4')
      const log = r.files['sensor_log.json']
        ? await fetchFile(url(r.name, 'sensor_log.json'), `${r.name}_sensor_log.json`, 'application/json')
        : null
      if (alive.current) onUse(video, log)
    } catch (err) {
      if (alive.current) setError(err.message)
    } finally {
      if (alive.current) setCopying(null)
    }
  }

  const connecting = state.status === 'connecting'
  const list = state.recordings

  return (
    <section className="pi" id="raspberry-pi" aria-labelledby="pi-title">
      <div className="pi-head">
        <div>
          <h2 id="pi-title">Recorded on the Raspberry Pi?</h2>
          <p className="muted">Connect to it over the same Wi-Fi to watch its recordings and investigate one directly.</p>
        </div>
        <form className="pi-connect" onSubmit={connect} noValidate>
          {(state.status === 'failed' || list) && (
            <div className="field">
              <label htmlFor="pi-address">Pi’s address</label>
              <input
                id="pi-address"
                type="text"
                inputMode="decimal"
                value={address}
                onChange={(e) => setAddress(e.target.value)}
                placeholder="192.168.0.109"
                autoComplete="off"
              />
            </div>
          )}
          <PillButton type="submit" disabled={connecting || Boolean(copying)}>
            {connecting ? 'Connecting…' : list ? 'Refresh' : 'Connect to Raspberry Pi'}
          </PillButton>
        </form>
      </div>

      {error && (
        <div className="notice notice-error" role="alert">
          <p>{error}</p>
        </div>
      )}

      {list && (
        <div aria-live="polite">
          <p className="pi-status">
            Connected to {state.address}. {list.length === 0 ? 'No recordings on it yet.' : `${list.length} recording${list.length === 1 ? '' : 's'}.`}
          </p>
          <ul className="pi-list">
            {list.map((r) => {
              const { when, tag } = title(r.name)
              return (
                <li key={r.name} className="pi-item">
                  <h3>
                    {when} {tag && <small>{tag}</small>}
                  </h3>
                  {r.ready ? (
                    <>
                      <video controls playsInline preload="metadata" src={`${url(r.name, 'video.mp4')}#t=0.1`} aria-label={`Recording of ${when}`} />
                      <dl>
                        {facts(r).map(([k, v]) => (
                          <div key={k}>
                            <dt>{k}</dt>
                            <dd>{v}</dd>
                          </div>
                        ))}
                      </dl>
                      <div className="pi-actions">
                        <PillButton type="button" onClick={() => use(r)} disabled={disabled || Boolean(copying)}>
                          {copying === r.name ? 'Copying from the Pi…' : 'Use this recording'}
                        </PillButton>
                        <a href={url(r.name, 'video.mp4', '&download=true')}>Download video ({fileSize(r.files['video.mp4'])})</a>
                        {r.files['sensor_log.json'] && (
                          <a href={url(r.name, 'sensor_log.json', '&download=true')}>
                            Download sensor log ({fileSize(r.files['sensor_log.json'])})
                          </a>
                        )}
                      </div>
                    </>
                  ) : (
                    <p className="muted">
                      {r.busy
                        ? 'Still recording, or preparing the files. Refresh in a while.'
                        : 'The upload files for this recording were never made on the Pi.'}
                    </p>
                  )}
                </li>
              )
            })}
          </ul>
        </div>
      )}
    </section>
  )
}
