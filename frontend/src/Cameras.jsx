import { useCallback, useEffect, useState } from 'react'
import { request } from './api'
import FilePick from './FilePick'
import { plural } from './format'
import { cameraFacts, readLensFile } from './lens'
import { PillButton } from './ui'

const url = (id) => `/device-profiles/${encodeURIComponent(id)}`

/** "1,2" or "1.2" -> 1.2, "" -> null (nobody measured it), anything else -> NaN. */
const number = (text) => (text.trim() === '' ? null : Number(text.trim().replace(',', '.')))

/** The form for one camera. Without a camera it makes a new one, whose ID can't be one of those taken. */
function CameraForm({ camera, taken = [], onSaved, onCancel }) {
  const [id, setId] = useState(camera?.device_id ?? '')
  const [height, setHeight] = useState(String(camera?.mount_height_m ?? ''))
  const [tilt, setTilt] = useState(String(camera?.pitch_deg ?? ''))
  const [lensFile, setLensFile] = useState(null)
  const [forgetLens, setForgetLens] = useState(false)
  const [error, setError] = useState(null)
  const [busy, setBusy] = useState(false)
  const field = (name) => `${name}-${camera?.device_id ?? 'new'}`

  async function save(e) {
    e.preventDefault()
    setError(null)
    const mount_height_m = number(height)
    const pitch_deg = number(tilt)
    if (!id.trim()) return setError('Give the camera an ID. Enter the same ID when you upload its clips.')
    if (taken.includes(id.trim())) return setError('There already is a camera with this ID. Edit that one instead.')
    if (mount_height_m !== null && !(mount_height_m > 0 && mount_height_m <= 5)) {
      return setError('Enter the height in metres, above 0 and up to 5, like 1.2.')
    }
    if (pitch_deg !== null && !(Math.abs(pitch_deg) <= 45)) return setError('Enter the tilt in degrees, from -45 to 45.')
    setBusy(true)
    try {
      const lens = lensFile ? await readLensFile(lensFile) : forgetLens ? { intrinsics: null, fisheye_coeffs: null } : {}
      // A lens file without distortion must not leave the old lens's distortion behind.
      const body = { ...(lensFile ? { fisheye_coeffs: null } : {}), ...lens }
      // What was typed wins over what the file says.
      if (mount_height_m !== null || !('mount_height_m' in body)) body.mount_height_m = mount_height_m
      if (pitch_deg !== null || !('pitch_deg' in body)) body.pitch_deg = pitch_deg
      await request(url(id.trim()), {
        method: 'PUT',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body),
      })
      onSaved()
    } catch (err) {
      setError(err.message)
      setBusy(false)
    }
    return undefined
  }

  return (
    <form className="camera-form" onSubmit={save} noValidate>
      {!camera && (
        <div className="field">
          <label htmlFor={field('id')}>Device ID</label>
          <input
            id={field('id')}
            type="text"
            value={id}
            onChange={(e) => setId(e.target.value)}
            placeholder="vn-unit-001"
            autoComplete="off"
            maxLength={100}
          />
          <span className="field-hint">Any name. Enter the same one when you upload its clips.</span>
        </div>
      )}
      <div className="field">
        <label htmlFor={field('height')}>Height above the road, in metres</label>
        <input
          id={field('height')}
          type="text"
          inputMode="decimal"
          value={height}
          onChange={(e) => setHeight(e.target.value)}
          placeholder="1.2"
          autoComplete="off"
        />
        <span className="field-hint">From the road to the middle of the lens.</span>
      </div>
      <div className="field">
        <label htmlFor={field('tilt')}>Tilt, in degrees</label>
        <input
          id={field('tilt')}
          type="text"
          inputMode="text"
          value={tilt}
          onChange={(e) => setTilt(e.target.value)}
          placeholder="0"
          autoComplete="off"
        />
        <span className="field-hint">0 is level, 5 looks 5° down, -5 looks 5° up.</span>
      </div>
      <div className="camera-lens">
        <FilePick
          id={field('lens')}
          label="Lens file"
          hint={
            camera?.intrinsics
              ? 'This lens is measured. Choose a file to replace the measurement.'
              : 'JSON made with scripts/profile_from_rig.py after a checkerboard calibration.'
          }
          accept="application/json,.json"
          file={lensFile}
          onFile={(f) => {
            setLensFile(f)
            setForgetLens(false)
            setError(null)
          }}
        />
        {camera?.intrinsics && !lensFile && (
          <label className="check">
            <input type="checkbox" checked={forgetLens} onChange={(e) => setForgetLens(e.target.checked)} />
            Forget the measured lens
          </label>
        )}
      </div>
      {error && (
        <div className="notice notice-error" role="alert">
          <p>{error}</p>
        </div>
      )}
      <div className="camera-actions">
        <PillButton type="submit" className="pill-solid" disabled={busy}>
          {busy ? 'Saving…' : camera ? 'Save changes' : 'Add camera'}
        </PillButton>
        <button type="button" className="text-button" onClick={onCancel}>
          Cancel
        </button>
      </div>
    </form>
  )
}

function Camera({ camera, onChanged }) {
  const [editing, setEditing] = useState(false)
  const [removing, setRemoving] = useState(false)
  const [error, setError] = useState(null)

  async function remove() {
    setError(null)
    try {
      await request(url(camera.device_id), { method: 'DELETE' })
      onChanged()
    } catch (err) {
      setRemoving(false)
      setError(err.message)
    }
  }

  return (
    <li className="camera">
      <div className="camera-head">
        <h2>{camera.device_id}</h2>
        <span className="muted small">
          {camera.investigations ? `Used in ${plural(camera.investigations, 'investigation')}` : 'Not used yet'}
        </span>
      </div>
      {editing ? (
        <CameraForm
          camera={camera}
          onCancel={() => setEditing(false)}
          onSaved={() => {
            setEditing(false)
            onChanged()
          }}
        />
      ) : (
        <>
          <dl className="camera-facts">
            {cameraFacts(camera).map(([name, value]) => (
              <div key={name}>
                <dt>{name}</dt>
                <dd className={value ? undefined : 'muted'}>{value ?? 'Not measured'}</dd>
              </div>
            ))}
          </dl>
          <div className="camera-actions">
            <button type="button" className="text-button" onClick={() => setEditing(true)}>
              Edit
            </button>
            {camera.investigations === 0 &&
              (removing ? (
                <>
                  <span>Remove this camera and its measurements?</span>
                  <button type="button" className="text-button text-button-bad" onClick={remove}>
                    Remove
                  </button>
                  <button type="button" className="text-button" onClick={() => setRemoving(false)}>
                    Keep it
                  </button>
                </>
              ) : (
                <button type="button" className="text-button" onClick={() => setRemoving(true)}>
                  Remove
                </button>
              ))}
          </div>
        </>
      )}
      {error && (
        <div className="notice notice-error" role="alert">
          <p>{error}</p>
        </div>
      )}
    </li>
  )
}

export default function Cameras() {
  const [cameras, setCameras] = useState(null)
  const [error, setError] = useState(null)
  const [adding, setAdding] = useState(false)

  const load = useCallback(() => {
    request('/device-profiles')
      .then((rows) => {
        setCameras(rows)
        setError(null)
      })
      .catch((err) => setError(`Couldn’t load the cameras. ${err.message}`))
  }, [])
  useEffect(load, [load])

  return (
    <section className="section page-top">
      <div className="section-head">
        <h1 className="page-title">Cameras</h1>
        <p>
          The more is known about a camera, the smaller the possible error of every speed and distance. Reports that exist
          already stay as they are; run an investigation again to use new values.
        </p>
      </div>

      <div className="cameras">
        {error && (
          <div className="notice notice-error" role="alert">
            <p>{error}</p>
            <button type="button" className="text-button" onClick={load}>
              Try again
            </button>
          </div>
        )}
        {!error && cameras === null && <p className="muted">Loading cameras…</p>}
        {cameras?.length === 0 && !adding && <p className="muted">No cameras yet. Add one, or enter a device ID when you upload a clip.</p>}
        {cameras?.length > 0 && (
          <ul className="camera-list">
            {cameras.map((c) => (
              <Camera key={c.device_id} camera={c} onChanged={load} />
            ))}
          </ul>
        )}
        {cameras !== null &&
          (adding ? (
            <div className="camera camera-new">
              <h2>New camera</h2>
              <CameraForm
                taken={cameras.map((c) => c.device_id)}
                onCancel={() => setAdding(false)}
                onSaved={() => {
                  setAdding(false)
                  load()
                }}
              />
            </div>
          ) : (
            <PillButton type="button" onClick={() => setAdding(true)}>
              Add a camera
            </PillButton>
          ))}
      </div>
    </section>
  )
}
