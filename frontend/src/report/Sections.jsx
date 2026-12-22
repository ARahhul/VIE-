import { useMemo, useRef, useState } from 'react'
import { clock } from '../format'

const SURE = { high: 'High confidence', medium: 'Medium confidence', low: 'Low confidence' }

/** Says how sure a statement is. High is the normal case, so it goes unmarked, except in a column of its own. */
export function Sure({ of, column }) {
  if (!of.verified && of.verified !== undefined) {
    return <span className="sure sure-unverified">Not verified{of.note ? `: ${of.note}` : ''}</span>
  }
  if (of.confidence === 'high' && !column) return null
  return (
    <span className={`sure sure-${of.confidence}`}>
      {column ? SURE[of.confidence].split(' ')[0] : SURE[of.confidence]}
      {of.note ? `. ${of.note}` : ''}
    </span>
  )
}

function At({ from, to, show }) {
  if (from === null || from === undefined) return null
  const text = to === null || to === undefined || clock(to) === clock(from) ? clock(from) : `${clock(from)} – ${clock(to)}`
  return (
    <button type="button" className="text-button" onClick={() => show(from)} aria-label={`Show ${text} in the video`}>
      {text}
    </button>
  )
}

export function Summary({ page }) {
  const facts = [...page.case_details.filter(([k]) => k !== 'Incident' && k !== 'Clip'), ...page.at_a_glance]
  return (
    <section className="report-part summary" aria-labelledby="summary-title">
      <div>
        <h2 id="summary-title">Summary</h2>
        <p className="summary-text">{page.summary}</p>
      </div>
      <dl className="facts">
        {facts.map(([k, v]) => (
          <div key={k}>
            <dt>{k}</dt>
            <dd>{v}</dd>
          </div>
        ))}
      </dl>
    </section>
  )
}

export function Factors({ page, show }) {
  if (!page.factors.length) return null
  return (
    <section className="report-part" aria-labelledby="factors-title">
      <h2 id="factors-title">Contributing factors</h2>
      <p className="muted">Conditions around the accident that may matter. They are described, not judged: none of them is said to have caused it.</p>
      <ul className="factors">
        {page.factors.map((f) => (
          <li key={`${f.kind}-${f.what}`}>
            <h3>{f.label}</h3>
            <div>
              <p>{f.what}</p>
              <p className="muted small">
                {f.source}
                <At from={f.start_s} to={f.end_s} show={show} />
              </p>
              <Sure of={f} />
            </div>
          </li>
        ))}
      </ul>
    </section>
  )
}

export function Speeds({ page, show }) {
  const rows = page.speeds
  if (!rows.length) return null
  const relative = rows.some((r) => r.relative)
  return (
    <section className="report-part" aria-labelledby="speeds-title">
      <h2 id="speeds-title">Road users and speeds</h2>
      <p className="muted">
        In km/h. The ± is the possible error.
        {relative && ' “Against the camera car” means how fast it moved relative to it, not over the road.'}
      </p>
      <div className="table-wrap" tabIndex={0} role="region" aria-label="Speeds">
        <table className="speeds">
          <thead>
            <tr>
              <th scope="col">Road user</th>
              <th scope="col">Direction</th>
              <th scope="col" className="num">
                Typical
              </th>
              <th scope="col" className="num">
                At the accident
              </th>
              <th scope="col">Measured by</th>
              <th scope="col">Confidence</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((r) => (
              <tr key={r.track_id ?? 'camera car'}>
                <th scope="row">
                  {r.label}
                  {r.detail && <span className="muted cell-sub">{r.detail}</span>}
                </th>
                <td className={r.direction || r.seen ? 'speeds-direction' : 'speeds-direction speeds-none'}>
                  {r.direction ?? '–'}
                  {r.seen && <span className="muted cell-sub">in view {r.seen}</span>}
                </td>
                <td className="num" data-label="Typical, km/h">
                  {r.typical}
                  {r.relative && <span className="muted cell-sub">against the camera car</span>}
                </td>
                <td className="num" data-label="At the accident">
                  {r.at_event}
                </td>
                <td className="speeds-source">{r.source}</td>
                <td className="speeds-sure">
                  <Sure of={r} column />
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {page.speeds_left_out > 0 && (
        <p className="muted small">
          {page.speeds_left_out} more road {page.speeds_left_out === 1 ? 'user was' : 'users were'} seen near the accident too briefly to list.
        </p>
      )}
      {page.distances.length > 0 && (
        <>
          <h3 className="sub-head">Distance ahead</h3>
          <dl className="distances">
            {page.distances.map((d) => (
              <div key={d.moment}>
                <dt>{d.moment}</dt>
                <dd>{d.distance}</dd>
              </div>
            ))}
          </dl>
          <p className="muted small">
            {page.distance_note} Measured by the rig’s two cameras, to whatever fills the centre of the view.
            {page.impact_s !== null && (
              <>
                {' '}
                <button type="button" className="text-button" onClick={() => show(page.impact_s)}>
                  Show the accident in the video
                </button>
              </>
            )}
          </p>
        </>
      )}
    </section>
  )
}

export function DriverPart({ page, show }) {
  if (!page.driver) return null
  return (
    <section className="report-part" aria-labelledby="driver-title">
      <h2 id="driver-title">Driver camera</h2>
      <p className="muted">Observations only. They say nothing about why the accident happened.</p>
      {page.driver.note && <p>{page.driver.note}</p>}
      {page.driver.rows.length > 0 && (
        <ul className="driver-rows">
          {page.driver.rows.map((r) => (
            <li key={r.start_s}>
              <At from={r.start_s} to={r.end_s} show={show} />
              <span>
                {r.text}
                <Sure of={r} />
              </span>
            </li>
          ))}
        </ul>
      )}
    </section>
  )
}

export function Stills({ incidentId, page, show }) {
  const [open, setOpen] = useState(0)
  const dialog = useRef(null)
  if (!page.frames.length) return null
  const src = (i) => `/incidents/${incidentId}/stills/${i}?v=${page.version}`
  const current = page.frames[open]
  const go = (by) => setOpen((i) => (i + by + page.frames.length) % page.frames.length)
  return (
    <section className="report-part" aria-labelledby="stills-title">
      <h2 id="stills-title">Frames around the accident</h2>
      <p className="muted">The pictures printed in the PDF. A speed is written in only where two measurements agree.</p>
      <ul className="stills">
        {page.frames.map((f, i) => (
          <li key={f.t}>
            <button
              type="button"
              onClick={() => {
                setOpen(i)
                dialog.current.showModal()
              }}
            >
              <img src={src(i)} alt={`Video picture, ${f.label.toLowerCase()}`} loading="lazy" style={{ aspectRatio: f.aspect }} />
              <span>
                {f.label} <span className="muted">{clock(f.t)}</span>
              </span>
            </button>
          </li>
        ))}
      </ul>
      <dialog
        ref={dialog}
        className="viewer"
        aria-label={current.label}
        onClick={(e) => e.target === dialog.current && dialog.current.close()}
        onKeyDown={(e) => {
          if (e.key === 'ArrowRight') go(1)
          if (e.key === 'ArrowLeft') go(-1)
        }}
      >
        <img src={src(open)} alt={`Video picture, ${current.label.toLowerCase()}`} />
        <div className="viewer-bar">
          <p>
            {current.label} <span className="muted">{clock(current.t)}</span>
          </p>
          <button type="button" className="text-button" onClick={() => go(-1)}>
            Previous
          </button>
          <button type="button" className="text-button" onClick={() => go(1)}>
            Next
          </button>
          <button
            type="button"
            className="text-button"
            onClick={() => {
              dialog.current.close()
              show(current.t)
            }}
          >
            Show in the video
          </button>
          <button type="button" className="text-button" onClick={() => dialog.current.close()}>
            Close
          </button>
        </div>
      </dialog>
    </section>
  )
}

export function Confidence({ page }) {
  const counts = useMemo(() => {
    const c = { high: 0, medium: 0, low: 0, unverified: 0 }
    for (const e of page.confidence) c[e.verified ? e.confidence : 'unverified'] += 1
    return c
  }, [page])
  if (!page.confidence.length) return null
  const said = [
    ['high', 'high'],
    ['medium', 'medium'],
    ['low', 'low'],
    ['unverified', 'not verified'],
  ]
  return (
    <section className="report-part" aria-labelledby="confidence-title">
      <h2 id="confidence-title">How sure each statement is</h2>
      <ul className="counts">
        {said
          .filter(([k]) => counts[k])
          .map(([k, label]) => (
            <li key={k} className={`sure-${k}`}>
              <strong>{counts[k]}</strong> {label}
            </li>
          ))}
      </ul>
      <details className="numbers">
        <summary>Show all {page.confidence.length} statements with their source</summary>
        <div className="table-wrap" tabIndex={0} role="region" aria-label="Statements and their confidence">
          <table className="statements">
            <thead>
              <tr>
                <th scope="col">Statement</th>
                <th scope="col">Confidence</th>
                <th scope="col">Comes from</th>
              </tr>
            </thead>
            <tbody>
              {page.confidence.map((e) => (
                <tr key={e.statement}>
                  <td>{e.statement}</td>
                  <td>
                    <Sure of={e} column />
                  </td>
                  <td>{e.source}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </details>
    </section>
  )
}

export function Limits({ page }) {
  return (
    <section className="report-part" aria-labelledby="limits-title">
      <h2 id="limits-title">Method and limitations</h2>
      <ul className="limits">
        {page.limitations.map((l) => (
          <li key={l}>{l}</li>
        ))}
      </ul>
      <p className="muted">{page.disclaimer}</p>
    </section>
  )
}
