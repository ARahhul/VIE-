import { useEffect, useMemo, useRef, useState } from 'react'
import { clock } from '../format'
import { toTenths, usePlayhead } from './playhead'
import { axisTop, CHARTS, perSecond, valueAt } from './series'

const TICK_STEPS = [1, 2, 5, 10, 15, 30, 60, 120]
const MAX_TICKS = 8

const percent = (t, span) => ((t - span.start_s) / (span.end_s - span.start_s)) * 100

/** Puts overlapping bars in rows of their own. */
function pack(items, span) {
  const shortest = (span.end_s - span.start_s) / 80
  const rows = []
  const placed = items.map((item) => {
    const end = Math.max(item.end_s, item.start_s + shortest)
    let row = rows.findIndex((until) => until <= item.start_s)
    if (row < 0) row = rows.push(0) - 1
    rows[row] = end + shortest / 4
    return { ...item, row, until: end }
  })
  return { placed, rows: rows.length }
}

function BarLane({ label, items, span, playhead, seek }) {
  const { placed, rows } = useMemo(() => pack(items, span), [items, span])
  const now = usePlayhead(playhead, (t) => placed.map((b) => (t >= b.start_s && t <= b.end_s ? 1 : 0)).join(''))
  return (
    <div className="lane lane-bars">
      <span className="lane-label">{label}</span>
      <div className="lane-plot" style={{ height: `${rows * 14 + 10}px` }}>
        {placed.map((b, i) => (
          <button
            key={`${b.start_s}-${b.text}`}
            type="button"
            className={now[i] === '1' ? 'bar bar-now' : 'bar'}
            style={{
              left: `${percent(b.start_s, span)}%`,
              width: `${Math.min(percent(b.until, span), 100) - percent(b.start_s, span)}%`,
              top: `${b.row * 14 + 5}px`,
            }}
            title={`${clock(b.start_s)} ${b.text}`}
            aria-label={`Go to ${clock(b.start_s)}: ${b.text}`}
            onClick={() => seek(b.start_s)}
          />
        ))}
      </div>
    </div>
  )
}

/** Line segments, broken where readings are missing, in a 1000 by 100 drawing that is stretched to fit. */
function trace(points, span, top, gap) {
  const x = (t) => (percent(t, span) * 10).toFixed(1)
  const y = (v) => (100 - (Math.min(v, top) / top) * 96).toFixed(1)
  const runs = []
  points.forEach((p, i) => {
    if (i === 0 || p[0] - points[i - 1][0] > gap) runs.push([])
    runs.at(-1).push(p)
  })
  const line = runs.map((run) => run.map((p, i) => `${i ? 'L' : 'M'}${x(p[0])} ${y(p[1])}`).join('')).join('')
  const area = runs
    .filter((run) => run.length > 1)
    .map((run) => `M${x(run[0][0])} 100${run.map((p) => `L${x(p[0])} ${y(p[1])}`).join('')}L${x(run.at(-1)[0])} 100Z`)
    .join('')
  // A line of no length with round ends is a dot that stays round when the drawing is stretched.
  const dots = points.map((p) => `M${x(p[0])} ${y(p[1])}h0`).join('')
  return { line, area, dots }
}

function ChartLane({ chart, points, span, impact, playhead, children }) {
  const top = useMemo(() => axisTop(points, chart.steps), [points, chart])
  const drawn = useMemo(() => trace(points, span, top, chart.gap), [points, span, top, chart])
  const value = usePlayhead(playhead, (t) => valueAt(chart, points, t))
  const highest = points.reduce((a, b) => (b[1] > a[1] ? b : a))
  const atImpact = impact === null ? null : valueAt(chart, points, impact)
  const said =
    `${chart.label}: highest ${highest[1].toFixed(chart.digits)} ${chart.unit} at ${clock(highest[0])}` +
    (atImpact ? `, ${atImpact} at the accident` : '')
  return (
    <div className="lane lane-chart">
      <span className="lane-label">
        {chart.label}
        <strong>{value ?? 'no reading'}</strong>
      </span>
      <div className="lane-plot" role="img" aria-label={said}>
        <span className="lane-top">{`${top} ${chart.unit}`}</span>
        <svg viewBox="0 0 1000 100" preserveAspectRatio="none" aria-hidden="true">
          <path className="trace-area" d={drawn.area} />
          <path className="trace-line" d={drawn.line} />
          {chart.dots && <path className="trace-dots" d={drawn.dots} />}
        </svg>
        {children}
      </div>
    </div>
  )
}

function TimeLane({ span, fps, playhead, seek, impact }) {
  const input = useRef(null)
  const length = span.end_s - span.start_s
  const last = Math.round(length * fps)

  useEffect(() => {
    const show = (t) => {
      const el = input.current
      if (!el) return
      el.value = Math.round((t - span.start_s) * fps)
      el.setAttribute('aria-valuetext', clock(t))
    }
    show(playhead.get())
    return playhead.subscribe(show)
  }, [playhead, span, fps])

  const step = TICK_STEPS.find((s) => length / s <= MAX_TICKS) ?? 300
  const ticks = []
  for (let t = Math.ceil(span.start_s / step) * step; t <= span.end_s; t += step) ticks.push(t)
  return (
    <div className="lane lane-time">
      <span className="lane-label">Time in the clip</span>
      <div className="lane-plot">
        <input
          ref={input}
          type="range"
          min={0}
          max={last}
          step={1}
          defaultValue={0}
          aria-label="Moment in the clip"
          onChange={(e) => seek(span.start_s + Number(e.target.value) / fps)}
        />
        <div className="ticks" aria-hidden="true">
          {ticks.map((t) => (
            <span key={t} style={{ left: `${percent(t, span)}%` }} data-near={impact !== null && Math.abs(percent(t, span) - percent(impact, span)) < 5}>
              {`${Math.floor(t / 60)}:${String(t % 60).padStart(2, '0')}`}
            </span>
          ))}
        </div>
      </div>
    </div>
  )
}

function Numbers({ series, span }) {
  const rows = useMemo(() => perSecond(series, span), [series, span])
  const charts = CHARTS.filter((c) => series[c.key].length)
  return (
    <details className="numbers">
      <summary>Show the readings as a table</summary>
      <div className="table-wrap" tabIndex={0} role="region" aria-label="Sensor readings per second">
        <table>
          <thead>
            <tr>
              <th scope="col">Time</th>
              {charts.map((c) => (
                <th key={c.key} scope="col" className="num">
                  {c.label}
                  {c.key === 'shake' ? ', highest of the second' : ''} ({c.unit})
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {rows.map((r) => (
              <tr key={r.t}>
                <td>{clock(r.t)}</td>
                {charts.map((c) => (
                  <td key={c.key} className="num">
                    {r[c.key] ?? '–'}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </details>
  )
}

/** Events, driver and sensors under the video, all on the same stretch of time. */
export default function Lanes({ page, playhead, seek }) {
  const { window: span, impact_s: impact, series, video } = page
  const box = useRef(null)
  const line = useRef(null)
  const [hover, setHover] = useState(null)
  const charts = CHARTS.filter((c) => series[c.key].length)

  const events = useMemo(() => page.events.map((e) => ({ start_s: e.start_s, end_s: e.end_s, text: `${e.who}: ${e.what}` })), [page])
  const driver = useMemo(() => (page.driver?.rows ?? []).map((r) => ({ start_s: r.start_s, end_s: r.end_s, text: r.text })), [page])

  useEffect(() => {
    const show = (t) => {
      if (line.current) line.current.style.left = `${percent(t, span)}%`
    }
    show(playhead.get())
    return playhead.subscribe(show)
  }, [playhead, span])

  /** The time under the pointer, or null beside the plots. */
  function timeAt(e) {
    const area = line.current.parentElement.getBoundingClientRect()
    const share = (e.clientX - area.left) / area.width
    return share < 0 || share > 1 ? null : span.start_s + share * (span.end_s - span.start_s)
  }

  const scrubbing = useRef(false)
  const onChart = (e) => e.target.closest('.lane-chart .lane-plot')
  return (
    <>
      <div
        className="lanes"
        ref={box}
        onPointerDown={(e) => {
          if (e.button !== 0 || !onChart(e)) return
          scrubbing.current = true
          e.currentTarget.setPointerCapture(e.pointerId)
          const t = timeAt(e)
          if (t !== null) seek(t)
        }}
        onPointerMove={(e) => {
          const t = scrubbing.current || onChart(e) ? timeAt(e) : null
          setHover(t === null ? null : toTenths(t))
          if (scrubbing.current && t !== null) seek(t)
        }}
        onPointerUp={() => {
          scrubbing.current = false
        }}
        onPointerCancel={() => {
          scrubbing.current = false
          setHover(null)
        }}
        onPointerLeave={() => setHover(null)}
      >
        <TimeLane span={span} fps={video.fps || 15} playhead={playhead} seek={seek} impact={impact} />
        {events.length > 0 && <BarLane label="Events" items={events} span={span} playhead={playhead} seek={seek} />}
        {driver.length > 0 && <BarLane label="Driver" items={driver} span={span} playhead={playhead} seek={seek} />}
        {charts.map((c) => (
          <ChartLane key={c.key} chart={c} points={series[c.key]} span={span} impact={impact} playhead={playhead}>
            {c.key === 'shake' &&
              series.switches.map((s) => (
                <span key={`${s.t}-${s.name}`} className={percent(s.t, span) > 70 ? 'hit hit-left' : 'hit'} style={{ left: `${percent(s.t, span)}%` }}>
                  <span>{s.name} switch hit</span>
                </span>
              ))}
          </ChartLane>
        ))}
        <div className="lanes-lines" aria-hidden="true">
          {impact !== null && (
            <span className={percent(impact, span) > 85 ? 'impact-line impact-line-end' : 'impact-line'} style={{ left: `${percent(impact, span)}%` }}>
              <span>Accident</span>
            </span>
          )}
          <span className="now-line" ref={line} />
          {hover !== null && (
            <span className="hover-line" style={{ left: `${percent(hover, span)}%` }}>
              <span className={percent(hover, span) > 60 ? 'tip tip-left' : 'tip'}>
                <strong>{clock(hover)}</strong>
                {charts.map((c) => (
                  <span key={c.key}>
                    <strong>{valueAt(c, series[c.key], hover) ?? '–'}</strong> {c.label}
                  </span>
                ))}
              </span>
            </span>
          )}
        </div>
      </div>
      {charts.length > 0 ? (
        <Numbers series={series} span={span} />
      ) : (
        <p className="muted small lanes-note">No sensor log came with this clip, so there are no readings of speed, shake or distance to show here.</p>
      )}
    </>
  )
}
