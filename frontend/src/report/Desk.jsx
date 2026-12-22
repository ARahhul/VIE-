import { useCallback, useEffect, useImperativeHandle, useMemo, useRef, useState } from 'react'
import { clock } from '../format'
import { drawBoxes, MODES } from './boxes'
import EventList from './EventList'
import Lanes from './Lanes'
import { createPlayhead, toTenths, usePlayhead } from './playhead'

const RATES = [0.25, 0.5, 1]
// The video opens this long before the accident: what matters is on screen after the first press of Play.
const LEAD_S = 5
// How far the driver camera may drift from the road camera before it is set right.
const DRIFT_S = 0.15

function Icon({ path }) {
  return (
    <svg viewBox="0 0 16 16" width="16" height="16" aria-hidden="true">
      <path d={path} fill="currentColor" />
    </svg>
  )
}

const PLAY = 'M4 2.5v11l9-5.5z'
const PAUSE = 'M4 2.5h3v11H4zM9 2.5h3v11H9z'
const BACK = 'M11 3v10L5 8zM3 3h1.6v10H3z'
const FORWARD = 'M5 3v10l6-5zM11.4 3H13v10h-1.6z'

function Choice({ label, options, value, onChange }) {
  return (
    <fieldset className="choice">
      <legend>{label}</legend>
      {options.map((o) => (
        <button key={o.key} type="button" aria-pressed={o.key === value} onClick={() => onChange(o.key)}>
          {o.label}
        </button>
      ))}
    </fieldset>
  )
}

function Readout({ playhead, impact }) {
  const t = usePlayhead(playhead, toTenths)
  const off = impact === null ? null : toTenths(t - impact)
  const relation = off === null ? null : off === 0 ? 'the accident' : `${Math.abs(off).toFixed(1)} s ${off < 0 ? 'before' : 'after'} the accident`
  return (
    <p className="readout">
      <strong>{clock(t)}</strong>
      {relation && <span>{relation}</span>}
    </p>
  )
}

/** Why the video didn't load, in the server's words. */
async function videoProblem(url) {
  try {
    const res = await fetch(url, { headers: { Range: 'bytes=0-0' } })
    if (res.ok) return 'This browser can’t play the video.'
    return (await res.json()).detail
  } catch {
    return 'The video couldn’t be loaded. Check that the engine is running, then reload the page.'
  }
}

/** The video with its boxes, the events beside it, and everything measured below, on one clock. */
export default function Desk({ incidentId, page, boxes, ref }) {
  const { window: span, impact_s: impact, video } = page
  const fps = video.fps || 15
  const [playhead] = useState(() => createPlayhead(Math.max(span.start_s, (impact ?? span.start_s) - LEAD_S)))
  const [mode, setMode] = useState('all')
  const [rate, setRate] = useState(1)
  const [playing, setPlaying] = useState(false)
  const [state, setState] = useState('loading') // loading | ready | failed
  const [problem, setProblem] = useState(null)
  const [driverFailed, setDriverFailed] = useState(false)
  const main = useRef(null)
  const driver = useRef(null)
  const canvas = useRef(null)
  const root = useRef(null)
  const { version } = page

  // What the picture on screen needs to be drawn again when a setting changes.
  const shown = useRef({ frame: Math.round((playhead.get() - span.start_s) * fps) })
  const eventsWithTrack = useMemo(() => page.events.filter((e) => e.track_id !== null), [page])

  const redraw = useCallback(() => {
    const el = canvas.current
    if (!el || !el.width) return
    const ratio = window.devicePixelRatio || 1
    const ctx = el.getContext('2d')
    ctx.setTransform(ratio, 0, 0, ratio, 0, 0)
    const { frame } = shown.current
    const t = frame / fps
    const current = new Set(
      eventsWithTrack.filter((e) => t + span.start_s >= e.start_s && t + span.start_s <= e.end_s).map((e) => e.track_id),
    )
    drawBoxes(ctx, { width: el.width / ratio, height: el.height / ratio, frame, t, boxes, mode, current })
  }, [boxes, mode, eventsWithTrack, fps, span])

  useEffect(redraw, [redraw])

  useEffect(() => {
    const el = canvas.current
    const fit = () => {
      const ratio = window.devicePixelRatio || 1
      el.width = Math.round(el.clientWidth * ratio)
      el.height = Math.round(el.clientHeight * ratio)
      redraw()
    }
    fit()
    const watcher = new ResizeObserver(fit)
    watcher.observe(el)
    return () => watcher.disconnect()
  }, [redraw])

  // Every picture that reaches the screen moves the clock and gets its boxes.
  useEffect(() => {
    const v = main.current
    let handle = null
    const show = (mediaTime) => {
      shown.current.frame = Math.round(mediaTime * fps)
      // While the reader drags, the clock is ahead of the pictures: don't pull it back.
      if (!v.seeking) playhead.set(span.start_s + mediaTime)
      redraw()
    }
    if ('requestVideoFrameCallback' in v) {
      const next = (_, meta) => {
        show(meta.mediaTime)
        handle = v.requestVideoFrameCallback(next)
      }
      handle = v.requestVideoFrameCallback(next)
      return () => v.cancelVideoFrameCallback(handle)
    }
    const tick = () => {
      // Rounded down: currentTime runs on between two pictures.
      show(Math.floor(v.currentTime * fps + 0.01) / fps)
      if (!v.paused) handle = requestAnimationFrame(tick)
    }
    v.addEventListener('play', tick)
    v.addEventListener('seeked', tick)
    return () => {
      cancelAnimationFrame(handle)
      v.removeEventListener('play', tick)
      v.removeEventListener('seeked', tick)
    }
  }, [playhead, redraw, fps, span])

  // The driver camera starts at the same moment as the road camera and follows it.
  useEffect(() => {
    const a = main.current
    const b = driver.current
    if (!b) return undefined
    const follow = () => {
      if (Math.abs(b.currentTime - a.currentTime) > DRIFT_S) b.currentTime = a.currentTime
    }
    const on = {
      play: () => {
        follow()
        b.play().catch(() => {})
      },
      pause: () => {
        b.pause()
        b.currentTime = a.currentTime
      },
      seeking: () => {
        b.currentTime = a.currentTime
      },
      ratechange: () => {
        b.playbackRate = a.playbackRate
      },
      timeupdate: follow,
    }
    for (const [name, fn] of Object.entries(on)) a.addEventListener(name, fn)
    return () => {
      for (const [name, fn] of Object.entries(on)) a.removeEventListener(name, fn)
    }
  }, [driverFailed])

  const seek = useCallback(
    (t) => {
      const to = Math.min(Math.max(t, span.start_s), span.end_s)
      playhead.set(to)
      const v = main.current
      // The middle of the picture, so that rounding never lands on the one before it.
      if (v.readyState > 0) v.currentTime = Math.min(to - span.start_s + 0.3 / fps, v.duration)
    },
    [playhead, span, fps],
  )

  const step = (pictures) => {
    main.current.pause()
    seek(span.start_s + (Math.round((playhead.get() - span.start_s) * fps) + pictures) / fps)
  }

  const toggle = () => {
    const v = main.current
    if (v.paused) v.play().catch(() => {})
    else v.pause()
  }

  // Links further down the page ("show in the video") land here.
  useImperativeHandle(ref, () => ({
    show(t) {
      main.current.pause()
      seek(t)
      root.current.scrollIntoView()
    },
  }))

  // On a phone the events are listed under the charts: bring the video back into view.
  const pick = (t) => {
    seek(t)
    if (main.current.getBoundingClientRect().bottom < 160) root.current.scrollIntoView()
  }

  const hasDriver = Boolean(page.driver) && !driverFailed
  return (
    <section className="desk" aria-label="Video and measurements" ref={root}>
      <div className="desk-screen">
        <div className="screen" style={{ '--ratio': video.width && video.height ? video.width / video.height : 16 / 9 }}>
          <video
            ref={main}
            src={`/incidents/${incidentId}/video?v=${version}`}
            muted
            playsInline
            preload="auto"
            onClick={toggle}
            onLoadedMetadata={(e) => {
              setState('ready')
              e.currentTarget.playbackRate = rate
              seek(playhead.get())
            }}
            onPlay={() => setPlaying(true)}
            onPause={() => setPlaying(false)}
            onEnded={() => setPlaying(false)}
            onError={() => {
              setState('failed')
              videoProblem(`/incidents/${incidentId}/video?v=${version}`).then(setProblem)
            }}
          />
          <canvas ref={canvas} aria-hidden="true" hidden={state !== 'ready'} />
          {state === 'loading' && <p className="screen-note">Getting the video ready…</p>}
          {state === 'failed' && (
            <p className="screen-note" role="alert">
              {problem ?? 'The video can’t be shown.'} The pictures and measurements below still work.
            </p>
          )}
        </div>
      </div>

      <div className="desk-bar">
        <div className="transport">
          <button type="button" className="round" onClick={toggle} disabled={state !== 'ready'} aria-label={playing ? 'Pause' : 'Play'}>
            <Icon path={playing ? PAUSE : PLAY} />
          </button>
          <button type="button" className="flat" onClick={() => step(-1)} disabled={state !== 'ready'} aria-label="One picture back">
            <Icon path={BACK} />
          </button>
          <button type="button" className="flat" onClick={() => step(1)} disabled={state !== 'ready'} aria-label="One picture forward">
            <Icon path={FORWARD} />
          </button>
        </div>
        <Readout playhead={playhead} impact={impact} />
        <Choice
          label="Speed"
          options={RATES.map((r) => ({ key: r, label: `${r}×` }))}
          value={rate}
          onChange={(r) => {
            setRate(r)
            main.current.playbackRate = r
          }}
        />
        {boxes?.tracks.length > 0 && <Choice label="Boxes" options={MODES} value={mode} onChange={setMode} />}
      </div>

      <div className="desk-side">
        {hasDriver && (
          <figure className="driver-view">
            <video
              ref={driver}
              src={`/incidents/${incidentId}/driver-video?v=${version}`}
              muted
              playsInline
              preload="auto"
              onLoadedMetadata={(e) => {
                e.currentTarget.currentTime = main.current.currentTime
              }}
              onError={() => setDriverFailed(true)}
            />
            <figcaption>Driver camera, same moment</figcaption>
          </figure>
        )}
        <EventList page={page} playhead={playhead} pick={pick} playing={playing} />
      </div>

      <div className="desk-lanes">
        <Lanes page={page} playhead={playhead} seek={seek} />
      </div>
    </section>
  )
}
