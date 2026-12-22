import { useEffect, useMemo, useRef } from 'react'
import { clock, sentence } from '../format'
import { Sure } from './Sections'
import { usePlayhead } from './playhead'

/** The accident itself as an entry between the events, so the list reads in order. */
function withImpact(events, impact) {
  if (impact === null) return events
  const at = events.findIndex((e) => e.start_s > impact)
  const entry = { impact: true, start_s: impact, end_s: impact + 0.5 }
  return at < 0 ? [...events, entry] : [...events.slice(0, at), entry, ...events.slice(at)]
}

export default function EventList({ page, playhead, pick, playing }) {
  const items = useMemo(() => withImpact(page.events, page.impact_s), [page])
  const list = useRef(null)
  const now = usePlayhead(playhead, (t) => items.map((e) => (t >= e.start_s && t <= e.end_s ? 1 : 0)).join(''))
  const newest = now.lastIndexOf('1')

  // While the video plays, the list keeps up with it. Only the list scrolls, never the page.
  useEffect(() => {
    const box = list.current
    const entry = box?.children[newest]
    if (!playing || !entry || box.scrollHeight <= box.clientHeight) return
    box.scrollTo({ top: entry.offsetTop - box.clientHeight / 3, behavior: 'smooth' })
  }, [newest, playing])

  return (
    <div className="events">
      <h2>Sequence of events</h2>
      {page.events.length === 0 ? (
        <p className="muted small">This report has no written account of the event. The video, the boxes and the measurements are complete.</p>
      ) : (
        <p className="muted small">Pick one to see it in the video.</p>
      )}
      <ol ref={list}>
        {items.map((e, i) => (
          <li key={`${e.start_s}-${e.who ?? 'accident'}-${e.what ?? ''}`} className={now[i] === '1' ? 'event event-now' : 'event'}>
            <button type="button" onClick={() => pick(e.start_s)} aria-current={now[i] === '1' ? 'true' : undefined}>
              <time>{clock(e.start_s)}</time>
              {e.impact ? (
                <span className="event-impact">The accident</span>
              ) : (
                <span>
                  <strong>{e.who}</strong> {e.what}
                  {(e.where || e.how) && <span className="event-more">{[e.where, e.how].filter(Boolean).map(sentence).join(' ')}</span>}
                  <Sure of={e} />
                </span>
              )}
            </button>
          </li>
        ))}
      </ol>
    </div>
  )
}
