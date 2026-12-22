// Draws the tracked road users over the video. Boxes come as thousandths of
// the picture, one per picture of the video, so they fit at any size.

const COLOURS = { now: '#e3b25f', named: '#35a3c7', other: 'rgba(219, 230, 234, 0.72)' }
const FONT = '500 12px Geist, system-ui, sans-serif'
const LABEL_HEIGHT = 20
// A measured speed is shown for this long before and after its moment.
const SPEED_HOLD_S = 0.6

export const MODES = [
  { key: 'all', label: 'Everyone' },
  { key: 'named', label: 'Named in the report' },
  { key: 'none', label: 'Off' },
]

function speedAt(speeds, t) {
  let best = null
  for (const [at, text] of speeds) {
    const off = Math.abs(at - t)
    if (off <= SPEED_HOLD_S && (!best || off < best.off)) best = { off, text }
    if (at > t + SPEED_HOLD_S) break
  }
  return best?.text ?? null
}

const overlaps = (a, b) => a.x < b.x + b.w && b.x < a.x + a.w && a.y < b.y + b.h && b.y < a.y + a.h

/**
 * frame: the picture on screen, counted from 0. t: its time in this video.
 * current: ids of the road users the events of this moment are about.
 */
export function drawBoxes(ctx, { width, height, frame, t, boxes, mode, current }) {
  ctx.clearRect(0, 0, width, height)
  if (!boxes || mode === 'none') return
  const seen = []
  for (const track of boxes.tracks) {
    const box = track.boxes[frame - track.first]
    if (!box || (mode === 'named' && !track.name)) continue
    const [x0, y0, x1, y1] = box.map((v, i) => (v / boxes.unit) * (i % 2 ? height : width))
    const role = current.has(track.id) ? 'now' : track.name ? 'named' : 'other'
    seen.push({ track, role, x: x0, y: y0, w: x1 - x0, h: y1 - y0 })
  }
  for (const s of seen) {
    ctx.lineWidth = s.role === 'other' ? 1.25 : 2
    ctx.strokeStyle = COLOURS[s.role]
    ctx.strokeRect(s.x, s.y, s.w, s.h)
  }

  // Labels: the ones the report talks about first, then the nearest. One that finds no free place is left out.
  ctx.font = FONT
  ctx.textBaseline = 'middle'
  const rank = { now: 0, named: 1, other: 2 }
  seen.sort((a, b) => rank[a.role] - rank[b.role] || b.w * b.h - a.w * a.h)
  const taken = []
  for (const s of seen) {
    const speed = speedAt(s.track.speeds, t)
    if (s.role === 'other' && !speed) continue
    const text = [s.track.name ?? s.track.kind, speed].filter(Boolean).join(', ')
    const w = ctx.measureText(text).width + 14
    // It starts where its box starts, or ends where its box ends when there is no room to the right.
    const toLeft = s.x - 1 + w > width
    const x = Math.max(0, toLeft ? Math.min(s.x + s.w + 1, width) - w : s.x - 1)
    const place = [s.y - LABEL_HEIGHT, s.y + s.h, s.y]
      .filter((y) => y >= 0 && y + LABEL_HEIGHT <= height)
      .map((y) => ({ x, y, w, h: LABEL_HEIGHT }))
      .find((spot) => !taken.some((other) => overlaps(spot, other)))
    if (!place) continue
    taken.push(place)
    ctx.fillStyle = 'rgba(5, 11, 16, 0.84)'
    ctx.fillRect(place.x, place.y, place.w, place.h)
    ctx.fillStyle = COLOURS[s.role]
    ctx.fillRect(toLeft ? place.x + w - 3 : place.x, place.y, 3, place.h)
    ctx.fillStyle = '#dbe6ea'
    ctx.fillText(text, place.x + (toLeft ? 5 : 8), place.y + LABEL_HEIGHT / 2 + 0.5)
  }
}
