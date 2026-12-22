// The sensor readings behind the charts. Every series is a list of [time, value], in time order.

/** Index of the reading nearest to t, or -1 when there is none within slack seconds. */
export function nearest(points, t, slack) {
  let lo = 0
  let hi = points.length
  while (lo < hi) {
    const mid = (lo + hi) >> 1
    if (points[mid][0] < t) lo = mid + 1
    else hi = mid
  }
  const best = [lo - 1, lo].filter((i) => points[i]).sort((a, b) => Math.abs(points[a][0] - t) - Math.abs(points[b][0] - t))[0]
  return best !== undefined && Math.abs(points[best][0] - t) <= slack ? best : -1
}

export const CHARTS = [
  { key: 'speed', label: 'Camera car’s speed', unit: 'km/h', digits: 0, slack: 1, gap: 2.5, steps: [10, 20, 40, 60, 80, 100, 120, 160, 200, 300] },
  { key: 'shake', label: 'Shake', unit: 'g', digits: 2, slack: 0.5, gap: 1.5, steps: [0.2, 0.5, 1, 2, 4, 8, 16] },
  { key: 'distance', label: 'Distance ahead', unit: 'm', digits: 2, slack: 0.6, gap: 1.2, steps: [1, 2, 4, 6, 10, 20, 50], dots: true },
]

/** The top of the axis: the first round number above every reading. */
export function axisTop(points, steps) {
  const highest = Math.max(...points.map((p) => p[1]))
  return steps.find((s) => s >= highest) ?? Math.ceil(highest / 100) * 100
}

export function valueAt(chart, points, t) {
  const i = nearest(points, t, chart.slack)
  return i < 0 ? null : `${points[i][1].toFixed(chart.digits)} ${chart.unit}`
}

/** One row per second for the table: what every chart shows, as numbers. */
export function perSecond(series, span) {
  const rows = []
  for (let s = Math.ceil(span.start_s); s <= span.end_s; s += 1) {
    const row = { t: s }
    for (const chart of CHARTS) {
      const points = series[chart.key]
      if (chart.key === 'shake') {
        // The highest of that second: a hit lasts far shorter than one.
        const within = points.filter((p) => p[0] >= s && p[0] < s + 1).map((p) => p[1])
        row.shake = within.length ? Math.max(...within).toFixed(2) : null
      } else {
        const i = nearest(points, s, 0.5)
        row[chart.key] = i < 0 ? null : points[i][1].toFixed(chart.digits)
      }
    }
    if (CHARTS.some((c) => row[c.key] !== null)) rows.push(row)
  }
  return rows
}
