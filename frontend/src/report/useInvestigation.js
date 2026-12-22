import { useCallback, useEffect, useRef, useState } from 'react'
import { ApiError, request } from '../api'

const POLL_MS = 1500
const MAX_POLL_MS = 15000
// After this many failed polls in a row, tell the person the connection dropped.
const LOST_AFTER = 3

export const isActive = (job) => job?.status === 'queued' || job?.status === 'running'

/**
 * One investigation and, once there is one, its report. Asks again while the
 * investigation runs, so the page fills itself in when it is done.
 */
export function useInvestigation(id) {
  const [found, setFound] = useState(null)
  const [report, setReport] = useState(null) // { job, page, boxes }
  const [error, setError] = useState(null)
  const [lost, setLost] = useState(false)
  const [round, setRound] = useState(0)
  const loadedFor = useRef(null)

  useEffect(() => {
    let stopped = false
    let timer = null
    let failures = 0

    async function loadReport(job) {
      const [page, boxes] = await Promise.all([
        request(`/incidents/${id}/page`, { timeoutMs: 120000 }),
        request(`/incidents/${id}/boxes`, { timeoutMs: 120000 }).catch(() => null), // the video works without them
      ])
      if (stopped) return
      loadedFor.current = job
      setReport({ job, page, boxes })
    }

    async function ask() {
      try {
        const body = await request(`/incidents/${id}`)
        if (stopped) return
        failures = 0
        setLost(false)
        setFound(body)
        const active = isActive(body.job)
        // While it runs again, the report on screen stays the one from before.
        if (body.report_available && (active ? loadedFor.current === null : loadedFor.current !== body.job?.id)) {
          await loadReport(active ? 'before' : body.job?.id)
        }
        if (!stopped && active) timer = setTimeout(ask, POLL_MS)
      } catch (err) {
        if (stopped) return
        if (err instanceof ApiError && err.status >= 400 && err.status < 500) {
          setError(err.message) // it is gone, or its files are: asking again won't help
          return
        }
        failures += 1
        if (failures >= LOST_AFTER) setLost(true)
        timer = setTimeout(ask, Math.min(POLL_MS * 2 ** failures, MAX_POLL_MS))
      }
    }

    ask()
    return () => {
      stopped = true
      clearTimeout(timer)
    }
  }, [id, round])

  const runAgain = useCallback(async () => {
    const job = await request(`/incidents/${id}/rerun`, { method: 'POST' })
    setError(null)
    setFound((f) => ({ ...f, job, can_run_again: false }))
    setRound((r) => r + 1)
  }, [id])

  return { found, report, error, lost, runAgain }
}
