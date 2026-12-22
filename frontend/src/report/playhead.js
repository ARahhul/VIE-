import { useSyncExternalStore } from 'react'

/**
 * The moment the reader is looking at, in seconds of the uploaded clip.
 * The video, the boxes, the event list and every chart follow this one clock.
 * It lives outside React because it changes with every picture of the video.
 */
export function createPlayhead(start) {
  let now = start
  const listeners = new Set()
  return {
    get: () => now,
    set(t) {
      if (t === now) return
      now = t
      listeners.forEach((fn) => fn(t))
    },
    subscribe(fn) {
      listeners.add(fn)
      return () => listeners.delete(fn)
    },
  }
}

/** Re-renders only when select(t) gives another number or text. */
export function usePlayhead(playhead, select) {
  return useSyncExternalStore(playhead.subscribe, () => select(playhead.get()))
}

export const toTenths = (t) => Math.round(t * 10) / 10
