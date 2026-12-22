// What the site knows about a camera (its device profile), in words and from files.

const MAX_LENS_FILE_BYTES = 200 * 1024

const degrees = (v) => `${Math.abs(v)}° ${v < 0 ? 'up' : 'down'}`

/** The facts of a camera profile, as [name, value] with null for what nobody entered yet. */
export function cameraFacts(c) {
  const size = c.intrinsics?.width ? ` at ${c.intrinsics.width} × ${c.intrinsics.height}` : ''
  return [
    ['Lens', c.intrinsics ? `Measured${size}` : null],
    ['Height above the road', c.mount_height_m === null ? null : `${c.mount_height_m} m`],
    ['Tilt', c.pitch_deg === null ? null : c.pitch_deg === 0 ? 'Level' : degrees(c.pitch_deg)],
  ]
}

/** The same in one sentence, for the upload form. */
export function describeCamera(c) {
  const known = [
    c.intrinsics && 'measured lens',
    c.mount_height_m !== null && `${c.mount_height_m} m above the road`,
    c.pitch_deg && `tilted ${degrees(c.pitch_deg)}`,
  ].filter(Boolean)
  return known.length ? `Known camera: ${known.join(', ')}.` : 'Known camera, but nothing has been measured on it yet.'
}

/**
 * Reads a lens file: the JSON that scripts/profile_from_rig.py writes.
 * Returns the profile fields in it. Throws an Error with a sentence to show.
 */
export async function readLensFile(file) {
  const problem = 'This isn’t a lens file. Make one with scripts/profile_from_rig.py (the README says how).'
  if (file.size > MAX_LENS_FILE_BYTES) throw new Error(problem)
  let data
  try {
    data = JSON.parse(await file.text())
  } catch {
    throw new Error(problem)
  }
  if (!data?.intrinsics?.K) throw new Error(problem)
  return Object.fromEntries(
    ['intrinsics', 'fisheye_coeffs', 'mount_height_m', 'pitch_deg'].filter((k) => data[k] !== undefined).map((k) => [k, data[k]]),
  )
}
