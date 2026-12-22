// Every call to the engine goes through here, so every failure becomes an
// ApiError with a sentence a person can act on. The server sends
// {detail, code, request_id}; proxies and dropped connections send HTML or
// nothing at all, so those get a message picked from the status instead.

export const MAX_VIDEO_BYTES = 500 * 1024 * 1024
export const MAX_SENSOR_LOG_BYTES = 50 * 1024 * 1024
export const VIDEO_EXTENSIONS = ['.mp4', '.mov', '.avi', '.mkv']

export class ApiError extends Error {
  constructor(message, { status = 0, code = 'unknown', requestId = null } = {}) {
    super(message)
    this.name = 'ApiError'
    this.status = status
    this.code = code
    this.requestId = requestId
  }
}

const UNREACHABLE = 'Couldn’t reach the investigation engine. Check that the API is running, then try again.'

function messageForStatus(status) {
  if (status === 0) return UNREACHABLE
  if (status === 413) return 'The file is too large. Clips can be up to 500 MB.'
  if (status === 404) return 'The engine couldn’t find what you asked for.'
  if (status === 408 || status === 504) return 'The engine took too long to answer. Try again.'
  if (status === 502 || status === 503) return UNREACHABLE
  if (status >= 500) return 'The engine hit an internal error. Try again; if it keeps happening, check the server logs.'
  return `The engine rejected the request (HTTP ${status}).`
}

function errorFromBody(status, body) {
  const detail = body && typeof body.detail === 'string' ? body.detail : null
  return new ApiError(detail ?? messageForStatus(status), {
    status,
    code: body?.code ?? (status === 0 ? 'network' : `http_${status}`),
    requestId: body?.request_id ?? null,
  })
}

function parseJson(text) {
  try {
    return text ? JSON.parse(text) : null
  } catch {
    return null
  }
}

export async function request(path, { timeoutMs = 15000, ...init } = {}) {
  const controller = new AbortController()
  const timer = setTimeout(() => controller.abort(), timeoutMs)
  let res
  try {
    res = await fetch(path, { ...init, signal: init.signal ?? controller.signal })
  } catch (err) {
    if (err.name === 'AbortError') {
      throw new ApiError('The engine took too long to answer. Try again.', { code: 'timeout' })
    }
    throw new ApiError(UNREACHABLE, { code: 'network' })
  } finally {
    clearTimeout(timer)
  }
  if (res.status === 204) return null // done, and nothing to say about it
  const body = parseJson(await res.text().catch(() => ''))
  if (!res.ok) throw errorFromBody(res.status, body)
  if (body === null) throw new ApiError('The engine sent a response that couldn’t be read.', { status: res.status, code: 'bad_response' })
  return body
}

function clipProblem(file, name) {
  const ext = file.name.includes('.') ? file.name.slice(file.name.lastIndexOf('.')).toLowerCase() : ''
  if (!VIDEO_EXTENSIONS.includes(ext)) return `The file type of the ${name} isn’t supported. Choose an MP4, MOV, AVI or MKV clip.`
  if (file.size === 0) return `The ${name} is empty.`
  if (file.size > MAX_VIDEO_BYTES) return `The ${name} is ${(file.size / 1024 / 1024).toFixed(0)} MB; the limit is 500 MB.`
  return null
}

/** Check files in the browser so obvious mistakes don't cost a 500 MB upload. */
export function checkFiles(video, sensorLog, driverVideo) {
  if (!video) return 'Choose a video clip to investigate.'
  const problem = clipProblem(video, 'video clip') ?? (driverVideo ? clipProblem(driverVideo, 'driver camera clip') : null)
  if (problem) return problem
  if (sensorLog) {
    if (!sensorLog.name.toLowerCase().endsWith('.json')) return 'The sensor log must be a .json file.'
    if (sensorLog.size === 0) return 'The sensor log is empty.'
    if (sensorLog.size > MAX_SENSOR_LOG_BYTES) return 'The sensor log is larger than 50 MB.'
  }
  return null
}

/**
 * Upload with progress and cancel. fetch() can't report upload progress,
 * and a silent 500 MB upload looks exactly like a hang.
 * Returns { promise, abort }.
 */
export function uploadClip(form, onProgress) {
  const xhr = new XMLHttpRequest()
  const promise = new Promise((resolve, reject) => {
    xhr.open('POST', '/ingest')
    xhr.upload.onprogress = (e) => {
      if (e.lengthComputable) onProgress(e.loaded / e.total)
    }
    xhr.onload = () => {
      const body = parseJson(xhr.responseText)
      if (xhr.status >= 200 && xhr.status < 300 && body) resolve(body)
      else reject(errorFromBody(xhr.status, body))
    }
    xhr.onerror = () => reject(new ApiError(UNREACHABLE, { code: 'network' }))
    xhr.ontimeout = () => reject(new ApiError('The upload timed out. Check your connection and try again.', { code: 'timeout' }))
    xhr.onabort = () => reject(new ApiError('Upload cancelled.', { code: 'cancelled' }))
    xhr.send(form)
  })
  return { promise, abort: () => xhr.abort() }
}
