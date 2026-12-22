import { useState } from 'react'
import { fileSize } from './format'

/** A place to drop or choose one file. onFile gets the file, or null when it is taken out again. */
export default function FilePick({ id, label, hint, accept, file, onFile, large }) {
  const [over, setOver] = useState(false)
  return (
    <div className="pick">
      <label
        htmlFor={id}
        className={`drop${large ? ' drop-large' : ''}${over ? ' drop-over' : ''}${file ? ' drop-filled' : ''}`}
        onDragOver={(e) => {
          e.preventDefault()
          setOver(true)
        }}
        onDragLeave={() => setOver(false)}
        onDrop={(e) => {
          e.preventDefault()
          setOver(false)
          const f = e.dataTransfer.files?.[0]
          if (f) onFile(f)
        }}
      >
        <input
          id={id}
          type="file"
          accept={accept}
          className="visually-hidden"
          onClick={(e) => {
            e.currentTarget.value = '' // so that the same file can be chosen again after it was removed
          }}
          onChange={(e) => e.target.files?.[0] && onFile(e.target.files[0])}
        />
        <span className="drop-label">{label}</span>
        <span className="drop-name">{file ? file.name : hint}</span>
        {file && <span className="drop-size">{fileSize(file.size)}</span>}
      </label>
      {file && (
        <button type="button" className="text-button pick-remove" onClick={() => onFile(null)} aria-label={`Remove ${file.name}`}>
          Remove
        </button>
      )}
    </div>
  )
}
