import { useRef, useState } from 'react'
import { previewTranscript } from '../data/transcript'
import type { ImportInput } from '../data/demoAdapter'
import type { Turn } from '../data/types'
import { Icon } from './Icon'
import { Modal } from './Modal'

/** Preview a local transcript, collect meeting metadata, and import only after confirmation. */
export function UploadDialog({
  onClose,
  onImport,
}: {
  onClose: () => void
  onImport: (input: ImportInput) => Promise<void>
}) {
  const input = useRef<HTMLInputElement>(null)
  const version = useRef(0)
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)
  const [dragging, setDragging] = useState(false)
  const [turns, setTurns] = useState<Turn[]>([])
  const [source, setSource] = useState('')
  const [title, setTitle] = useState('')
  const [date, setDate] = useState('')

  /** Clear stale previews before validating a single selected or dropped text file. */
  async function preview(files: FileList | null) {
    setDragging(false)
    if (!files?.length || busy) return
    setTurns([])
    setError('')
    if (files.length !== 1) {
      setError('Choose one transcript at a time. Drop a single .txt file.')
      return
    }
    setBusy(true)
    const request = ++version.current
    try {
      const parsed = await previewTranscript(files[0])
      if (request !== version.current) return
      setTurns(parsed)
      setSource(files[0].name)
      if (!title) setTitle(files[0].name.replace(/\.txt$/i, '').replace(/[_-]+/g, ' '))
    } catch (reason) {
      setError(
        reason instanceof Error
          ? reason.message
          : 'The file could not be read. Save it as UTF-8 plain text and try again.',
      )
    } finally {
      setBusy(false)
      if (input.current) input.current.value = ''
    }
  }

  /** Submit the reviewed transcript with the title and date chosen by the user. */
  async function confirm() {
    if (!turns.length || !title.trim() || !date || busy) return
    setBusy(true)
    setError('')
    try {
      await onImport({ title: title.trim(), date, source, turns })
    } catch {
      setError('The transcript could not be imported. Your preview is saved; try confirming again.')
      setBusy(false)
    }
  }

  return (
    <Modal title="Upload transcript" onClose={onClose} className="upload-modal">
      <p className="muted">
        Preview a speaker-labelled transcript before adding it to your library.
      </p>
      <form
        onSubmit={(event) => {
          event.preventDefault()
          void confirm()
        }}
      >
        <div
          className={`dropzone ${dragging ? 'dragging' : ''}`}
          onDragOver={(event) => {
            event.preventDefault()
            setDragging(true)
          }}
          onDragLeave={() => setDragging(false)}
          onDrop={(event) => {
            event.preventDefault()
            void preview(event.dataTransfer.files)
          }}
        >
          <Icon name="upload" size={24} />
          <strong>{source && turns.length ? source : 'Drop a .txt transcript here'}</strong>
          <span>Plain text, up to 5 MB</span>
          <button
            type="button"
            className="secondary-button"
            disabled={busy}
            onClick={() => input.current?.click()}
          >
            {busy ? 'Reading…' : turns.length ? 'Choose another file' : 'Choose file'}
          </button>
          <input
            ref={input}
            className="visually-hidden"
            type="file"
            tabIndex={-1}
            accept=".txt,text/plain"
            aria-label="Transcript file"
            onChange={(event) => void preview(event.target.files)}
          />
        </div>
        <div className="format-example">
          <span>One turn per line</span>
          <code>[09:12] Priya: We agreed to launch on Friday.</code>
          <p>MM:SS or HH:MM:SS. A speaker label and text are required.</p>
        </div>
        {error && (
          <p role="alert" className="error-message">
            {error}
          </p>
        )}
        <div className="upload-fields">
          <label>
            Meeting title
            <input
              required
              maxLength={160}
              value={title}
              onChange={(event) => setTitle(event.target.value)}
              placeholder="e.g. Pilot review"
            />
          </label>
          <label>
            Meeting date
            <input
              required
              type="date"
              value={date}
              onChange={(event) => setDate(event.target.value)}
            />
          </label>
        </div>
        {turns.length > 0 && (
          <section className="upload-preview" aria-label="Transcript preview" tabIndex={0}>
            <div>
              <strong>Preview</strong>
              <span>{turns.length} turns parsed</span>
            </div>
            {turns.slice(0, 3).map((turn) => (
              <p key={turn.id}>
                <time>{turn.timestamp}</time>
                <strong>{turn.speaker}</strong>
                <span>{turn.text}</span>
              </p>
            ))}
            {turns.length > 3 && <small>And {turns.length - 3} more turns</small>}
          </section>
        )}
        <div className="upload-disclaimer">
          <Icon name="warning" size={16} />
          <p>Preview only. Your file stays in this session and is not indexed for AI search.</p>
        </div>
        <div className="modal-actions">
          <button type="button" className="secondary-button" onClick={onClose}>
            Cancel
          </button>
          <button type="submit" className="primary-button" disabled={!turns.length || busy}>
            {busy ? 'Working…' : 'Add to library'}
          </button>
        </div>
      </form>
    </Modal>
  )
}
