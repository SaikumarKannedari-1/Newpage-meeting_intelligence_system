import { useEffect, useRef, useState } from 'react'
import { MAX_TRANSCRIPT_BYTES, MAX_TRANSCRIPT_FILES, previewTranscript } from '../data/transcript'
import type { TranscriptUpload } from '../data/conversationsApi'
import type { Turn } from '../data/types'
import { clearUploadDraft, readUploadDraft, saveUploadDraft } from '../data/uploadDrafts'
import { Icon } from './Icon'
import { Modal } from './Modal'

interface Preview extends TranscriptUpload {
  id: string
  turns: Turn[]
}

/** Preview supported transcript formats and save actual files only after confirming metadata. */
export function UploadDialog({
  onClose,
  onImport,
  existingCount,
  existingBytes,
  sessionId,
  existingRequestIds,
}: {
  onClose: () => void
  onImport: (files: TranscriptUpload[]) => Promise<void>
  existingCount: number
  existingBytes: number
  sessionId: string
  existingRequestIds: string[]
}) {
  const input = useRef<HTMLInputElement>(null)
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)
  const [submitting, setSubmitting] = useState(false)
  const [dragging, setDragging] = useState(false)
  const [previews, setPreviews] = useState<Preview[]>([])
  const [restoring, setRestoring] = useState(true)
  const [recovered, setRecovered] = useState(false)
  const newPreviews = previews.filter((item) => !existingRequestIds.includes(item.uploadRequestId))
  const selectedBytes = newPreviews.reduce((sum, item) => sum + item.file.size, 0)

  useEffect(() => {
    let cancelled = false
    readUploadDraft(sessionId)
      .then((saved) => {
        if (cancelled) return
        setPreviews(saved.map((item) => ({ ...item, id: item.uploadRequestId })))
        setRecovered(saved.length > 0)
      })
      .catch((reason) => {
        if (!cancelled)
          setError(reason instanceof Error ? reason.message : 'Upload recovery is unavailable.')
      })
      .finally(() => {
        if (!cancelled) setRestoring(false)
      })
    return () => {
      cancelled = true
    }
  }, [sessionId])

  /** Reject an entire invalid selection and preserve previously reviewed files for correction. */
  async function preview(selection: FileList | null) {
    setDragging(false)
    if (!selection?.length || busy || submitting) return
    setError('')
    const files = Array.from(selection)
    if (existingCount + newPreviews.length + files.length > MAX_TRANSCRIPT_FILES) {
      setError(
        `A conversation allows 10 files. ${existingCount} already attached; choose fewer files.`,
      )
      if (input.current) input.current.value = ''
      return
    }
    if (
      existingBytes + selectedBytes + files.reduce((sum, file) => sum + file.size, 0) >
      MAX_TRANSCRIPT_BYTES
    ) {
      setError(
        'These files exceed the 15 MB total limit for this conversation. Choose a smaller batch.',
      )
      if (input.current) input.current.value = ''
      return
    }
    setBusy(true)
    try {
      const batch: Preview[] = []
      for (const file of files) {
        try {
          const uploadRequestId = crypto.randomUUID()
          batch.push({
            id: uploadRequestId,
            uploadRequestId,
            file,
            title: file.name.replace(/\.(txt|docx|vtt|vdt)$/i, '').replace(/[_-]+/g, ' '),
            date: '',
            turns: await previewTranscript(file),
          })
        } catch (reason) {
          throw new Error(
            `${file.name}: ${reason instanceof Error ? reason.message : 'This file could not be read.'}`,
          )
        }
      }
      setPreviews((current) => [...current, ...batch])
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : 'The selected files could not be read.')
    } finally {
      setBusy(false)
      if (input.current) input.current.value = ''
    }
  }

  /** Upload one atomic batch and preserve its previews if the API rejects extraction or storage. */
  async function confirm() {
    if (!previews.length || busy || submitting || previews.some((item) => !item.title.trim()))
      return
    setError('')
    setSubmitting(true)
    try {
      await saveUploadDraft(sessionId, previews)
      await onImport(
        previews.map(({ file, title, date, uploadRequestId }) => ({
          file,
          title: title.trim(),
          date,
          uploadRequestId,
        })),
      )
      // A failed cleanup leaves safe, idempotent retry details rather than reporting an accepted upload as failed.
      await clearUploadDraft(sessionId).catch(() => undefined)
    } catch (reason) {
      setError(
        reason instanceof Error
          ? reason.message
          : 'The upload failed. Your previews are saved; try again.',
      )
      setSubmitting(false)
    }
  }

  /** Edit one preview's metadata without changing the original selected File object. */
  function update(id: string, values: Partial<Pick<Preview, 'title' | 'date'>>) {
    setPreviews((current) =>
      current.map((item) => (item.id === id ? { ...item, ...values } : item)),
    )
  }

  if (restoring)
    return (
      <Modal title="Upload transcript" onClose={onClose} className="upload-modal">
        <p role="status">Restoring upload selection…</p>
      </Modal>
    )

  return (
    <Modal
      title="Upload transcript"
      onClose={onClose}
      dismissible={!submitting}
      className="upload-modal"
    >
      <p className="muted">
        Attach up to 10 TXT, DOCX, or VTT files, with a maximum of 15 MB total per conversation.
        Preview the extracted turns before uploading.
      </p>
      {recovered && (
        <p className="muted" role="status">
          Recovered your previous selection. Retrying reuses the same upload request IDs.
        </p>
      )}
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
            if (!submitting) setDragging(true)
          }}
          onDragLeave={() => setDragging(false)}
          onDrop={(event) => {
            event.preventDefault()
            void preview(event.dataTransfer.files)
          }}
        >
          <Icon name="upload" size={24} />
          <strong>Drop TXT, DOCX, or VTT transcripts here</strong>
          <span>
            {existingCount + newPreviews.length} / 10 files ·{' '}
            {((existingBytes + selectedBytes) / (1024 * 1024)).toFixed(2)} / 15 MB
          </span>
          <button
            type="button"
            className="secondary-button"
            disabled={
              busy || submitting || existingCount + newPreviews.length >= MAX_TRANSCRIPT_FILES
            }
            onClick={() => input.current?.click()}
          >
            {busy ? 'Reading files…' : previews.length ? 'Add more files' : 'Choose files'}
          </button>
          <input
            ref={input}
            type="file"
            multiple
            accept=".txt,.docx,.vtt,.vdt,text/plain,text/vtt,application/vnd.openxmlformats-officedocument.wordprocessingml.document"
            aria-label="Transcript file"
            className="visually-hidden"
            tabIndex={-1}
            onChange={(event) => void preview(event.target.files)}
          />
        </div>
        <div className="format-example">
          <span>Teams DOCX / VTT exports or UTF-8 TXT</span>
          <code>[09:12] Priya: We agreed to launch on Friday.</code>
          <p>
            TXT: use MM:SS or HH:MM:SS, followed by a speaker label and text. Teams exports are
            parsed automatically. A .vdt file is accepted only if it contains WebVTT captions.
            {' '}TXT transcripts may include section headings such as ## Launch readiness.
          </p>
        </div>
        {error && (
          <p role="alert" className="error-message">
            {error}
          </p>
        )}
        {previews.map((item) => (
          <section
            className="file-upload-preview"
            key={item.id}
            aria-label={`File ${item.file.name}`}
          >
            <div className="upload-file-heading">
              <strong>{item.file.name}</strong>
              <button
                type="button"
                className="icon-button"
                aria-label={`Remove ${item.file.name}`}
                disabled={submitting}
                onClick={() => {
                  setPreviews((current) => current.filter((file) => file.id !== item.id))
                  setError('')
                }}
              >
                <Icon name="close" size={17} />
              </button>
            </div>
            <div className="upload-fields">
              <label>
                {previews.length === 1 ? 'Meeting title' : `Meeting title for ${item.file.name}`}
                <input
                  required
                  maxLength={160}
                  value={item.title}
                  disabled={submitting}
                  onChange={(event) => update(item.id, { title: event.target.value })}
                />
              </label>
              <label>
                {previews.length === 1 ? 'Meeting date' : `Meeting date for ${item.file.name}`}
                <input
                  type="date"
                  value={item.date}
                  disabled={submitting}
                  onChange={(event) => update(item.id, { date: event.target.value })}
                />
              </label>
            </div>
            <section className="upload-preview" aria-label="Transcript preview" tabIndex={0}>
              <div>
                <strong>Preview</strong>
                <span>{item.turns.length} turns parsed</span>
              </div>
              {item.turns.slice(0, 3).map((turn) => (
                <p key={turn.id}>
                  <time>{turn.timestamp}</time>
                  <strong>{turn.speaker}</strong>
                  <span>{turn.text}</span>
                </p>
              ))}
              {item.turns.length > 3 && <small>And {item.turns.length - 3} more turns</small>}
            </section>
          </section>
        ))}
        <div className="upload-disclaimer">
          <Icon name="file" size={16} />
          <p>
            Original files are saved to this conversation. Meeting date is optional. Each transcript
            is indexed after you attach it; once its card shows Ready, you can ask questions about it
            and get answers with citations.
          </p>
        </div>
        <div className="modal-actions">
          <button
            type="button"
            className="secondary-button"
            disabled={submitting}
            onClick={onClose}
          >
            Cancel
          </button>
          <button
            type="submit"
            className="primary-button"
            disabled={!previews.length || busy || submitting}
          >
            {submitting ? 'Uploading & extracting…' : 'Attach transcript'}
          </button>
        </div>
      </form>
    </Modal>
  )
}
