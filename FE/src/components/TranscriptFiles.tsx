import { useEffect, useRef, useState } from 'react'
import { formatMeetingDate } from '../data/dates'
import type { Meeting } from '../data/types'
import { Icon } from './Icon'
import { ingestionLabel } from '../data/ingestionApi'

interface Props {
  meetings: Meeting[]
  selectedIds: string[]
  openId: string | null
  threadId: string
  onToggle: (id: string) => void
  onOpen: (meeting: Meeting) => void
  indexingError: string
  retryingMeeting: string | null
  onRetryIndexing: (id: string) => void
  onRefreshIndexing: () => void
}

/** Keep transcript attachments and question inclusion inside their conversation. */
export function TranscriptFiles({
  meetings,
  selectedIds,
  openId,
  threadId,
  onToggle,
  onOpen,
  indexingError,
  retryingMeeting,
  onRetryIndexing,
  onRefreshIndexing,
}: Props) {
  const [expanded, setExpanded] = useState(false)
  const [search, setSearch] = useState('')
  const count = meetings.length
  const previous = useRef({ threadId, count })
  useEffect(() => {
    const uploaded = previous.current.threadId === threadId && count > previous.current.count
    previous.current = { threadId, count }
    setExpanded(count > 0)
    setSearch('')
    if (!uploaded) return
    const frame = requestAnimationFrame(() =>
      document
        .getElementById('transcript-toggle')
        ?.closest('.conversation-scroll')?.scrollTo({ top: 0, behavior: 'instant' }),
    )
    return () => cancelAnimationFrame(frame)
  }, [threadId, count])
  const visible = meetings.filter((meeting) =>
    `${meeting.title} ${meeting.source} ${formatMeetingDate(meeting.date, 'long')}`
      .toLowerCase()
      .includes(search.toLowerCase()),
  )
  return (
    <section className="transcript-files" aria-label="Meeting transcripts">
      <button
        id="transcript-toggle"
        className="attachments-toggle"
        aria-label="Manage transcripts"
        aria-expanded={expanded}
        aria-controls="transcript-attachments"
        onClick={() => setExpanded((value) => !value)}
      >
        <Icon name="file" size={17} />
        <strong>Meeting transcripts</strong>
        <span>{meetings.length}</span>
        <small>{selectedIds.length} included</small>
        <Icon name="chevron" size={15} />
      </button>
      {expanded && (
        <div id="transcript-attachments" className="attachments-body">
          <div className="search-field">
            <Icon name="search" size={16} />
            <input
              aria-label="Search transcripts"
              placeholder="Find a transcript"
              value={search}
              onChange={(event) => setSearch(event.target.value)}
            />
            {search && (
              <button
                className="icon-button small"
                aria-label="Clear transcript search"
                onClick={() => setSearch('')}
              >
                <Icon name="close" size={15} />
              </button>
            )}
          </div>
          <p className="attachments-help">
            Checked transcripts are included in your question. Open a file to inspect its evidence.
          </p>
          {indexingError && <div className="indexing-service-error" role="alert">
            <p>{indexingError}</p>
            <button className="text-button" onClick={onRefreshIndexing}>Refresh indexing status</button>
          </div>}
          <div className="attachment-grid">
            {visible.map((meeting) => (
              <article
                className={`attachment-card ${openId === meeting.id ? 'viewing' : ''}`}
                key={meeting.id}
              >
                <label className="attachment-check">
                  <input
                    type="checkbox"
                    checked={selectedIds.includes(meeting.id)}
                    onChange={() => onToggle(meeting.id)}
                    aria-label={`Include ${meeting.title} in question`}
                  />
                </label>
                <button
                  className="attachment-open"
                  aria-label={`Open ${meeting.title} transcript`}
                  onClick={() => onOpen(meeting)}
                >
                  <span className="attachment-icon">
                    <Icon name="file" size={21} />
                  </span>
                  <span className="attachment-copy">
                    <strong>{meeting.title}</strong>
                    <span>{meeting.source}</span>
                    <small>{meeting.turns.length} turns</small>
                  </span>
                </button>
                <div className={`attachment-state ${meeting.ingestionStatus ?? 'pending'}`}>
                  <span role="status">{ingestionLabel(meeting.ingestionStatus)}</span>
                  {meeting.ingestionStatus === 'failed' && <>
                    <p>{meeting.ingestionError?.message ?? 'Transcript indexing failed. Retry this transcript.'}</p>
                    <button className="text-button" disabled={retryingMeeting !== null} onClick={() => onRetryIndexing(meeting.id)}
                      aria-label={`Retry indexing ${meeting.title}`}>
                      {retryingMeeting === meeting.id ? 'Queuing retry…' : 'Retry indexing'}
                    </button>
                  </>}
                </div>
              </article>
            ))}
          </div>
          {!visible.length && (
            <div className="empty-state compact">
              <h3>No matching transcripts</h3>
              <p>Try a title, date, or file name.</p>
              <button className="text-button" onClick={() => setSearch('')}>
                Clear search
              </button>
            </div>
          )}
        </div>
      )}
    </section>
  )
}
