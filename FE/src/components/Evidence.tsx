import { useEffect, useRef, useState } from 'react'
import { formatMeetingDate } from '../data/dates'
import type { EvidenceSource, Meeting } from '../data/types'
import { Icon } from './Icon'
import { MeetingScope } from './MeetingScope'
import { ingestionLabel } from '../data/ingestionApi'

interface Props {
  source: EvidenceSource | null
  loading: boolean
  error: string
  navigation: number
  onRetry: () => void
  meetings: Meeting[]
  selectedIds: string[]
  onChangeMeetings: () => void
}

/** Render surrounding context and keep the cited turn highlighted across context expansion. */
export function Evidence({
  source,
  loading,
  error,
  navigation,
  onRetry,
  meetings,
  selectedIds,
  onChangeMeetings,
}: Props) {
  const [expanded, setExpanded] = useState(false)
  const [limit, setLimit] = useState(120)
  const scroll = useRef<HTMLDivElement>(null)
  const speakerIndexes = new Map(
    [...new Set(source?.meeting.turns.map((turn) => turn.speaker) ?? [])].map((speaker, index) => [
      speaker,
      index,
    ]),
  )
  const selectedIndex = source?.meeting.turns.findIndex((turn) => turn.id === source.turnId) ?? -1
  const visibleTurns = source
    ? expanded || !source.turnId
      ? source.meeting.turns.slice(0, Math.max(limit, selectedIndex + 2))
      : source.meeting.turns.slice(Math.max(0, selectedIndex - 1), selectedIndex + 2)
    : []
  useEffect(() => {
    setExpanded(false)
    setLimit(120)
    if (scroll.current) scroll.current.scrollTop = 0
  }, [source?.meeting.id, source?.turnId, navigation])
  useEffect(() => {
    if (!source?.turnId || loading || error || navigation === 0) return
    const frame = requestAnimationFrame(() => {
      const target = document.getElementById(`turn-${source.turnId}`)
      if (target && scroll.current) {
        const container = scroll.current
        container.scrollTop += target.getBoundingClientRect().top - container.getBoundingClientRect().top - container.clientHeight / 2 + target.clientHeight / 2
      }
      target?.focus({ preventScroll: true })
    })
    return () => cancelAnimationFrame(frame)
  }, [source, loading, error, navigation, expanded])

  return (
    <section className="evidence-content" aria-label="Evidence viewer">
      <div className="evidence-heading">
        <div>
          <Icon name="evidence" size={17} />
          <h2>Evidence</h2>
        </div>
        <span>Original transcript</span>
      </div>
      <MeetingScope meetings={meetings} selectedIds={selectedIds} onLibrary={onChangeMeetings} />
      {loading ? (
        <div className="empty-state" role="status">
          <span className="loading-dot" />
          <p>Opening the cited meeting…</p>
        </div>
      ) : error ? (
        <div className="empty-state evidence-error" role="alert">
          <Icon name="warning" size={25} />
          <h3>Source unavailable</h3>
          <p>{error}</p>
          <button className="secondary-button" onClick={onRetry}>
            Try retrieving again
          </button>
        </div>
      ) : source ? (
        <>
          <div className="evidence-meeting">
            <div className="evidence-meeting-label">
              <Icon name="file" size={14} />
              <span>{formatMeetingDate(source.meeting.date)}</span>
              <span className="preview-tag">{source.meeting.ingestionStatus === 'ready' ? 'Indexed' : 'Transcript preview'}</span>
            </div>
            <h3>{source.meeting.title}</h3>
            <p>{source.meeting.source}</p>
          </div>
          <div className="transcript-toolbar">
            <span>
              {source.turnId && !expanded ? 'Cited passage + context' : 'Full transcript'}
            </span>
            <span>
              {visibleTurns.length} of {source.meeting.turns.length} turns
            </span>
          </div>
          <div
            className="transcript-scroll"
            ref={scroll}
            tabIndex={0}
            role="region"
            aria-label="Transcript turns"
          >
            {visibleTurns.map((turn) => (
              <article
                id={`turn-${turn.id}`}
                key={turn.id}
                tabIndex={-1}
                className={`transcript-turn ${turn.id === source.turnId ? 'highlighted' : ''}`}
                aria-label={`${turn.speaker} at ${turn.timestamp}`}
              >
                <time>{turn.timestamp}</time>
                <div>
                  <div className="turn-speaker">
                    <span
                      className={`speaker-dot speaker-${(speakerIndexes.get(turn.speaker) ?? 0) % 3}`}
                    />
                    <strong>{turn.speaker}</strong>
                    {turn.id === source.turnId && <span className="cited-label">Cited</span>}
                  </div>
                  <p>{turn.text}</p>
                </div>
              </article>
            ))}
            {(expanded || !source.turnId) && visibleTurns.length < source.meeting.turns.length && (
              <button
                className="context-button"
                onClick={() => setLimit((value) => Math.max(value, visibleTurns.length) + 120)}
              >
                Show next {Math.min(120, source.meeting.turns.length - visibleTurns.length)} turns
              </button>
            )}
          </div>
          {source.turnId && (
            <div className="context-control">
              <button className="context-button" onClick={() => setExpanded((value) => !value)}>
                <Icon name="expand" size={14} />
                {expanded
                  ? 'Return to cited context'
                  : `Expand context · ${source.meeting.turns.length} turns`}
              </button>
            </div>
          )}
          <div className="evidence-footer">
            <Icon name="check" size={13} />
            <span>{ingestionLabel(source.meeting.ingestionStatus)}</span>
          </div>
        </>
      ) : (
        <div className="empty-state">
          <Icon name="evidence" size={27} />
          <h3>Your transcript appears here</h3>
          <p>
            Upload a transcript using the + button, then open its file card in the conversation.
          </p>
        </div>
      )}
    </section>
  )
}
