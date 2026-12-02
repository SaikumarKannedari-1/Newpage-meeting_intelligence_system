import { citationDay } from '../data/dates'
import type { Citation, Meeting } from '../data/types'
import { Icon } from './Icon'

/** Resolve display labels from stable IDs; keep missing sources actionable rather than guessing. */
export function CitationButton({
  citation,
  meetings,
  onOpen,
}: {
  citation: Citation
  meetings: Meeting[]
  onOpen: (citation: Citation) => void
}) {
  const meeting = meetings.find(
    (item) => item.id === citation.meetingId && item.revisionId === citation.revisionId,
  )
  const turn = meeting?.turns.find((item) => item.id === citation.turnId)
  return (
    <button
      className={`citation ${turn ? '' : 'unavailable'}`}
      onClick={() => onOpen(citation)}
      aria-label={
        turn && meeting
          ? `View ${meeting.title}, ${turn.speaker} at ${turn.timestamp}`
          : 'Source unavailable; open details'
      }
    >
      <Icon name={turn ? 'file' : 'warning'} size={11} />
      {meeting && turn ? `${citationDay(meeting.date)} · ${turn.timestamp}` : 'Source unavailable'}
    </button>
  )
}
