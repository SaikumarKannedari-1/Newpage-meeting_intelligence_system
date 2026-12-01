import type { Meeting } from '../data/types'

interface Props {
  meetings: Meeting[]
  selectedIds: string[]
  onLibrary: () => void
}

/** Show the included meetings beneath Evidence, independently of the transcript being viewed. */
export function MeetingScope({ meetings, selectedIds, onLibrary }: Props) {
  const selected = meetings.filter((meeting) => selectedIds.includes(meeting.id))
  return (
    <section className="evidence-scope" aria-label="Question scope">
      <div className="question-scope">
        <span>Included in this question</span>
        <strong>
          {selected.length} {selected.length === 1 ? 'meeting' : 'meetings'}
        </strong>
        <button className="mobile-only text-button" onClick={onLibrary}>
          Change
        </button>
      </div>
      <div className="scope-chips" tabIndex={0} role="group" aria-label="Selected meetings">
        {selected.length ? (
          selected.map((meeting) => (
            <span
              key={meeting.id}
              className={meeting.searchStatus === 'preview' ? 'scope-chip preview' : 'scope-chip'}
            >
              <span className="scope-dot" />
              {meeting.title}
              {meeting.searchStatus === 'preview' && <small>Preview only</small>}
            </span>
          ))
        ) : (
          <span className="no-selection">
            No meetings selected. Choose a meeting to ask a question.
          </span>
        )}
      </div>
    </section>
  )
}
