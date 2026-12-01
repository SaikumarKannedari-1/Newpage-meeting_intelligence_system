import { formatMeetingDate } from '../data/seed'
import type { Meeting } from '../data/types'
import { Icon } from './Icon'

interface Props {
  meetings: Meeting[]
  selectedIds: string[]
  openId: string | null
  search: string
  setSearch: (value: string) => void
  onToggle: (id: string) => void
  onOpen: (meeting: Meeting) => void
  onUpload: () => void
  onScenario: (scenario: 'answer' | 'source') => void
  scenario: string
}

/** Distinguish question inclusion from the transcript currently open in evidence. */
export function Library({
  meetings,
  selectedIds,
  openId,
  search,
  setSearch,
  onToggle,
  onOpen,
  onUpload,
  onScenario,
  scenario,
}: Props) {
  const visible = meetings.filter((meeting) =>
    `${meeting.title} ${meeting.source} ${formatMeetingDate(meeting.date, 'long')}`
      .toLowerCase()
      .includes(search.toLowerCase()),
  )
  const dates = [...new Set(visible.map((meeting) => meeting.date))].sort().reverse()
  return (
    <div className="library-content">
      <div className="library-heading">
        <h2>Meeting library</h2>
        <span>{meetings.length}</span>
      </div>
      <button className="upload-button" onClick={onUpload}>
        <Icon name="upload" size={16} />
        Upload transcript
      </button>
      <div className="library-search search-field">
        <Icon name="search" size={16} />
        <input
          aria-label="Search meetings"
          placeholder="Search meetings"
          value={search}
          onChange={(event) => setSearch(event.target.value)}
        />
        {search && (
          <button
            className="icon-button small"
            aria-label="Clear meeting search"
            onClick={() => setSearch('')}
          >
            <Icon name="close" size={14} />
          </button>
        )}
      </div>
      <p className="selection-help">
        <Icon name="check" size={13} />
        Checked meetings are included in questions.
      </p>
      <div className="library-list">
        {!visible.length && (
          <div className="empty-state compact">
            <Icon name="search" size={23} />
            <h3>No matching meetings</h3>
            <p>Try a title, date, or file name.</p>
            <button className="text-button" onClick={() => setSearch('')}>
              Clear search
            </button>
          </div>
        )}
        {dates.map((date) => (
          <section className="date-group" key={date}>
            <h3>{formatMeetingDate(date, 'long')}</h3>
            {visible
              .filter((meeting) => meeting.date === date)
              .map((meeting) => (
                <div
                  className={`meeting-row ${openId === meeting.id ? 'is-open' : ''}`}
                  key={meeting.id}
                >
                  <label className="meeting-checkbox">
                    <input
                      type="checkbox"
                      checked={selectedIds.includes(meeting.id)}
                      onChange={() => onToggle(meeting.id)}
                      aria-label={`Include ${meeting.title} in question`}
                    />
                    <span className="visually-hidden">Include meeting</span>
                  </label>
                  <button
                    className="meeting-open"
                    onClick={() => onOpen(meeting)}
                    aria-label={`Open ${meeting.title} transcript`}
                    aria-pressed={openId === meeting.id}
                  >
                    <span className="meeting-title">{meeting.title}</span>
                    <span className="meeting-source">
                      <Icon name="file" size={12} />
                      {meeting.source}
                    </span>
                    <span className="meeting-tags">
                      <span className={meeting.synthetic ? 'synthetic-tag' : 'preview-tag'}>
                        {meeting.synthetic ? 'Synthetic' : 'Preview only'}
                      </span>
                      {openId === meeting.id && (
                        <span className="open-tag">
                          <span />
                          Viewing
                        </span>
                      )}
                    </span>
                  </button>
                </div>
              ))}
          </section>
        ))}
      </div>
      <div className="library-footer">
        <div className="session-note">
          <span className="local-dot" />
          <span>Local demo workspace</span>
        </div>
        <p>Uploads stay in this session.</p>
        <details className="demo-controls">
          <summary>Demo scenarios</summary>
          <p>Try the recovery states.</p>
          <button onClick={() => onScenario('answer')}>Fail next answer</button>
          <button onClick={() => onScenario('source')}>Make next source unavailable</button>
        </details>
        {scenario && (
          <p className="scenario-note" role="status">
            {scenario}
          </p>
        )}
      </div>
    </div>
  )
}
