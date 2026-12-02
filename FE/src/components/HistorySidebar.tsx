import type { HistoryEntry } from '../data/conversationHistory'
import { Icon } from './Icon'

interface Props {
  entries: HistoryEntry[]
  activeId: string
  search: string
  onSearch: (value: string) => void
  onSelect: (entry: HistoryEntry) => void
  onNew: () => void
  loading: boolean
  error: string
  onRetry: () => void
}

/** Group conversation activity into familiar calendar sections for the local sidebar. */
function dateGroup(value: string): string {
  const day = new Date(value)
  const today = new Date()
  const yesterday = new Date(today)
  yesterday.setDate(today.getDate() - 1)
  if (day.toDateString() === today.toDateString()) return 'Today'
  if (day.toDateString() === yesterday.toDateString()) return 'Yesterday'
  return new Intl.DateTimeFormat('en-US', { month: 'long', year: 'numeric' }).format(day)
}

/** Navigate saved conversations rather than transcript files, with visible loading and recovery states. */
export function HistorySidebar({
  entries,
  activeId,
  search,
  onSearch,
  onSelect,
  onNew,
  loading,
  error,
  onRetry,
}: Props) {
  const visible = [...entries]
    .filter((entry) => entry.title.toLowerCase().includes(search.toLowerCase()))
    .sort((first, second) => second.updatedAt.localeCompare(first.updatedAt))
  const groups = [...new Set(visible.map((entry) => dateGroup(entry.updatedAt)))]
  return (
    <div className="history-content">
      <button className="new-conversation" onClick={onNew}>
        <Icon name="plus" size={18} />
        New conversation
      </button>
      <div className="history-heading">
        <h2>Conversations</h2>
        <span>{entries.length}</span>
      </div>
      <div className="search-field">
        <Icon name="search" size={17} />
        <input
          aria-label="Search conversations"
          placeholder="Search conversations"
          value={search}
          onChange={(event) => onSearch(event.target.value)}
        />
        {search && (
          <button
            className="icon-button small"
            aria-label="Clear conversation search"
            onClick={() => onSearch('')}
          >
            <Icon name="close" size={15} />
          </button>
        )}
      </div>
      <nav className="history-list" aria-label="Conversation history">
        {loading && (
          <p className="history-status" role="status">
            Loading conversations…
          </p>
        )}
        {!loading && !visible.length && (
          <div className="empty-state compact">
            <Icon name="message" size={25} />
            <h3>{search ? 'No matching conversations' : 'Your next conversation starts here'}</h3>
            <p>
              {search
                ? 'Try another title or clear your search.'
                : 'Upload a transcript or ask a question to get started.'}
            </p>
            {search && (
              <button className="text-button" onClick={() => onSearch('')}>
                Clear search
              </button>
            )}
          </div>
        )}
        {groups.map((group) => (
          <section className="history-group" key={group}>
            <h3>{group}</h3>
            {visible
              .filter((entry) => dateGroup(entry.updatedAt) === group)
              .map((entry) => (
                <button
                  className={`history-entry ${entry.id === activeId ? 'active' : ''}`}
                  key={entry.id}
                  aria-current={entry.id === activeId ? 'page' : undefined}
                  onClick={() => onSelect(entry)}
                >
                  <Icon name="message" size={17} />
                  <span>
                    <strong>{entry.title}</strong>
                    <small>
                      {entry.messages.filter((message) => message.role === 'user').length}{' '}
                      {entry.messages.filter((message) => message.role === 'user').length === 1
                        ? 'question'
                        : 'questions'}
                      {entry.messages[0]?.id === 'example-question' ? ' · Sample' : ''}
                    </small>
                  </span>
                </button>
              ))}
          </section>
        ))}
      </nav>
      {error && (
        <div className="history-error" role="alert">
          <p>{error}</p>
          <button className="text-button" onClick={onRetry}>
            Retry history save
          </button>
        </div>
      )}
      <div className="history-footer">
        <span className="local-dot" />
        <div>
          <strong>Saved on this device</strong>
          <p>Conversations, drafts & transcripts</p>
        </div>
      </div>
    </div>
  )
}
