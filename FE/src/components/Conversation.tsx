import { useLayoutEffect, useRef } from 'react'
import type { Citation, Meeting, Message } from '../data/types'
import { CitationButton } from './CitationButton'
import { Icon } from './Icon'
import { TranscriptFiles } from './TranscriptFiles'

interface Props {
  threadId: string
  openId: string | null
  onToggleMeeting: (id: string) => void
  onOpenMeeting: (meeting: Meeting) => void
  onUpload: () => void
  indexingError: string
  retryingMeeting: string | null
  onRetryIndexing: (id: string) => void
  onRefreshIndexing: () => void
  meetings: Meeting[]
  selectedIds: string[]
  messages: Message[]
  draft: string
  pending: boolean
  onDraft: (value: string) => void
  onAsk: (question: string) => void
  onCitation: (citation: Citation) => void
  onRetryQuestion: (message: Message) => void
}

/** Present questions, answer claims, and a persistent composer while preserving drawer scroll state. */
export function Conversation({
  threadId,
  openId,
  onToggleMeeting,
  onOpenMeeting,
  onUpload,
  indexingError,
  retryingMeeting,
  onRetryIndexing,
  onRefreshIndexing,
  meetings,
  selectedIds,
  messages,
  draft,
  pending,
  onDraft,
  onAsk,
  onCitation,
  onRetryQuestion,
}: Props) {
  const scroll = useRef<HTMLDivElement>(null)
  const positions = useRef(new Map<string, number>())
  const previousRender = useRef({ threadId, count: messages.length, pending })
  const selected = meetings.filter((meeting) => selectedIds.includes(meeting.id))
  const ready = selected.length > 0 && selected.every((meeting) => meeting.ingestionStatus === 'ready')
  const lastMessage = messages[messages.length - 1]
  useLayoutEffect(() => {
    if (previousRender.current.threadId !== threadId) {
      previousRender.current = { threadId, count: messages.length, pending }
      if (scroll.current) scroll.current.scrollTop = positions.current.get(threadId) ?? 0
      return
    }
    if (
      previousRender.current.count === messages.length &&
      previousRender.current.pending === pending
    )
      return
    previousRender.current = { threadId, count: messages.length, pending }
    if (scroll.current) scroll.current.scrollTop = messages.length ? scroll.current.scrollHeight : 0
  }, [threadId, messages.length, pending])

  return (
    <main className="conversation-pane">
      <div
        className="conversation-scroll"
        ref={scroll}
        onScroll={() => {
          if (scroll.current) positions.current.set(threadId, scroll.current.scrollTop)
        }}
      >
        <div className="conversation-inner">
          <TranscriptFiles
            threadId={threadId}
            meetings={meetings}
            selectedIds={selectedIds}
            openId={openId}
            onToggle={onToggleMeeting}
            onOpen={onOpenMeeting}
            indexingError={indexingError}
            retryingMeeting={retryingMeeting}
            onRetryIndexing={onRetryIndexing}
            onRefreshIndexing={onRefreshIndexing}
          />
          {!messages.length && (
            <div className="conversation-empty">
              <span className="intro-icon">
                <Icon name="message" size={24} />
              </span>
              <h2>What do you need to know?</h2>
              <p>
                Upload a meeting transcript, then ask about decisions, owners and what changed. Supports Teams
                DOCX and VTT exports, plus TXT files.
              </p>
            </div>
          )}
          {messages.length > 0 && <p className="conversation-label">Conversation</p>}
          <div className="messages" role="region" aria-busy={pending} aria-label="Conversation">
            {messages.map((message) => (
              <article className={`message ${message.role}`} key={message.id}>
                <div className="message-identity">
                  <span className={message.role === 'user' ? 'user-avatar' : 'assistant-avatar'}>
                    {message.role === 'user' ? 'Y' : <Icon name="message" size={15} />}
                  </span>
                  <strong>{message.role === 'user' ? 'You' : 'Meeting Intelligence'}</strong>
                  {message.role === 'assistant' && (
                    <span className="answer-label">
                      {message.failed
                        ? "Couldn't answer"
                        : message.answer?.status === 'declined'
                          ? "Can't help with that"
                          : message.answer?.status === 'insufficient_evidence'
                            ? "Couldn't confirm"
                            : 'Meeting answer'}
                    </span>
                  )}
                </div>
                <div className="message-body">
                  {message.role === 'user' ? (
                    <p className="question-text">{message.text}</p>
                  ) : message.failed ? (
                    <div className="request-error" role="alert">
                      <p>{message.text}</p>
                      {message.reference && (
                        <p className="request-reference" title={`Full reference: ${message.reference}`}>
                          Reference {message.reference.slice(0, 8)}
                        </p>
                      )}
                      <button
                        className="text-button"
                        disabled={pending || !ready}
                        onClick={() => onRetryQuestion(message)}
                      >
                        Retry question
                      </button>
                    </div>
                  ) : (
                    <>
                      <div className="answer-claims">
                        {message.answer?.claims.map((claim, index) => (
                          <p
                            className={`answer-claim ${claim.unresolved ? 'unresolved' : ''}`}
                            key={index}
                          >
                            {claim.unresolved && <Icon name="warning" size={14} />}
                            <span>
                              {claim.text}
                              {claim.citations.map((citation) => (
                                <CitationButton
                                  key={`${citation.meetingId}-${citation.revisionId}-${citation.turnId}`}
                                  citation={citation}
                                  meetings={meetings}
                                  onOpen={onCitation}
                                />
                              ))}
                            </span>
                          </p>
                        ))}
                      </div>
                      {message.answer?.omitted ? (
                        <p className="answer-note" role="note">
                          <Icon name="warning" size={13} />
                          <span>
                            {message.answer.omitted} other {message.answer.omitted === 1 ? 'point' : 'points'}{' '}
                            couldn&apos;t be verified against the transcript, so{' '}
                            {message.answer.omitted === 1 ? "it isn't" : "they aren't"} shown. Ask again or
                            narrow the question to check.
                          </span>
                        </p>
                      ) : null}
                      {message.answer?.claims.some((claim) => claim.citations.length > 0) && (
                        <div className="answer-footnote">
                          <Icon name="check" size={13} />
                          <span>Select a citation to verify it against the transcript.</span>
                        </div>
                      )}
                    </>
                  )}
                </div>
              </article>
            ))}
          </div>
          {pending && (
            <div className="answer-loading" role="status">
              <span className="loading-dot" />
              Searching meeting evidence…
            </div>
          )}
          <span className="visually-hidden" role="status">
            {lastMessage?.role === 'assistant'
              ? (lastMessage.answer?.claims.map((claim) => claim.text).join(' ') ??
                lastMessage.text)
              : ''}
          </span>
        </div>
      </div>
      <div className="composer-area">
        {!selected.length && (
          <p className="selection-warning">
            <Icon name="warning" size={14} />
            Select at least one meeting to ask a question.
          </p>
        )}
        {selected.length > 0 && !ready && <p className="selection-warning" role="status">Wait for all selected transcripts to finish indexing. Failed transcripts can be retried above.</p>}
        <form
          className="composer"
          onSubmit={(event) => {
            event.preventDefault()
            if (ready && !pending) onAsk(draft)
          }}
        >
          <label className="visually-hidden" htmlFor="question-input">
            Ask about selected meetings
          </label>
          <textarea
            id="question-input"
            rows={2}
            maxLength={2000}
            placeholder={
              selected.length
                ? 'Ask about the selected meetings…'
                : 'Select a meeting to get started…'
            }
            value={draft}
            onChange={(event) => onDraft(event.target.value)}
            onKeyDown={(event) => {
              if (event.key === 'Enter' && !event.shiftKey && !event.nativeEvent.isComposing) {
                event.preventDefault()
                if (ready && !pending) onAsk(draft)
              }
            }}
          />
          <div className="composer-bottom">
            <div className="composer-tools">
              <button
                type="button"
                className="composer-attach"
                aria-label="Upload transcript"
                title="Upload a TXT, DOCX, or VTT transcript"
                onClick={onUpload}
              >
                <Icon name="plus" size={22} />
              </button>
              <span>
                {selected.length} {selected.length === 1 ? 'transcript' : 'transcripts'} included
              </span>
            </div>
            <span className="keyboard-hint">Enter to send · Shift + Enter for a new line</span>
            <button
              type="submit"
              className="send-button"
              aria-label="Send question"
              disabled={!draft.trim() || pending || !ready}
            >
              <Icon name="arrow" size={19} />
            </button>
          </div>
        </form>
        <p className="composer-note">
          Answers use selected indexed transcripts. Open citations to verify the source.
        </p>
      </div>
    </main>
  )
}
