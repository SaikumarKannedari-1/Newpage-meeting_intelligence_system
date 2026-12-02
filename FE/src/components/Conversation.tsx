import { useLayoutEffect, useRef } from 'react'
import { supportedQuestions } from '../data/seed'
import type { Citation, Meeting, Message } from '../data/types'
import type { SaveStatus } from '../data/conversationsApi'
import { CitationButton } from './CitationButton'
import { Icon } from './Icon'
import { TranscriptFiles } from './TranscriptFiles'

interface Props {
  threadId: string
  openId: string | null
  onToggleMeeting: (id: string) => void
  onOpenMeeting: (meeting: Meeting) => void
  onUpload: () => void
  meetings: Meeting[]
  selectedIds: string[]
  messages: Message[]
  draft: string
  pending: boolean
  onDraft: (value: string) => void
  onAsk: (question: string) => void
  onCitation: (citation: Citation) => void
  saveStatus: SaveStatus
  saveError: string
  onRetrySave: () => void
}

/** Present questions, answer claims, and a persistent composer while preserving drawer scroll state. */
export function Conversation({
  threadId,
  openId,
  onToggleMeeting,
  onOpenMeeting,
  onUpload,
  meetings,
  selectedIds,
  messages,
  draft,
  pending,
  onDraft,
  onAsk,
  onCitation,
  saveStatus,
  saveError,
  onRetrySave,
}: Props) {
  const scroll = useRef<HTMLDivElement>(null)
  const positions = useRef(new Map<string, number>())
  const previousRender = useRef({ threadId, count: messages.length, pending })
  const selected = meetings.filter((meeting) => selectedIds.includes(meeting.id))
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
          />
          {!messages.length && (
            <div className="conversation-empty">
              <span className="intro-icon">
                <Icon name="message" size={24} />
              </span>
              <h2>What do you need to know?</h2>
              <p>
                Attach a transcript or explore the sample meetings. Follow each answer back to its
                original words.
              </p>
            </div>
          )}
          {messages.length > 0 && (
            <p className="conversation-label">
              {messages[0]?.id === 'example-question' ? 'Sample conversation' : 'Conversation'}
            </p>
          )}
          <div className="messages" aria-busy={pending} aria-label="Conversation">
            {messages.map((message) => (
              <article className={`message ${message.role}`} key={message.id}>
                <div className="message-identity">
                  <span className={message.role === 'user' ? 'user-avatar' : 'assistant-avatar'}>
                    {message.role === 'user' ? 'Y' : <Icon name="message" size={15} />}
                  </span>
                  <strong>{message.role === 'user' ? 'You' : 'Meeting Intelligence'}</strong>
                  {message.role === 'assistant' && (
                    <span className="answer-label">
                      {message.failed ? 'Request failed' : 'Sample answer'}
                    </span>
                  )}
                </div>
                <div className="message-body">
                  {message.role === 'user' ? (
                    <p className="question-text">{message.text}</p>
                  ) : message.failed ? (
                    <div className="request-error" role="alert">
                      <p>{message.text}</p>
                      <button
                        className="text-button"
                        disabled={pending}
                        onClick={() => onAsk(message.retryQuestion ?? '')}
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
                      {!message.answer?.limited && (
                        <div className="answer-footnote">
                          <Icon name="check" size={13} />
                          <span>
                            Sources from the selected demo meetings. Select a citation to verify.
                          </span>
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
              Reviewing selected meetings…
            </div>
          )}
          {!pending && (
            <section className="follow-ups" aria-label="Supported demo questions">
              <p>{messages.length ? 'Continue exploring' : 'Try a supported question'}</p>
              {supportedQuestions.map((text, index) => (
                <button key={text} disabled={!selected.length} onClick={() => onAsk(text)}>
                  {index === 0 ? 'What changed about the pilot launch?' : text}
                  <Icon name="chevron" size={14} />
                </button>
              ))}
            </section>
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
        {(saveStatus === 'saving' || saveStatus === 'error') && (
          <div
            className={`save-status ${saveStatus}`}
            role={saveStatus === 'error' ? 'alert' : 'status'}
          >
            {saveStatus === 'saving' ? (
              'Saving your question…'
            ) : (
              <>
                <span>Latest question was not saved. {saveError}</span>
                <button className="text-button" onClick={onRetrySave}>
                  Retry saving
                </button>
              </>
            )}
          </div>
        )}
        {!selected.length && (
          <p className="selection-warning">
            <Icon name="warning" size={14} />
            Select at least one meeting to ask a question.
          </p>
        )}
        <form
          className="composer"
          onSubmit={(event) => {
            event.preventDefault()
            onAsk(draft)
          }}
        >
          <label className="visually-hidden" htmlFor="question-input">
            Ask about selected meetings
          </label>
          <textarea
            id="question-input"
            rows={2}
            maxLength={10000}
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
                onAsk(draft)
              }
            }}
          />
          <div className="composer-bottom">
            <div className="composer-tools">
              <button
                type="button"
                className="composer-attach"
                aria-label="Upload transcript"
                title="Upload a .txt transcript"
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
              disabled={!draft.trim() || pending || !selected.length}
            >
              <Icon name="arrow" size={19} />
            </button>
          </div>
        </form>
        <p className="composer-note">
          Sample Q&A. Uploaded transcripts support reading and search.
        </p>
      </div>
    </main>
  )
}
