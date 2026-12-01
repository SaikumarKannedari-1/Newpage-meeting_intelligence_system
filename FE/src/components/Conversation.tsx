import { useLayoutEffect, useRef } from 'react'
import { supportedQuestions } from '../data/seed'
import type { Citation, Meeting, Message } from '../data/types'
import { CitationButton } from './CitationButton'
import { Icon } from './Icon'

interface Props {
  meetings: Meeting[]
  selectedIds: string[]
  messages: Message[]
  draft: string
  pending: boolean
  onDraft: (value: string) => void
  onAsk: (question: string) => void
  onNew: () => void
  onCitation: (citation: Citation) => void
  onLibrary: () => void
  onEvidence: () => void
}

/** Present scope, answer claims, and a persistent composer while preserving scroll when drawers open. */
export function Conversation({
  meetings,
  selectedIds,
  messages,
  draft,
  pending,
  onDraft,
  onAsk,
  onNew,
  onCitation,
  onLibrary,
  onEvidence,
}: Props) {
  const scroll = useRef<HTMLDivElement>(null)
  const question = useRef<HTMLTextAreaElement>(null)
  const previousRender = useRef({ count: messages.length, pending })
  const selected = meetings.filter((meeting) => selectedIds.includes(meeting.id))
  const lastMessage = messages[messages.length - 1]
  useLayoutEffect(() => {
    if (
      previousRender.current.count === messages.length &&
      previousRender.current.pending === pending
    )
      return
    previousRender.current = { count: messages.length, pending }
    if (scroll.current) scroll.current.scrollTop = messages.length ? scroll.current.scrollHeight : 0
  }, [messages.length, pending])

  return (
    <main className="conversation-pane">
      <header className="conversation-header">
        <div className="conversation-header-top">
          <div className="conversation-breadcrumb">
            <button
              className="icon-button mobile-only"
              aria-label="Open meeting library"
              onClick={onLibrary}
            >
              <Icon name="menu" />
            </button>
            <Icon name="message" size={15} />
            <span>Conversation</span>
          </div>
          <button
            className="new-conversation"
            onClick={() => {
              onNew()
              question.current?.focus()
            }}
          >
            <Icon name="plus" size={15} />
            New conversation
          </button>
        </div>
        <div className="conversation-title-row">
          <h1>
            {selected.some((meeting) => meeting.synthetic)
              ? 'Pilot launch review'
              : 'Meeting research'}
          </h1>
          <button
            className="secondary-button mobile-only"
            onClick={onEvidence}
            aria-label="Open evidence"
          >
            <Icon name="evidence" size={15} />
            Evidence
          </button>
        </div>
        <div className="question-scope">
          <span>Included in this question</span>
          <strong>
            {selected.length} {selected.length === 1 ? 'meeting' : 'meetings'}
          </strong>
          <button className="mobile-only text-button" onClick={onLibrary}>
            Change
          </button>
        </div>
        <div className="scope-chips">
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
      </header>
      <div className="conversation-scroll" ref={scroll}>
        <div className="conversation-inner">
          {!messages.length && (
            <div className="conversation-empty">
              <span className="intro-icon">
                <Icon name="message" size={24} />
              </span>
              <h2>What do you need to know?</h2>
              <p>
                Ask about decisions, ownership, or what changed. Follow each source back to the
                transcript.
              </p>
            </div>
          )}
          {messages.length > 0 && (
            <p className="conversation-label">
              {messages[0]?.id === 'example-question' ? 'Example conversation' : 'Conversation'}
              <span>Local demo</span>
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
                      {message.failed ? 'Request failed' : 'Demo answer'}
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
            ref={question}
            id="question-input"
            rows={2}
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
            <span>
              {selected.length} included <span>·</span> Enter to send <span>·</span> Shift + Enter
              for a new line
            </span>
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
          Local demo answers supported questions only. Always verify the source.
        </p>
      </div>
    </main>
  )
}
