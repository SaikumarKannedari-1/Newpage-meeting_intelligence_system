import { useRef, useState, useSyncExternalStore } from 'react'
import { Conversation } from './components/Conversation'
import { Evidence } from './components/Evidence'
import { Library } from './components/Library'
import { Modal } from './components/Modal'
import { UploadDialog } from './components/UploadDialog'
import { initialAnswer, meetingAdapter, type ImportInput } from './data/demoAdapter'
import { exampleQuestion, seedMeetings } from './data/seed'
import type { Citation, EvidenceSource, Identity, Meeting, Message } from './data/types'
import './App.css'

const mobileQuery = window.matchMedia('(max-width: 1000px)')
/** Subscribe to the CSS breakpoint without resetting conversation state. */
function subscribeToViewport(callback: () => void) {
  mobileQuery.addEventListener('change', callback)
  return () => mobileQuery.removeEventListener('change', callback)
}
/** Read whether drawers should replace the desktop side panes. */
function isMobileViewport() {
  return mobileQuery.matches
}

const initialIds = seedMeetings.map((meeting) => meeting.id)
const initialMessages: Message[] = [
  { id: 'example-question', role: 'user', text: exampleQuestion, meetingIds: initialIds },
  { id: 'example-answer', role: 'assistant', answer: initialAnswer, meetingIds: initialIds },
]

/** Coordinate question scope, permission simulation, uploads, and ID-based evidence resolution. */
function App() {
  const [identity, setIdentity] = useState<Identity>('ananya')
  const [meetings, setMeetings] = useState(() => meetingAdapter.listMeetings('ananya'))
  const [selectedIds, setSelectedIds] = useState(initialIds)
  const [messages, setMessages] = useState(initialMessages)
  const [draft, setDraft] = useState('')
  const [pending, setPending] = useState(false)
  const [search, setSearch] = useState('')
  const [openId, setOpenId] = useState<string | null>('pilot-wednesday')
  const [source, setSource] = useState<EvidenceSource | null>({
    meeting: seedMeetings[0],
    turnId: 'wed-cancel',
  })
  const [sourceLoading, setSourceLoading] = useState(false)
  const [sourceError, setSourceError] = useState('')
  const [lastCitation, setLastCitation] = useState<Citation | null>(null)
  const [navigation, setNavigation] = useState(0)
  const [libraryOpen, setLibraryOpen] = useState(false)
  const [evidenceOpen, setEvidenceOpen] = useState(false)
  const [uploadOpen, setUploadOpen] = useState(false)
  const [failNextAnswer, setFailNextAnswer] = useState(false)
  const [failNextSource, setFailNextSource] = useState(false)
  const answerVersion = useRef(0)
  const sourceVersion = useRef(0)
  const isMobile = useSyncExternalStore(subscribeToViewport, isMobileViewport)

  /** Invalidate in-flight work and clear every derived surface when changing simulated identity. */
  function changeIdentity(next: Identity) {
    answerVersion.current++
    sourceVersion.current++
    const accessible = meetingAdapter.listMeetings(next)
    setIdentity(next)
    setMeetings(accessible)
    setSelectedIds((current) =>
      current.filter((id) => accessible.some((meeting) => meeting.id === id)),
    )
    setMessages([])
    setDraft('')
    setPending(false)
    setSource(null)
    setSourceError('')
    setSourceLoading(false)
    setOpenId(null)
    setLastCitation(null)
    setSearch('')
    setLibraryOpen(false)
    setEvidenceOpen(false)
    setFailNextAnswer(false)
    setFailNextSource(false)
  }

  /** Bind a request to its selection snapshot, discarding stale results after scope or identity changes. */
  async function performQuestion(
    question: string,
    scope: string[],
    replace = false,
    clearDraft = true,
  ) {
    const text = question.trim()
    if (!text || !scope.length) return
    const request = ++answerVersion.current
    setPending(true)
    if (clearDraft) setDraft('')
    const userMessage: Message = {
      id: crypto.randomUUID(),
      role: 'user',
      text,
      meetingIds: [...scope],
    }
    setMessages((current) => (replace ? [userMessage] : [...current, userMessage]))
    const simulateFailure = failNextAnswer
    setFailNextAnswer(false)
    try {
      const answer = await meetingAdapter.ask(identity, scope, text, simulateFailure)
      if (request !== answerVersion.current) return
      if (
        answer.claims.some((claim) =>
          claim.citations.some(
            (citation) =>
              !scope.includes(citation.meetingId) ||
              !meetings.some(
                (meeting) =>
                  meeting.id === citation.meetingId &&
                  meeting.revisionId === citation.revisionId &&
                  meeting.turns.some((turn) => turn.id === citation.turnId),
              ),
          ),
        )
      )
        throw new Error('The answer contained an unavailable source. Try the question again.')
      setMessages((current) => [
        ...current,
        { id: crypto.randomUUID(), role: 'assistant', answer, meetingIds: [...scope] },
      ])
    } catch (error) {
      if (request !== answerVersion.current) return
      setMessages((current) => [
        ...current,
        {
          id: crypto.randomUUID(),
          role: 'assistant',
          failed: true,
          retryQuestion: text,
          text: error instanceof Error ? error.message : 'The request failed. Try again.',
          meetingIds: [...scope],
        },
      ])
    } finally {
      if (request === answerVersion.current) setPending(false)
    }
  }

  /** Re-answer the latest question when its scope changes so old sources cannot linger in the answer. */
  function toggleMeeting(id: string) {
    const next = selectedIds.includes(id)
      ? selectedIds.filter((selected) => selected !== id)
      : [...selectedIds, id]
    const latestQuestion = [...messages].reverse().find((message) => message.role === 'user')?.text
    answerVersion.current++
    setSelectedIds(next)
    setMessages([])
    setPending(false)
    if (next.length && latestQuestion) void performQuestion(latestQuestion, next, true, false)
  }

  /** Resolve a citation independently from question selection and show an actionable retrieval failure. */
  async function openCitation(citation: Citation) {
    const request = ++sourceVersion.current
    setSource(null)
    setSourceError('')
    setSourceLoading(true)
    setLastCitation(citation)
    setOpenId(citation.meetingId)
    setNavigation((value) => value + 1)
    if (isMobile) setEvidenceOpen(true)
    const simulateUnavailable = failNextSource
    setFailNextSource(false)
    try {
      const result = await meetingAdapter.openEvidence(identity, citation, simulateUnavailable)
      if (request === sourceVersion.current) setSource(result)
    } catch (error) {
      if (request === sourceVersion.current)
        setSourceError(
          error instanceof Error ? error.message : 'The service could not retrieve this meeting.',
        )
    } finally {
      if (request === sourceVersion.current) setSourceLoading(false)
    }
  }

  /** Open a readable transcript without changing which meetings are included in the question. */
  function openMeeting(meeting: Meeting) {
    sourceVersion.current++
    setSource({ meeting, turnId: null })
    setSourceLoading(false)
    setSourceError('')
    setLastCitation(null)
    setOpenId(meeting.id)
    setNavigation((value) => value + 1)
    setLibraryOpen(false)
    if (isMobile) setEvidenceOpen(true)
  }

  /** Import through the adapter and open the preview without claiming it has been indexed. */
  async function importTranscript(input: ImportInput) {
    const meeting = await meetingAdapter.importTranscript(identity, input)
    setMeetings(meetingAdapter.listMeetings(identity))
    setSearch('')
    setUploadOpen(false)
    openMeeting(meeting)
  }

  /** Clear the thread while keeping meeting selection and the currently open transcript. */
  function newConversation() {
    answerVersion.current++
    setMessages([])
    setDraft('')
    setPending(false)
  }

  const libraryProps = {
    meetings,
    selectedIds,
    openId,
    search,
    setSearch,
    onToggle: toggleMeeting,
    onOpen: openMeeting,
    onUpload: () => {
      setLibraryOpen(false)
      setUploadOpen(true)
    },
    onScenario: (scenario: 'answer' | 'source') => {
      if (scenario === 'answer') setFailNextAnswer(true)
      else setFailNextSource(true)
    },
    scenario: [
      failNextAnswer ? 'The next answer will fail. Retry will recover it.' : '',
      failNextSource ? 'The next source will be unavailable. Retrieval can be retried.' : '',
    ]
      .filter(Boolean)
      .join(' '),
  }
  const evidenceProps = {
    source,
    loading: sourceLoading,
    error: sourceError,
    navigation,
    onRetry: () => {
      if (lastCitation) void openCitation(lastCitation)
    },
  }
  return (
    <div className="app-shell">
      <a className="skip-link" href="#question-input">
        Skip to question
      </a>
      <header className="topbar">
        <div className="brand">
          <span className="brand-mark">
            <span />
            <span />
            <span />
          </span>
          <span>
            Meeting Intelligence<span className="brand-period">.</span>
          </span>
        </div>
        <span className="topbar-divider" />
        <span className="workspace-label">Research workspace</span>
        <div className="topbar-right">
          <span className="demo-badge">
            <span />
            Local demo
          </span>
          <label className="identity-select">
            View as
            <select
              aria-label="View as"
              value={identity}
              onChange={(event) => changeIdentity(event.target.value as Identity)}
            >
              <option value="ananya">Ananya</option>
              <option value="ravi">Ravi</option>
            </select>
          </label>
          <span className="identity-avatar" aria-hidden="true">
            {identity === 'ananya' ? 'A' : 'R'}
          </span>
        </div>
      </header>
      <div className="workspace">
        {!isMobile && (
          <aside className="library-pane">
            <Library {...libraryProps} />
          </aside>
        )}
        <Conversation
          meetings={meetings}
          selectedIds={selectedIds}
          messages={messages}
          draft={draft}
          pending={pending}
          onDraft={setDraft}
          onAsk={(question) => {
            if (!pending) void performQuestion(question, selectedIds)
          }}
          onNew={newConversation}
          onCitation={(citation) => void openCitation(citation)}
          onLibrary={() => setLibraryOpen(true)}
          onEvidence={() => setEvidenceOpen(true)}
        />
        {!isMobile && (
          <aside className="evidence-pane">
            <Evidence {...evidenceProps} />
          </aside>
        )}
      </div>
      {isMobile && (
        <Modal
          title="Meeting library"
          className="library-drawer"
          open={libraryOpen}
          onClose={() => setLibraryOpen(false)}
        >
          <Library {...libraryProps} />
        </Modal>
      )}
      {isMobile && (
        <Modal
          title="Meeting evidence"
          className="evidence-sheet"
          open={evidenceOpen}
          onClose={() => setEvidenceOpen(false)}
        >
          <Evidence {...evidenceProps} />
        </Modal>
      )}
      {uploadOpen && (
        <UploadDialog onClose={() => setUploadOpen(false)} onImport={importTranscript} />
      )}
    </div>
  )
}

export default App
