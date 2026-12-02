import { useCallback, useEffect, useRef, useState, useSyncExternalStore } from 'react'
import { Conversation } from './components/Conversation'
import { Icon } from './components/Icon'
import { Evidence } from './components/Evidence'
import { HistorySidebar } from './components/HistorySidebar'
import {
  accessibleMeetings,
  readHistory,
  writeHistory,
  type HistoryEntry,
} from './data/conversationHistory'
import { Modal } from './components/Modal'
import { UploadDialog } from './components/UploadDialog'
import { meetingStore } from './data/meetingStore'
import {
  createConversationSession,
  type SaveStatus,
  type TranscriptUpload,
} from './data/conversationsApi'
import type { Citation, EvidenceSource, Identity, Meeting, Message } from './data/types'
import { applyAttachmentStatus } from './data/ingestionApi'
import { useTranscriptStatus } from './data/useTranscriptStatus'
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

/** Start an empty independent thread for the active browser identity. */
function emptyThread(identity: Identity): HistoryEntry {
  const timestamp = new Date().toISOString()
  return {
    id: crypto.randomUUID(),
    identity,
    title: 'New conversation',
    createdAt: timestamp,
    updatedAt: timestamp,
    messages: [],
    draft: '',
    meetings: [],
    selectedIds: [],
  }
}

/** Coordinate question scope, permission simulation, uploads, and ID-based evidence resolution. */
function App() {
  const [initialThread] = useState(() => emptyThread('ananya'))
  const [identity, setIdentity] = useState<Identity>('ananya')
  const [meetings, setMeetings] = useState<Meeting[]>([])
  const [selectedIds, setSelectedIds] = useState<string[]>([])
  const [messages, setMessages] = useState<Message[]>([])
  const [draft, setDraft] = useState('')
  const [pending, setPending] = useState(false)
  const [search, setSearch] = useState('')
  const [openId, setOpenId] = useState<string | null>(null)
  const [source, setSource] = useState<EvidenceSource | null>(null)
  const [sourceLoading, setSourceLoading] = useState(false)
  const [sourceError, setSourceError] = useState('')
  const [lastCitation, setLastCitation] = useState<Citation | null>(null)
  const [navigation, setNavigation] = useState(0)
  const [libraryOpen, setLibraryOpen] = useState(false)
  const [evidenceOpen, setEvidenceOpen] = useState(false)
  const [uploadOpen, setUploadOpen] = useState(false)
  const [saveStatus, setSaveStatus] = useState<SaveStatus>('idle')
  const [saveError, setSaveError] = useState('')
  const [history, setHistory] = useState<HistoryEntry[]>([initialThread])
  const [activeThreadId, setActiveThreadId] = useState(initialThread.id)
  const [historyReady, setHistoryReady] = useState(false)
  const [historyError, setHistoryError] = useState('')
  const [historyRetry, setHistoryRetry] = useState(0)
  const activeThread = useRef(initialThread.id)
  const writtenHistory = useRef(new Map<string, HistoryEntry>())
  const apiSession = useRef(createConversationSession(null, initialThread.id))
  const apiSessions = useRef(new Map([[initialThread.id, apiSession.current]]))
  const saveVersion = useRef(0)
  const latestQuestionToSave = useRef('')
  const answerVersion = useRef(0)
  const sourceVersion = useRef(0)
  const isMobile = useSyncExternalStore(subscribeToViewport, isMobileViewport)
  const backendId = history.find((entry) => entry.id === activeThreadId)?.backendId
  const indexing = useTranscriptStatus(backendId, meetings.map((meeting) => meeting.id))

  useEffect(() => {
    if (!indexing.statuses.length) return
    const statuses = new Map(indexing.statuses.map((item) => [item.id, item]))
    setMeetings((current) => {
      const updated = current.map((meeting) => applyAttachmentStatus(meeting, statuses.get(meeting.id)))
      return updated.some((meeting, index) => meeting !== current[index]) ? updated : current
    })
    setSource((current) => {
      if (!current) return current
      const meeting = applyAttachmentStatus(current.meeting, statuses.get(current.meeting.id))
      return meeting === current.meeting ? current : { ...current, meeting }
    })
  }, [indexing.statuses])

  /** Restore a complete owned thread and discard stale work from the previously visible conversation. */
  const openThread = useCallback((entry: HistoryEntry) => {
    const allowed = accessibleMeetings(entry.identity, entry.meetings)
    meetingStore.restoreMeetings(entry.identity, allowed)
    answerVersion.current++
    sourceVersion.current++
    saveVersion.current++
    activeThread.current = entry.id
    // Keep this small view preference synchronous while large history records save asynchronously.
    try {
      localStorage.setItem(`meeting-intelligence-active-${entry.identity}`, entry.id)
    } catch {
      /* History still works if browser preferences are unavailable. */
    }
    setActiveThreadId(entry.id)
    setIdentity(entry.identity)
    setMeetings(allowed)
    setSelectedIds(entry.selectedIds.filter((id) => allowed.some((meeting) => meeting.id === id)))
    setMessages(entry.messages)
    setDraft(entry.draft)
    setPending(false)
    setSaveStatus('idle')
    setSaveError('')
    latestQuestionToSave.current = ''
    let session = apiSessions.current.get(entry.id)
    if (!session) {
      session = createConversationSession(entry.backendId ?? null, entry.backendId ?? entry.id)
      apiSessions.current.set(entry.id, session)
    }
    apiSession.current = session
    const meeting = allowed.find((item) => item.id === entry.evidence?.meetingId)
    setSource(meeting ? { meeting, turnId: entry.evidence?.turnId ?? null } : null)
    setOpenId(meeting?.id ?? null)
    setSourceError('')
    setSourceLoading(false)
    setLastCitation(null)
    setLibraryOpen(false)
    setEvidenceOpen(false)
  }, [])

  useEffect(() => {
    let cancelled = false
    readHistory()
      .then((saved) => {
        if (cancelled) return
        let remembered: string | null = null
        try {
          remembered = localStorage.getItem('meeting-intelligence-active-ananya')
        } catch {
          /* Fall back to the latest saved activity. */
        }
        const previous =
          saved.find((entry) => entry.identity === 'ananya' && entry.id === remembered) ??
          [...saved]
            .filter((entry) => entry.identity === 'ananya')
            .sort((first, second) => second.updatedAt.localeCompare(first.updatedAt))[0]
        setHistory(previous ? saved : [...saved, initialThread])
        if (previous) openThread(previous)
        setHistoryReady(true)
      })
      .catch(() => {
        if (cancelled) return
        setHistoryError(
          'Conversation history is unavailable on this device. Your current chat is still open.',
        )
        setHistoryReady(true)
      })
    return () => {
      cancelled = true
    }
  }, [openThread, initialThread])

  useEffect(() => {
    if (!historyReady) return
    setHistory((current) => {
      const previous = current.find((entry) => entry.id === activeThreadId)
      const firstQuestion = messages.find((message) => message.role === 'user')?.text
      const title = firstQuestion?.slice(0, 80) || meetings[0]?.title || 'New conversation'
      const snapshot: HistoryEntry = {
        ...previous,
        id: activeThreadId,
        identity,
        title,
        createdAt: previous?.createdAt ?? new Date().toISOString(),
        updatedAt: new Date().toISOString(),
        messages,
        draft,
        selectedIds,
        meetings,
        evidence: source ? { meetingId: source.meeting.id, turnId: source.turnId } : undefined,
      }
      return [...current.filter((entry) => entry.id !== activeThreadId), snapshot]
    })
  }, [historyReady, activeThreadId, identity, messages, draft, selectedIds, meetings, source])

  useEffect(() => {
    if (!historyReady) return
    // Save structural changes promptly; batch draft edits to avoid copying transcripts per keystroke.
    const structuralChange = history.some((entry) => {
      const previous = writtenHistory.current.get(entry.id)
      return (
        !previous ||
        previous.meetings !== entry.meetings ||
        previous.messages !== entry.messages ||
        previous.backendId !== entry.backendId
      )
    })
    const timer = window.setTimeout(
      () => {
        const changed = history.filter((entry) => writtenHistory.current.get(entry.id) !== entry)
        if (!changed.length) return
        changed.forEach((entry) => writtenHistory.current.set(entry.id, entry))
        Promise.all(changed.map(writeHistory))
          .then(() => setHistoryError(''))
          .catch(() => {
            changed.forEach((entry) => writtenHistory.current.delete(entry.id))
            setHistoryError(
              'History could not be saved on this device. Your current chat is still open.',
            )
          })
      },
      structuralChange ? 0 : 200,
    )
    return () => window.clearTimeout(timer)
  }, [history, historyReady, historyRetry])

  /** Save user text independently from answer availability and expose persistence status. */
  async function saveQuestion(text: string) {
    const session = apiSession.current
    const threadId = activeThread.current
    const attempt = ++saveVersion.current
    latestQuestionToSave.current = text
    setSaveStatus('saving')
    setSaveError('')
    try {
      const backendId = await session.saveMessage(text)
      setHistory((current) =>
        current.map((entry) => (entry.id === threadId ? { ...entry, backendId } : entry)),
      )
      if (session === apiSession.current && attempt === saveVersion.current) setSaveStatus('saved')
    } catch (error) {
      if (session !== apiSession.current || attempt !== saveVersion.current) return
      setSaveStatus('error')
      setSaveError(error instanceof Error ? error.message : 'The question could not be saved.')
    }
  }

  /** Invalidate in-flight work and clear every derived surface when changing simulated identity. */
  function changeIdentity(next: Identity) {
    const previous = [...history]
      .filter((entry) => entry.identity === next)
      .sort((first, second) => second.updatedAt.localeCompare(first.updatedAt))[0]
    const entry = previous ?? emptyThread(next)
    if (!previous) setHistory((current) => [...current, entry])
    openThread(entry)
    setSearch('')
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
    if (clearDraft) void saveQuestion(text)
    try {
      const answer = await meetingStore.ask(identity, scope)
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
    try {
      const result = await meetingStore.openEvidence(identity, citation)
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

  /** Upload actual files to Flask and attach its authoritative extracted turns to this thread. */
  async function importTranscript(files: TranscriptUpload[]) {
    const threadId = activeThread.current
    const result = await apiSession.current.uploadFiles(files)
    const imported: Meeting[] = result.files.map((file) => ({
      id: file.id,
      revisionId: file.revisionId,
      title: file.title,
      date: file.date,
      source: file.filename,
      searchStatus: file.searchStatus,
      ingestionStatus: file.ingestionStatus,
      ingestionUpdatedAt: file.ingestionUpdatedAt,
      ingestionError: file.ingestionError,
      turns: file.turns,
      owner: identity,
      sizeBytes: file.sizeBytes,
      uploadRequestId: file.uploadRequestId,
      originalSourceAvailable: file.originalSourceAvailable,
    }))
    setHistory((current) =>
      current.map((entry) =>
        entry.id === threadId ? { ...entry, backendId: result.conversationId } : entry,
      ),
    )
    if (activeThread.current !== threadId) return
    meetingStore.restoreMeetings(identity, imported)
    sourceVersion.current++
    setMeetings((current) => [
      ...new Map([...current, ...imported].map((meeting) => [meeting.id, meeting])).values(),
    ])
    setSelectedIds((current) => [
      ...new Set([...current, ...imported.map((meeting) => meeting.id)]),
    ])
    setUploadOpen(false)
    setSource({ meeting: imported[0], turnId: null })
    setOpenId(imported[0].id)
    setSourceError('')
    setSourceLoading(false)
    setNavigation((value) => value + 1)
  }

  /** Clear the thread, close the library drawer, and focus the composer after it becomes active. */
  function newConversation() {
    const entry = emptyThread(identity)
    setHistory((current) => [...current, entry])
    openThread(entry)
    setSearch('')
    requestAnimationFrame(() => document.getElementById('question-input')?.focus())
  }

  const historyProps = {
    entries: history.filter(
      (entry) =>
        entry.identity === identity &&
        (entry.id === activeThreadId || entry.messages.length > 0 || entry.meetings.length > 0),
    ),
    activeId: activeThreadId,
    search,
    onSearch: setSearch,
    onSelect: openThread,
    onNew: newConversation,
    loading: !historyReady,
    error: historyError,
    onRetry: () => {
      writtenHistory.current.clear()
      setHistoryRetry((value) => value + 1)
    },
  }
  const evidenceProps = {
    meetings,
    selectedIds,
    onChangeMeetings: () => {
      setEvidenceOpen(false)
      requestAnimationFrame(() => {
        const toggle = document.getElementById('transcript-toggle')
        if (toggle?.getAttribute('aria-expanded') !== 'true') toggle?.click()
        toggle?.focus()
      })
    },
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
          <button
            className="icon-button mobile-only"
            aria-label="Open conversation history"
            onClick={() => setLibraryOpen(true)}
          >
            <Icon name="menu" />
          </button>
          <span className="brand-mark">
            <span />
            <span />
            <span />
          </span>
          <h1 aria-label="Meeting Intelligence">
            Meeting Intelligence<span className="brand-period">.</span>
          </h1>
        </div>
        <div className="topbar-right">
          <button
            className="icon-button mobile-only"
            aria-label={`Open evidence, ${selectedIds.length} meetings included`}
            onClick={() => setEvidenceOpen(true)}
          >
            <Icon name="evidence" />
          </button>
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
            <HistorySidebar {...historyProps} />
          </aside>
        )}
        <Conversation
          threadId={activeThreadId}
          meetings={meetings}
          openId={openId}
          onToggleMeeting={toggleMeeting}
          onOpenMeeting={openMeeting}
          onUpload={() => setUploadOpen(true)}
          indexingError={indexing.error}
          retryingMeeting={indexing.retrying}
          onRetryIndexing={(id) => void indexing.retry(id)}
          onRefreshIndexing={indexing.refresh}
          selectedIds={selectedIds}
          messages={messages}
          draft={draft}
          pending={pending}
          onDraft={setDraft}
          onAsk={(question) => {
            if (!pending) void performQuestion(question, selectedIds)
          }}
          saveStatus={saveStatus}
          saveError={saveError}
          onRetrySave={() => void saveQuestion(latestQuestionToSave.current)}
          onCitation={(citation) => void openCitation(citation)}
        />
        {!isMobile && (
          <aside className="evidence-pane">
            <Evidence {...evidenceProps} />
          </aside>
        )}
      </div>
      {isMobile && (
        <Modal
          title="Conversation history"
          className="library-drawer"
          open={libraryOpen}
          onClose={() => setLibraryOpen(false)}
        >
          <HistorySidebar {...historyProps} />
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
        <UploadDialog
          sessionId={activeThreadId}
          existingRequestIds={meetings.flatMap((meeting) =>
            meeting.uploadRequestId ? [meeting.uploadRequestId] : [],
          )}
          onClose={() => setUploadOpen(false)}
          onImport={importTranscript}
          existingCount={meetings.length}
          existingBytes={meetings.reduce((sum, meeting) => sum + (meeting.sizeBytes ?? 0), 0)}
        />
      )}
    </div>
  )
}

export default App
