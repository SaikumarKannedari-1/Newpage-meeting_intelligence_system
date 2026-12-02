import type { Identity, Meeting, Message } from './types'

export interface HistoryEntry {
  id: string
  identity: Identity
  title: string
  createdAt: string
  updatedAt: string
  messages: Message[]
  draft: string
  selectedIds: string[]
  meetings: Meeting[]
  backendId?: string
  evidence?: { meetingId: string; turnId: string | null }
}

let database: Promise<IDBDatabase> | undefined

/** Open the browser's durable history store for conversations and transcript previews. */
function openHistory(): Promise<IDBDatabase> {
  if (!database)
    database = new Promise((resolve, reject) => {
      const request = indexedDB.open('meeting-intelligence-history', 1)
      request.onupgradeneeded = () =>
        request.result.createObjectStore('conversations', { keyPath: 'id' })
      request.onsuccess = () => resolve(request.result)
      request.onerror = () => {
        database = undefined
        reject(request.error)
      }
      request.onblocked = () => {
        database = undefined
        reject(new Error('History is open in another browser tab. Close that tab and retry.'))
      }
    })
  return database
}

/** Load locally saved conversations, including their drafts and transcript attachments. */
export async function readHistory(): Promise<HistoryEntry[]> {
  const db = await openHistory()
  return new Promise((resolve, reject) => {
    const request = db
      .transaction('conversations', 'readonly')
      .objectStore('conversations')
      .getAll()
    request.onsuccess = () =>
      resolve(
        (request.result as HistoryEntry[])
          .map(removeLegacyExamples)
          .map(recoverInterruptedQuestion)
          .filter((entry): entry is HistoryEntry => entry !== null),
      )
    request.onerror = () => reject(request.error)
  })
}

/** Keep an interrupted request's original ID available for a safe replay after a refresh. */
function recoverInterruptedQuestion(entry: HistoryEntry | null): HistoryEntry | null {
  if (!entry) return entry
  const messages = [...entry.messages]
  for (const message of entry.messages) {
    if (message.role === 'user' && message.requestId && !entry.messages.some((item) => item.role === 'assistant' && item.requestId === message.requestId)) {
      messages.push({ id: message.requestId + '-error', requestId: message.requestId, role: 'assistant', failed: true, retryQuestion: message.text, meetingIds: message.meetingIds, text: 'This question was interrupted. Retry to recover its saved answer.' })
    }
  }
  return messages.length === entry.messages.length ? entry : { ...entry, messages }
}

/** Persist a full thread atomically, with enough space for transcripts beyond localStorage limits. */
export async function writeHistory(entry: HistoryEntry): Promise<void> {
  const db = await openHistory()
  return new Promise((resolve, reject) => {
    const transaction = db.transaction('conversations', 'readwrite')
    transaction.objectStore('conversations').put(entry)
    transaction.oncomplete = () => resolve()
    transaction.onerror = () => reject(transaction.error)
    transaction.onabort = () =>
      reject(transaction.error ?? new Error('History could not be saved.'))
  })
}

/** Restrict restored transcript attachments to the active simulated identity's access. */
export function accessibleMeetings(identity: Identity, meetings: Meeting[]): Meeting[] {
  return meetings.filter((meeting) => meeting.owner === identity)
}

/** Migrate old browser records by removing generated examples while retaining uploaded files and drafts. */
function removeLegacyExamples(entry: HistoryEntry): HistoryEntry | null {
  const meetings = entry.meetings.filter(
    (meeting) => !(meeting as Meeting & { synthetic?: boolean }).synthetic,
  )
  if (meetings.length === entry.meetings.length) return entry
  const ids = new Set(meetings.map((meeting) => meeting.id))
  const messages = entry.messages.filter(
    (message) => message.role === 'user' && message.meetingIds.every((id) => ids.has(id)),
  )
  if (!meetings.length && !messages.length && !entry.draft) return null
  return {
    ...entry,
    meetings,
    messages,
    title: messages[0]?.text?.slice(0, 80) || meetings[0]?.title || 'New conversation',
    selectedIds: entry.selectedIds.filter((id) => ids.has(id)),
    evidence: entry.evidence && ids.has(entry.evidence.meetingId) ? entry.evidence : undefined,
  }
}
