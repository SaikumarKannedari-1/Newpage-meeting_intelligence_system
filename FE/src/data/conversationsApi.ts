export type SaveStatus = 'idle' | 'saving' | 'saved' | 'error'
import type { Answer, AttachmentStatus, Turn } from './types'
import { isAttachmentStatus } from './ingestionApi'

export interface TranscriptUpload {
  file: File
  title: string
  date: string
  uploadRequestId: string
}
export interface ExtractedFile extends AttachmentStatus {
  id: string
  conversationId: string
  revisionId: string
  filename: string
  sizeBytes: number
  title: string
  date: string
  text: string
  turns: Turn[]
  extractionStatus: 'extracted'
  searchStatus: 'preview' | 'indexed'
  uploadRequestId: string
  originalSourceAvailable: boolean
}

/** Post actual File objects and metadata without setting the browser's multipart boundary manually. */
async function postFiles(
  path: string,
  files: TranscriptUpload[],
  title?: string,
  sessionid?: string,
): Promise<{ id?: string; files: ExtractedFile[] }> {
  const body = new FormData()
  files.forEach((item) => body.append('files', item.file))
  body.append(
    'metadata',
    JSON.stringify(
      files.map((item) => ({
        title: item.title,
        ...(item.date ? { date: item.date } : {}),
        uploadRequestId: item.uploadRequestId,
      })),
    ),
  )
  if (title) body.append('title', title)
  if (sessionid) body.append('sessionid', sessionid)
  let response: Response
  try {
    response = await fetch(path, { method: 'POST', body, signal: AbortSignal.timeout(60000) })
  } catch {
    throw new Error('The files could not be uploaded. Check that Flask is running and try again.')
  }
  const data = await response.json().catch(() => null)
  if (!response.ok)
    throw new Error(
      typeof data?.error?.message === 'string'
        ? data.error.message
        : 'The upload failed. Please try again.',
    )
  if (
    !Array.isArray(data?.files) ||
    data.files.length !== files.length ||
    !data.files.every(isExtractedFile)
  )
    throw new Error('The upload API returned an invalid extraction response.')
  return data
}

/** Validate the extraction contract before displaying server-generated file and turn IDs. */
function isExtractedFile(value: unknown): value is ExtractedFile {
  if (!value || typeof value !== 'object') return false
  const file = value as Record<string, unknown>
  return (
    ['id', 'conversationId', 'revisionId', 'filename', 'title', 'date', 'text'].every(
      (key) => typeof file[key] === 'string',
    ) &&
    typeof file.sizeBytes === 'number' &&
    Number.isInteger(file.sizeBytes) &&
    file.sizeBytes >= 0 &&
    file.extractionStatus === 'extracted' &&
    isAttachmentStatus(file) &&
    Array.isArray(file.turns) &&
    file.turns.length > 0 &&
    file.turns.every((turn: unknown) => {
      if (!turn || typeof turn !== 'object') return false
      return ['id', 'timestamp', 'speaker', 'text'].every(
        (key) => typeof (turn as Record<string, unknown>)[key] === 'string',
      )
    })
  )
}

interface SavedConversation {
  id: string
}

interface SavedMessage {
  id: string
  conversationId: string
  role: 'user'
  content: string
}

/** An API failure that carries the server's request ID so the UI can show it as a short reference. */
export class ApiError extends Error {
  readonly reference?: string

  constructor(message: string, reference?: string) {
    super(message)
    this.name = 'ApiError'
    this.reference = reference
  }
}

/**
 * Send JSON to Flask through the same-origin /api proxy, with a bounded wait.
 * By default the server's request ID is appended to the error text; callers that render the
 * reference themselves (the question flow) pass `referenceInMessage = false`.
 */
async function postJson(
  path: string,
  body: object,
  timeout = 8000,
  signal?: AbortSignal,
  referenceInMessage = true,
): Promise<unknown> {
  let response: Response
  try {
    response = await fetch(path, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
      signal: signal
        ? AbortSignal.any([signal, AbortSignal.timeout(timeout)])
        : AbortSignal.timeout(timeout),
    })
  } catch (failure) {
    if (signal?.aborted) throw new Error('The question was canceled.')
    if (timeout > 8000) {
      const timedOut = failure instanceof DOMException && failure.name === 'TimeoutError'
      throw new Error(
        timedOut
          ? 'This is taking longer than expected. Retry the question to pick up the answer if it finished.'
          : "I couldn't reach the server. Check that the backend is running, then try again.",
      )
    }
    throw new Error('Conversation API unavailable. Check that Flask is running, then retry saving.')
  }
  const data = await response.json().catch(() => null)
  if (!response.ok) {
    const message =
      typeof data?.error?.message === 'string'
        ? data.error.message
        : 'Conversation API unavailable. Check that Flask is running, then retry saving.'
    const requestId = data?.error?.request_id
    const reference = typeof requestId === 'string' && requestId !== '-' ? requestId : undefined
    throw new ApiError(referenceInMessage && reference ? `${message} Reference: ${reference}` : message, reference)
  }
  return data
}

/** Validate structured claims and compact citations before accepting model-derived API content. */
function isAnswer(value: unknown): value is Answer {
  if (!value || typeof value !== 'object') return false
  const answer = value as Record<string, unknown>
  return (
    ['answered', 'insufficient_evidence', 'declined'].includes(String(answer.status)) &&
    typeof answer.limited === 'boolean' &&
    (answer.omitted === undefined || (Number.isInteger(answer.omitted) && (answer.omitted as number) > 0 && (answer.omitted as number) <= 8)) &&
    Array.isArray(answer.claims) && answer.claims.length > 0 && answer.claims.length <= 8 &&
    answer.claims.every((item: unknown) => {
      if (!item || typeof item !== 'object') return false
      const claim = item as Record<string, unknown>
      return (
        typeof claim.text === 'string' && claim.text.trim().length > 0 &&
        typeof claim.unresolved === 'boolean' &&
        Array.isArray(claim.citations) && claim.citations.length <= 6 &&
        claim.citations.every((entry: unknown) => {
          if (!entry || typeof entry !== 'object') return false
          const citation = entry as Record<string, unknown>
          return ['meetingId', 'revisionId', 'turnId', 'chunkId', 'quote'].every(
            (key) => typeof citation[key] === 'string',
          )
        }) && (claim.unresolved || claim.citations.length > 0)
      )
    })
  )
}

/** Create a server-side conversation when a user sends the first question in a thread. */
export async function createConversation(
  title: string,
  sessionid?: string,
): Promise<SavedConversation> {
  const data = await postJson('/api/conversations', { title, ...(sessionid ? { sessionid } : {}) })
  if (!data || typeof data !== 'object' || !('id' in data) || typeof data.id !== 'string') {
    throw new Error('The conversation API returned an invalid response. Retry saving.')
  }
  return { id: data.id }
}

/** Save a user message without requesting an assistant response or sending meeting content. */
export async function appendUserMessage(
  conversationId: string,
  content: string,
): Promise<SavedMessage> {
  const data = await postJson(`/api/conversations/${encodeURIComponent(conversationId)}/messages`, {
    content,
  })
  if (!data || typeof data !== 'object' || !('id' in data) || typeof data.id !== 'string') {
    throw new Error('The message API returned an invalid response. Retry saving.')
  }
  return data as SavedMessage
}

/** Serialize saves within one thread and retain its server ID across recoverable failures. */
export function createConversationSession(initialId: string | null = null, sessionid?: string) {
  let conversationId: string | null = initialId
  const requestSessionId = initialId || sessionid || crypto.randomUUID()
  let queue: Promise<void> = Promise.resolve()
  return {
    /** Ask through the existing message route and retain the question ID across response-loss retries. */
    ask(
      content: string,
      meetingIds: string[],
      requestId: string,
      signal?: AbortSignal,
    ): Promise<{ conversationId: string; answer: Answer; id: string }> {
      const pending = queue.then(async () => {
        if (signal?.aborted) throw new Error('The question was canceled.')
        if (!conversationId)
          conversationId = (await createConversation(content.slice(0, 160), requestSessionId)).id
        const data = await postJson(
          `/api/conversations/${encodeURIComponent(conversationId)}/messages`,
          { content, meetingIds, requestId },
          360000,
          signal,
          false,
        )
        if (!data || typeof data !== 'object')
          throw new Error('The answer API returned an invalid response.')
        const response = data as Record<string, unknown>
        if (
          response.conversationId !== conversationId || response.requestId !== requestId ||
          response.role !== 'assistant' || typeof response.id !== 'string' || !isAnswer(response.answer) ||
          !Array.isArray(response.meetingIds) || response.meetingIds.length !== meetingIds.length ||
          !meetingIds.every((id) => (response.meetingIds as unknown[]).includes(id))
        )
          throw new Error('The answer API returned an invalid or incorrectly scoped response. Retry the question.')
        return { conversationId, answer: response.answer, id: response.id }
      })
      queue = pending.then(
        () => undefined,
        () => undefined,
      )
      return pending
    },
    /** Create with files or append a validated batch to this session's existing conversation. */
    uploadFiles(
      files: TranscriptUpload[],
    ): Promise<{ conversationId: string; files: ExtractedFile[] }> {
      const pending = queue.then(async () => {
        const data = conversationId
          ? await postFiles(`/api/conversations/${encodeURIComponent(conversationId)}/files`, files)
          : await postFiles('/api/conversations', files, files[0].title, requestSessionId)
        if (!conversationId) {
          if (typeof data.id !== 'string')
            throw new Error('The upload API returned an invalid conversation ID.')
          conversationId = data.id
        }
        if (data.files.some((file) => file.conversationId !== conversationId))
          throw new Error('The upload API returned a file from a different conversation.')
        return { conversationId, files: data.files }
      })
      queue = pending.then(
        () => undefined,
        () => undefined,
      )
      return pending
    },
    /** Lazily create the conversation and append each submitted question in order. */
    saveMessage(content: string): Promise<string> {
      const pending = queue.then(async () => {
        if (!conversationId) {
          const conversation = await createConversation(
            Array.from(content).slice(0, 160).join(''),
            requestSessionId,
          )
          conversationId = conversation.id
        }
        await appendUserMessage(conversationId, content)
        return conversationId
      })
      queue = pending.then(
        () => undefined,
        () => undefined,
      )
      return pending
    },
  }
}
