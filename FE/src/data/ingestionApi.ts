import type { AttachmentStatus, IngestionStatus, Meeting } from './types'

/** Validate status independently of transcript bodies and reject contradictory readiness claims. */
export function isAttachmentStatus(value: unknown): value is AttachmentStatus {
  if (!value || typeof value !== 'object') return false
  const item = value as Record<string, unknown>
  return typeof item.id === 'string' && typeof item.conversationId === 'string' &&
    typeof item.ingestionUpdatedAt === 'string' &&
    ['pending', 'indexing', 'ready', 'failed'].includes(String(item.ingestionStatus)) &&
    item.searchStatus === (item.ingestionStatus === 'ready' ? 'indexed' : 'preview') &&
    (item.ingestionError === null || (!!item.ingestionError && typeof item.ingestionError === 'object' &&
      typeof (item.ingestionError as Record<string, unknown>).message === 'string' &&
      typeof (item.ingestionError as Record<string, unknown>).code === 'string'))
}

/** Fetch small status records, keeping service failures distinct from failed ingestion jobs. */
async function request(path: string, signal: AbortSignal, method = 'GET'): Promise<unknown> {
  let response: Response
  try {
    response = await fetch(path, { method, signal: AbortSignal.any([signal, AbortSignal.timeout(10000)]) })
  } catch {
    throw new Error('Indexing status is unavailable. Check that Flask is running; your last known status is shown.')
  }
  const data = await response.json().catch(() => null)
  if (!response.ok) throw new Error(typeof data?.error?.message === 'string' ? data.error.message : 'The indexing service could not complete this request.')
  return data
}

/** Read statuses only for attachments belonging to the requested backend conversation. */
export async function fetchAttachmentStatuses(sessionId: string, signal: AbortSignal): Promise<AttachmentStatus[]> {
  const data = await request(`/api/conversations/${encodeURIComponent(sessionId)}/files/status`, signal) as { files?: unknown }
  if (!Array.isArray(data?.files) || !data.files.every((item) => isAttachmentStatus(item) && item.conversationId === sessionId))
    throw new Error('The indexing service returned invalid or incorrectly scoped status data.')
  return data.files
}

/** Explicitly requeue a failed attachment without uploading another source file. */
export async function retryAttachment(sessionId: string, meetingId: string, signal: AbortSignal): Promise<AttachmentStatus> {
  const data = await request(`/api/conversations/${encodeURIComponent(sessionId)}/files/${encodeURIComponent(meetingId)}/retry`, signal, 'POST') as { file?: unknown }
  if (!isAttachmentStatus(data?.file) || data.file.id !== meetingId || data.file.conversationId !== sessionId)
    throw new Error('The retry service returned an invalid attachment status.')
  return data.file
}

/** Describe indexing readiness without claiming that Q&A retrieval is available. */
export function ingestionLabel(status?: IngestionStatus): string {
  return status ? ({ pending: 'Pending · waiting for worker', indexing: 'Indexing transcript…',
    ready: 'Ready · transcript indexed', failed: 'Indexing failed' })[status] : 'Checking indexing status…'
}

/** Apply authoritative metadata without replacing transcript text or replaying an older status. */
export function applyAttachmentStatus(meeting: Meeting, status?: AttachmentStatus): Meeting {
  if (!status || status.id !== meeting.id || (meeting.ingestionUpdatedAt && status.ingestionUpdatedAt < meeting.ingestionUpdatedAt)) return meeting
  if (meeting.ingestionStatus === status.ingestionStatus && meeting.ingestionUpdatedAt === status.ingestionUpdatedAt &&
    JSON.stringify(meeting.ingestionError ?? null) === JSON.stringify(status.ingestionError)) return meeting
  return { ...meeting, ingestionStatus: status.ingestionStatus, ingestionUpdatedAt: status.ingestionUpdatedAt,
    ingestionError: status.ingestionError, searchStatus: status.searchStatus }
}
