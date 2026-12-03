export type Identity = 'ananya' | 'ravi'
export type IngestionStatus = 'pending' | 'indexing' | 'ready' | 'failed'
export interface IngestionError { code: string; message: string }
export interface AttachmentStatus {
  id: string
  conversationId: string
  ingestionStatus: IngestionStatus
  ingestionUpdatedAt: string
  ingestionError: IngestionError | null
  searchStatus: 'preview' | 'indexed'
}

export interface Turn {
  lineNumber?: number
  endLineNumber?: number
  originalTimestamp?: string
  id: string
  timestamp: string
  speaker: string
  text: string
}

export interface Meeting {
  uploadRequestId?: string
  originalSourceAvailable?: boolean
  sizeBytes?: number
  id: string
  revisionId: string
  title: string
  date: string
  source: string
  searchStatus: 'preview' | 'indexed'
  ingestionStatus?: IngestionStatus
  ingestionUpdatedAt?: string
  ingestionError?: IngestionError | null
  turns: Turn[]
  owner?: Identity
}

export interface Citation {
  meetingId: string
  revisionId: string
  turnId: string
  chunkId?: string
  quote?: string
}

export interface Claim {
  text: string
  citations: Citation[]
  unresolved?: boolean
}

export interface Answer {
  status?: 'answered' | 'insufficient_evidence' | 'declined'
  claims: Claim[]
  limited?: boolean
  /** Points the server could not verify against the transcript and therefore left out. */
  omitted?: number
}

export interface Message {
  id: string
  role: 'user' | 'assistant'
  text?: string
  answer?: Answer
  meetingIds: string[]
  failed?: boolean
  retryQuestion?: string
  requestId?: string
  /** Server request ID of a failed answer, shown as a short reference for support. */
  reference?: string
}

export interface EvidenceSource {
  meeting: Meeting
  turnId: string | null
}
