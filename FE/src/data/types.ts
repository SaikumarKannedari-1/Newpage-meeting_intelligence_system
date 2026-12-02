export type Identity = 'ananya' | 'ravi'

export interface Turn {
  id: string
  timestamp: string
  speaker: string
  text: string
}

export interface Meeting {
  sizeBytes?: number
  id: string
  revisionId: string
  title: string
  date: string
  source: string
  synthetic: boolean
  searchStatus: 'demo' | 'preview'
  turns: Turn[]
  owner?: Identity
}

export interface Citation {
  meetingId: string
  revisionId: string
  turnId: string
}

export interface Claim {
  text: string
  citations: Citation[]
  unresolved?: boolean
}

export interface Answer {
  claims: Claim[]
  limited?: boolean
}

export interface Message {
  id: string
  role: 'user' | 'assistant'
  text?: string
  answer?: Answer
  meetingIds: string[]
  failed?: boolean
  retryQuestion?: string
}

export interface EvidenceSource {
  meeting: Meeting
  turnId: string | null
}
