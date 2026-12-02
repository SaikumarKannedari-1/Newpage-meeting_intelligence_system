import type { Citation, EvidenceSource, Identity, Meeting } from './types'
import { isAttachmentStatus } from './ingestionApi'
import type { ExtractedFile } from './conversationsApi'

const meetings = new Map<string, Meeting>()

/** Cache uploaded transcript identities for evidence navigation; authorization belongs to the API. */
export const meetingStore = {
  /** Restore only attachments belonging to this browser's active identity. */
  restoreMeetings(identity: Identity, saved: Meeting[]) {
    saved
      .filter((meeting) => meeting.owner === identity)
      .forEach((meeting) => meetings.set(meeting.id, meeting))
  },
  /** Resolve the exact meeting revision and turn without using timestamps as identifiers. */
  async openEvidence(identity: Identity, citation: Citation, conversationId?: string): Promise<EvidenceSource> {
    const meeting = meetings.get(citation.meetingId)
    if (
      !meeting ||
      meeting.owner !== identity ||
      meeting.revisionId !== citation.revisionId ||
      !meeting.turns.some((turn) => turn.id === citation.turnId)
    )
      throw new Error(
        'The service could not retrieve this meeting or cited revision. This source is unavailable.',
      )
    if (!conversationId) throw new Error('The conversation for this source is unavailable.')
    const query = new URLSearchParams({ revisionId: citation.revisionId, turnId: citation.turnId })
    let response: Response
    try {
      response = await fetch(`/api/conversations/${encodeURIComponent(conversationId)}/files/${encodeURIComponent(citation.meetingId)}?${query}`, { signal: AbortSignal.timeout(15000) })
    } catch {
      throw new Error('The service could not retrieve this meeting. Check the connection and retry.')
    }
    const data = await response.json().catch(() => null)
    const file = data as ExtractedFile
    if (!response.ok || !isAttachmentStatus(data) || file?.id !== meeting.id || file?.conversationId !== conversationId || file?.revisionId !== citation.revisionId || !Array.isArray(file?.turns) || !file.turns.some((turn) => turn.id === citation.turnId))
      throw new Error('The cited meeting, revision or turn is no longer available.')
    return { meeting: { ...meeting, turns: file.turns, ingestionStatus: file.ingestionStatus, ingestionUpdatedAt: file.ingestionUpdatedAt, ingestionError: file.ingestionError, searchStatus: file.searchStatus }, turnId: citation.turnId }
  },
}
