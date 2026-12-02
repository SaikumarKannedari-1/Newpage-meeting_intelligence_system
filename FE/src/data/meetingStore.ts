import type { Answer, Citation, EvidenceSource, Identity, Meeting } from './types'

const meetings = new Map<string, Meeting>()

/** Cache uploaded transcript identities for evidence navigation; authorization belongs to the API. */
export const meetingStore = {
  /** Restore only attachments belonging to this browser's active identity. */
  restoreMeetings(identity: Identity, saved: Meeting[]) {
    saved
      .filter((meeting) => meeting.owner === identity)
      .forEach((meeting) => meetings.set(meeting.id, meeting))
  },
  /** Explain the current service capability without inventing an answer or citing unrelated text. */
  async ask(identity: Identity, ids: string[]): Promise<Answer> {
    if (!ids.length || ids.some((id) => meetings.get(id)?.owner !== identity))
      throw new Error('Select an available transcript before asking a question.')
    return {
      limited: true,
      claims: [
        {
          text: 'AI answers are not connected yet. Your question can be saved, and the attached transcripts are available for reading and search.',
          citations: [],
        },
      ],
    }
  },
  /** Resolve the exact meeting revision and turn without using timestamps as identifiers. */
  async openEvidence(identity: Identity, citation: Citation): Promise<EvidenceSource> {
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
    return { meeting, turnId: citation.turnId }
  },
}
