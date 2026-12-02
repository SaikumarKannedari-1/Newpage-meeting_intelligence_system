import { exampleQuestion, seedMeetings, supportedQuestions } from './seed'
import type { Answer, Citation, Claim, EvidenceSource, Identity, Meeting, Turn } from './types'

export interface ImportInput {
  title: string
  date: string
  source: string
  turns: Turn[]
}
export interface MeetingAdapter {
  listMeetings(identity: Identity): Meeting[]
  restoreMeetings(identity: Identity, saved: Meeting[]): void
  importTranscript(identity: Identity, input: ImportInput): Promise<Meeting>
  ask(
    identity: Identity,
    meetingIds: string[],
    question: string,
    simulateFailure?: boolean,
  ): Promise<Answer>
  openEvidence(
    identity: Identity,
    citation: Citation,
    simulateUnavailable?: boolean,
  ): Promise<EvidenceSource>
}

/** Limit local matching to the declared questions rather than guessing intent from isolated words. */
function normalize(question: string) {
  return question
    .toLowerCase()
    .replace(/[?.,!]/g, '')
    .replace(/\s+/g, ' ')
    .trim()
}

/** Build only claims supported by the selected, accessible synthetic meetings. */
export function demoAnswer(meetings: Meeting[], question: string): Answer {
  const monday = meetings.find((meeting) => meeting.id === 'pilot-monday')
  const wednesday = meetings.find((meeting) => meeting.id === 'pilot-wednesday')
  const index = supportedQuestions.findIndex(
    (supported) => normalize(supported) === normalize(question),
  )
  if (index < 0)
    return {
      limited: true,
      claims: [
        {
          text: 'This local demo supports the three questions shown below. It does not generate answers to other questions. Choose a supported question to inspect its evidence.',
          citations: [],
        },
      ],
    }
  if (!monday && !wednesday)
    return {
      limited: true,
      claims: [
        {
          text: 'The selected transcripts are available for preview only. AI search is not connected, so this demo cannot answer from these files. Open a transcript to read it.',
          citations: [],
        },
      ],
    }
  const claims: Claim[] = []
  /** Attach meeting and revision identity to every source reference. */
  function cite(meeting: Meeting, turnId: string): Citation {
    return { meetingId: meeting.id, revisionId: meeting.revisionId, turnId }
  }
  if (index === 0) {
    if (monday && wednesday)
      claims.push({
        text: 'The Friday pilot launch was agreed on Monday and cancelled on Wednesday.',
        citations: [cite(monday, 'mon-agreement'), cite(wednesday, 'wed-cancel')],
      })
    else if (monday)
      claims.push({
        text: 'The team agreed to launch the pilot on Friday. The selected meeting contains no later change to that agreement.',
        citations: [cite(monday, 'mon-agreement')],
      })
    else if (wednesday)
      claims.push({
        text: 'The Friday pilot launch was cancelled.',
        citations: [cite(wednesday, 'wed-cancel')],
      })
  }
  if (index === 1) {
    if (monday)
      claims.push(
        {
          text: 'The team agreed to launch the pilot on Friday.',
          citations: [cite(monday, 'mon-agreement')],
        },
        {
          text: 'Ravi committed to keeping the pilot team available.',
          citations: [cite(monday, 'mon-availability')],
        },
      )
    else
      claims.push({
        text: 'Monday’s meeting is not included in this question. Select it to see what was agreed there.',
        citations: [],
        unresolved: true,
      })
  }
  if (index === 0 || index === 2) {
    if (wednesday)
      claims.push({
        text: 'Priya owns sending the revised plan.',
        citations: [cite(wednesday, 'wed-owner')],
      })
    else
      claims.push({
        text: 'No owner for sending a revised plan was recorded in the selected meeting.',
        citations: [],
        unresolved: true,
      })
    if (index === 0 && wednesday)
      claims.push({
        text: 'The replacement launch date remains unconfirmed.',
        citations: [cite(wednesday, 'wed-cancel')],
        unresolved: true,
      })
    if (index === 0)
      claims.push({
        text: `No deadline for sending the revised plan was recorded in the selected ${meetings.length === 1 ? 'meeting' : 'meetings'}. This is separate from the launch date.`,
        citations: [],
        unresolved: true,
      })
  }
  if (meetings.some((meeting) => meeting.searchStatus === 'preview'))
    claims.push({
      text: 'Preview-only uploads were not used to produce this answer. Their AI search is not connected.',
      citations: [],
      unresolved: true,
    })
  return { claims }
}

/** Create a session-only adapter. Access checks here demonstrate UI behavior, not production security. */
function createDemoAdapter(): MeetingAdapter {
  const meetings = [...seedMeetings]
  /** Filter synthetic and uploaded meetings for the active simulated identity. */
  function listMeetings(identity: Identity) {
    return meetings.filter((meeting) =>
      meeting.synthetic
        ? identity === 'ananya' || meeting.id === 'pilot-monday'
        : meeting.owner === identity,
    )
  }
  return {
    listMeetings,
    /** Restore saved local attachments with their original turn identities intact. */
    restoreMeetings(identity, saved) {
      for (const meeting of saved) {
        if (
          !meeting.synthetic &&
          meeting.owner === identity &&
          !meetings.some((item) => item.id === meeting.id)
        )
          meetings.push(meeting)
      }
    },
    /** Import already parsed text without claiming that an AI index has been created. */
    async importTranscript(identity, input) {
      const id = crypto.randomUUID()
      const revisionId = `${id}-r1`
      const meeting: Meeting = {
        ...input,
        id,
        revisionId,
        turns: input.turns.map((turn, index) => ({ ...turn, id: `${revisionId}-turn-${index}` })),
        synthetic: false,
        searchStatus: 'preview',
        owner: identity,
      }
      meetings.push(meeting)
      return meeting
    },
    /** Return deterministic sample claims after checking the selected meeting scope. */
    async ask(identity, meetingIds, question, simulateFailure = false) {
      await new Promise((resolve) => setTimeout(resolve, 280))
      if (simulateFailure)
        throw new Error(
          'The service could not complete this request. Your question is saved. Try again.',
        )
      const allowed = listMeetings(identity)
      const selected = allowed.filter((meeting) => meetingIds.includes(meeting.id))
      if (selected.length !== meetingIds.length)
        throw new Error(
          'One of the selected meetings is no longer available. Update your selection and try again.',
        )
      if (!selected.length)
        return {
          limited: true,
          claims: [
            { text: 'Select at least one meeting before asking a question.', citations: [] },
          ],
        }
      return demoAnswer(selected, question)
    },
    /** Resolve the complete citation tuple so repeated timestamps never select a different turn. */
    async openEvidence(identity, citation, simulateUnavailable = false) {
      const meeting = listMeetings(identity).find(
        (item) => item.id === citation.meetingId && item.revisionId === citation.revisionId,
      )
      if (
        simulateUnavailable ||
        !meeting ||
        !meeting.turns.some((turn) => turn.id === citation.turnId)
      )
        throw new Error(
          'The service could not retrieve this meeting or cited revision. This source is unavailable; it does not mean the meeting recorded no decision.',
        )
      return { meeting, turnId: citation.turnId }
    },
  }
}

export const meetingAdapter = createDemoAdapter()
export const initialAnswer = demoAnswer(seedMeetings, exampleQuestion)
