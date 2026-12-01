import type { Meeting } from './types'

export const exampleQuestion =
  'What changed about the pilot launch, who owns the follow-up, and when is it due?'
export const supportedQuestions = [
  exampleQuestion,
  'What was agreed on Monday?',
  'Who owns the revised plan?',
]

export const seedMeetings: Meeting[] = [
  {
    id: 'pilot-wednesday',
    revisionId: 'pilot-wednesday-r1',
    title: 'Pilot follow-up',
    date: '2026-02-25',
    source: 'pilot-follow-up.txt',
    synthetic: true,
    searchStatus: 'demo',
    turns: [
      {
        id: 'wed-opening',
        timestamp: '13:40',
        speaker: 'Dev',
        text: 'Let’s revisit the pilot plan after the readiness review.',
      },
      {
        id: 'wed-review',
        timestamp: '13:55',
        speaker: 'Priya',
        text: 'The review raised a few open questions. We need to update the plan before moving forward.',
      },
      {
        id: 'wed-cancel',
        timestamp: '14:08',
        speaker: 'Dev',
        text: 'Friday is off. We haven’t agreed a new launch date.',
      },
      {
        id: 'wed-owner',
        timestamp: '14:09',
        speaker: 'Priya',
        text: 'I’ll send the revised plan.',
      },
      {
        id: 'wed-same-time',
        timestamp: '14:09',
        speaker: 'Dev',
        text: 'Please include the open questions from the review.',
      },
      {
        id: 'wed-timing',
        timestamp: '14:10',
        speaker: 'Dev',
        text: 'Thanks. We’ll confirm timing after the review.',
      },
      {
        id: 'wed-close',
        timestamp: '14:25',
        speaker: 'Priya',
        text: 'Understood. I’ll keep the revised plan focused on the review findings.',
      },
    ],
  },
  {
    id: 'pilot-monday',
    revisionId: 'pilot-monday-r1',
    title: 'Pilot planning',
    date: '2026-02-23',
    source: 'pilot-planning.txt',
    synthetic: true,
    searchStatus: 'demo',
    turns: [
      {
        id: 'mon-opening',
        timestamp: '09:00',
        speaker: 'Priya',
        text: 'Let’s align on the pilot launch and team availability.',
      },
      {
        id: 'mon-readiness',
        timestamp: '09:05',
        speaker: 'Ravi',
        text: 'The pilot team is ready for the next stage.',
      },
      {
        id: 'mon-agreement',
        timestamp: '09:12',
        speaker: 'Priya',
        text: 'We agreed to launch the pilot on Friday.',
      },
      {
        id: 'mon-availability',
        timestamp: '09:13',
        speaker: 'Ravi',
        text: 'I’ll keep the pilot team available.',
      },
      {
        id: 'mon-close',
        timestamp: '09:18',
        speaker: 'Priya',
        text: 'Thanks. We’ll revisit the plan at the follow-up.',
      },
    ],
  },
]

/** Format calendar dates locally without shifting a date-only value across time zones. */
export function formatMeetingDate(date: string, weekday: 'short' | 'long' = 'short'): string {
  return new Intl.DateTimeFormat('en-US', { weekday, month: 'short', day: 'numeric' }).format(
    new Date(`${date}T12:00:00`),
  )
}

/** Return a short, locale-independent citation day from a meeting's date. */
export function citationDay(date: string): string {
  return new Intl.DateTimeFormat('en-US', { weekday: 'short' }).format(new Date(`${date}T12:00:00`))
}
