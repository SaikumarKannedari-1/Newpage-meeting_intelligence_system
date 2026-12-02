/** Format calendar dates without shifting date-only values across time zones. */
export function formatMeetingDate(date: string, weekday: 'short' | 'long' = 'short'): string {
  return new Intl.DateTimeFormat('en-US', { weekday, month: 'short', day: 'numeric' }).format(
    new Date(`${date}T12:00:00`),
  )
}

/** Return the calendar day used in a compact citation. */
export function citationDay(date: string): string {
  return new Intl.DateTimeFormat('en-US', { weekday: 'short' }).format(new Date(`${date}T12:00:00`))
}
