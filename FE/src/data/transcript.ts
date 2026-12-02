import type { Turn } from './types'

export const MAX_TRANSCRIPT_FILES = 10
export const MAX_TRANSCRIPT_BYTES = 15 * 1024 * 1024

/** Parse timestamped turns while retaining source positions and optional section headings. */
export function parseTranscript(content: string, revisionId: string): Turn[] {
  const turns: Turn[] = []
  for (const [index, line] of content
    .replace(/^\uFEFF/, '')
    .split(/\r\n|\r|\n/)
    .entries()) {
    if (!line.trim()) continue
    if (/^#{1,6}\s+\S/.test(line.trim())) continue
    const match = line
      .trim()
      .match(
        /^(?:\[(\d{2,}:\d{2}(?::\d{2})?)\]|(\d{2,}:\d{2}(?::\d{2})?))\s+([^:—[\]]+?)\s*(?::|—)\s*(.+)$/,
      )
    if (!match)
      throw new Error(
        `Line ${index + 1}: use [09:12] Priya: Meeting text. Each nonempty line needs a timestamp, speaker, and text.`,
      )
    const timestamp = match[1] || match[2]
    if (
      timestamp
        .split(':')
        .slice(1)
        .some((part) => Number(part) > 59)
    )
      throw new Error(
        `Line ${index + 1}: “${timestamp}” is invalid. Use MM:SS or HH:MM:SS with seconds (and hours-format minutes) from 00 to 59.`,
      )
    const speaker = match[3].trim()
    const text = match[4].trim()
    if (!speaker || !text)
      throw new Error(`Line ${index + 1}: include a speaker name and spoken text.`)
    turns.push({ id: `${revisionId}-line-${index + 1}`, timestamp, speaker, text,
      lineNumber: index + 1, endLineNumber: index + 1, originalTimestamp: timestamp })
  }
  if (!turns.length)
    throw new Error(
      'This file is empty. Add a turn such as [09:12] Priya: Let’s review the agenda.',
    )
  return turns
}

/** Validate TXT locally and request a non-persisting server preview for Teams document formats. */
export async function previewTranscript(file: File): Promise<Turn[]> {
  if (!/\.(txt|docx|vtt|vdt)$/i.test(file.name))
    throw new Error('Choose a .txt, .docx, or .vtt transcript (.vdt must contain WebVTT captions).')
  if (file.size > MAX_TRANSCRIPT_BYTES)
    throw new Error('A conversation can contain at most 15 MB of transcript files.')
  if (!/\.txt$/i.test(file.name)) return previewTeamsTranscript(file)
  let text: string
  try {
    text = new TextDecoder('utf-8', { fatal: true }).decode(await file.arrayBuffer())
  } catch {
    throw new Error('Save this file as UTF-8 plain text and upload it again.')
  }
  for (const character of text) {
    if (character.charCodeAt(0) < 32 && !'\t\r\n'.includes(character))
      throw new Error('Binary/control characters are not allowed. Use UTF-8 plain text.')
  }
  return parseTranscript(text, crypto.randomUUID())
}

/** Extract a Teams file for review without creating a conversation or saving an attachment. */
async function previewTeamsTranscript(file: File): Promise<Turn[]> {
  const body = new FormData()
  body.append('files', file)
  let response: Response
  try {
    response = await fetch('/api/conversations/files/preview', {
      method: 'POST',
      body,
      signal: AbortSignal.timeout(60000),
    })
  } catch {
    throw new Error('Transcript preview is unavailable. Check that Flask is running and try again.')
  }
  const result = await response.json().catch(() => null)
  if (!response.ok)
    throw new Error(
      typeof result?.error?.message === 'string'
        ? result.error.message
        : 'This transcript could not be extracted. Download it again from Teams.',
    )
  const turns = result?.files?.[0]?.turns
  if (
    !Array.isArray(turns) ||
    !turns.length ||
    !turns.every(
      (turn) =>
        turn &&
        ['id', 'timestamp', 'speaker', 'text'].every((key) => typeof turn[key] === 'string'),
    )
  )
    throw new Error('The preview service returned an invalid transcript response.')
  return turns
}
