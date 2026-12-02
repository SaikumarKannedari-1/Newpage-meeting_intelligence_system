import type { Turn } from './types'

export const MAX_TRANSCRIPT_FILES = 10
export const MAX_TRANSCRIPT_BYTES = 15 * 1024 * 1024

/** Parse bracketed or bare timestamps followed by a speaker label and spoken text. */
export function parseTranscript(content: string, revisionId: string): Turn[] {
  const turns: Turn[] = []
  for (const [index, line] of content
    .replace(/^\uFEFF/, '')
    .split(/\r?\n/)
    .entries()) {
    if (!line.trim()) continue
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
    turns.push({ id: `${revisionId}-line-${index + 1}`, timestamp, speaker, text })
  }
  if (!turns.length)
    throw new Error('This file is empty. Add a turn such as [09:12] Priya: Let’s review the pilot.')
  return turns
}

/** Read only small plain-text transcript files, with useful validation before parsing. */
export async function previewTranscript(file: File): Promise<Turn[]> {
  if (!/\.txt$/i.test(file.name))
    throw new Error('Choose a .txt file. Export your transcript as plain text and try again.')
  if (file.size > MAX_TRANSCRIPT_BYTES)
    throw new Error('A conversation can contain at most 15 MB of transcript files.')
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
