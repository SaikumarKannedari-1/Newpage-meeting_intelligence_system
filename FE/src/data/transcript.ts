import type { Turn } from './types'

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
  if (file.size > 5 * 1024 * 1024)
    throw new Error('This file exceeds 5 MB. Split it into smaller .txt transcripts and try again.')
  return parseTranscript(await file.text(), crypto.randomUUID())
}
