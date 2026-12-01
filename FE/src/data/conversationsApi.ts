export type SaveStatus = 'idle' | 'saving' | 'saved' | 'error'

interface SavedConversation {
  id: string
}

interface SavedMessage {
  id: string
  conversationId: string
  role: 'user'
  content: string
}

/** Send JSON to Flask through the same-origin /api proxy, with a bounded wait. */
async function postJson(path: string, body: object): Promise<unknown> {
  let response: Response
  try {
    response = await fetch(path, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
      signal: AbortSignal.timeout(8000),
    })
  } catch {
    throw new Error('Conversation API unavailable. Check that Flask is running, then retry saving.')
  }
  const data = await response.json().catch(() => null)
  if (!response.ok) {
    throw new Error(
      typeof data?.error?.message === 'string'
        ? data.error.message
        : 'Conversation API unavailable. Check that Flask is running, then retry saving.',
    )
  }
  return data
}

/** Create a server-side conversation when a user sends the first question in a thread. */
export async function createConversation(title: string): Promise<SavedConversation> {
  const data = await postJson('/api/conversations', { title })
  if (!data || typeof data !== 'object' || !('id' in data) || typeof data.id !== 'string') {
    throw new Error('The conversation API returned an invalid response. Retry saving.')
  }
  return { id: data.id }
}

/** Save a user message without requesting an assistant response or sending meeting content. */
export async function appendUserMessage(
  conversationId: string,
  content: string,
): Promise<SavedMessage> {
  const data = await postJson(`/api/conversations/${encodeURIComponent(conversationId)}/messages`, {
    content,
  })
  if (!data || typeof data !== 'object' || !('id' in data) || typeof data.id !== 'string') {
    throw new Error('The message API returned an invalid response. Retry saving.')
  }
  return data as SavedMessage
}

/** Serialize saves within one thread and retain its server ID across recoverable failures. */
export function createConversationSession() {
  let conversationId: string | null = null
  let queue: Promise<void> = Promise.resolve()
  return {
    /** Lazily create the conversation and append each submitted question in order. */
    saveMessage(content: string): Promise<void> {
      const pending = queue.then(async () => {
        if (!conversationId) {
          const conversation = await createConversation(Array.from(content).slice(0, 160).join(''))
          conversationId = conversation.id
        }
        await appendUserMessage(conversationId, content)
      })
      queue = pending.catch(() => undefined)
      return pending
    },
  }
}
