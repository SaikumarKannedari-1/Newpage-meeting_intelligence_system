import { useEffect, useRef, useState } from 'react'
import type { AttachmentStatus } from './types'
import { fetchAttachmentStatuses, retryAttachment } from './ingestionApi'

/** Poll active work and scope all asynchronous results to their original conversation. */
export function useTranscriptStatus(sessionId: string | undefined, meetingIds: string[]) {
  const ids = [...meetingIds].sort().join(',')
  const key = `${sessionId ?? ''}:${ids}`
  const currentKey = useRef(key)
  useEffect(() => { currentKey.current = key }, [key])
  const [epoch, setEpoch] = useState(0)
  const [snapshot, setSnapshot] = useState<{ key: string; files: AttachmentStatus[]; error: string }>({ key: '', files: [], error: '' })
  const [retrying, setRetrying] = useState<{ key: string; id: string } | null>(null)
  useEffect(() => {
    if (!sessionId || !ids) return
    const controller = new AbortController()
    let timer: number | undefined
    /** Recheck transient jobs or outages while keeping previously known states available. */
    async function poll() {
      try {
        const files = (await fetchAttachmentStatuses(sessionId!, controller.signal)).filter((item) => ids.split(',').includes(item.id))
        if (controller.signal.aborted) return
        setSnapshot({ key, files, error: '' })
        if (files.some((item) => item.ingestionStatus === 'pending' || item.ingestionStatus === 'indexing')) timer = window.setTimeout(poll, 1500)
      } catch (error) {
        if (controller.signal.aborted) return
        setSnapshot((previous) => ({ key, files: previous.key === key ? previous.files : [], error: error instanceof Error ? error.message : 'Indexing status is unavailable.' }))
        timer = window.setTimeout(poll, 4000)
      }
    }
    void poll()
    return () => { controller.abort(); window.clearTimeout(timer) }
  }, [sessionId, ids, key, epoch])

  /** Keep retry failures visible and resume polling after the backend accepts the same meeting. */
  async function retry(id: string) {
    if (!sessionId || !meetingIds.includes(id) || retrying?.key === key) return
    const controller = new AbortController()
    setRetrying({ key, id })
    try {
      const file = await retryAttachment(sessionId, id, controller.signal)
      if (currentKey.current !== key) return
      setSnapshot((previous) => ({ key, files: [...(previous.key === key ? previous.files.filter((item) => item.id !== id) : []), file], error: '' }))
      setEpoch((value) => value + 1)
    } catch (error) {
      if (currentKey.current !== key) return
      setSnapshot((previous) => ({ key, files: previous.key === key ? previous.files : [], error: error instanceof Error ? error.message : 'The transcript could not be queued for retry.' }))
      setEpoch((value) => value + 1)
    } finally { setRetrying((current) => current?.key === key ? null : current) }
  }
  return { statuses: snapshot.key === key ? snapshot.files : [], error: snapshot.key === key ? snapshot.error : '',
    retrying: retrying?.key === key ? retrying.id : null, retry, refresh: () => setEpoch((value) => value + 1) }
}
