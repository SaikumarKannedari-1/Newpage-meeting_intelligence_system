import type { TranscriptUpload } from './conversationsApi'
import type { Turn } from './types'

export interface UploadDraft extends TranscriptUpload {
  turns: Turn[]
}

/** Open a separate draft store without changing the existing conversation history database version. */
async function openDrafts(): Promise<IDBDatabase> {
  return new Promise((resolve, reject) => {
    const request = indexedDB.open('meeting-intelligence-upload-drafts', 1)
    request.onupgradeneeded = () => request.result.createObjectStore('drafts')
    request.onsuccess = () => resolve(request.result)
    request.onerror = () =>
      reject(
        new Error(
          'Upload retry details could not be stored on this device. No new request was sent.',
        ),
      )
    request.onblocked = () =>
      reject(new Error('Close other app tabs and retry storing upload details.'))
  })
}

/** Persist original selected files and their immutable request IDs before the first HTTP attempt. */
export async function saveUploadDraft(sessionId: string, files: UploadDraft[]): Promise<void> {
  const db = await openDrafts()
  try {
    await new Promise<void>((resolve, reject) => {
      const transaction = db.transaction('drafts', 'readwrite')
      transaction.objectStore('drafts').put(
        files.map(({ file, ...metadata }) => ({
          ...metadata,
          blob: file,
          name: file.name,
          type: file.type,
          lastModified: file.lastModified,
        })),
        sessionId,
      )
      transaction.oncomplete = () => resolve()
      transaction.onerror = () =>
        reject(new Error('Upload retry details could not be saved. No new request was sent.'))
      transaction.onabort = () =>
        reject(new Error('Upload retry details could not be saved. No new request was sent.'))
    })
  } finally {
    db.close()
  }
}

/** Restore a failed or unconfirmed selection with the same IDs, metadata, and original file bytes. */
export async function readUploadDraft(sessionId: string): Promise<UploadDraft[]> {
  const db = await openDrafts()
  try {
    return await new Promise((resolve, reject) => {
      const request = db.transaction('drafts').objectStore('drafts').get(sessionId)
      request.onsuccess = () =>
        resolve(
          (request.result ?? []).map(
            (
              item: Omit<UploadDraft, 'file'> & {
                blob: Blob
                name: string
                type: string
                lastModified: number
              },
            ) => ({
              title: item.title,
              date: item.date,
              uploadRequestId: item.uploadRequestId,
              turns: item.turns,
              file: new File([item.blob], item.name, {
                type: item.type,
                lastModified: item.lastModified,
              }),
            }),
          ),
        )
      request.onerror = () =>
        reject(new Error('The previous upload selection could not be restored.'))
    })
  } finally {
    db.close()
  }
}

/** Remove retry data only after the backend has acknowledged the upload. */
export async function clearUploadDraft(sessionId: string): Promise<void> {
  const db = await openDrafts()
  try {
    await new Promise<void>((resolve, reject) => {
      const transaction = db.transaction('drafts', 'readwrite')
      transaction.objectStore('drafts').delete(sessionId)
      transaction.oncomplete = () => resolve()
      transaction.onerror = () => reject(transaction.error)
      transaction.onabort = () => reject(transaction.error)
    })
  } finally {
    db.close()
  }
}
