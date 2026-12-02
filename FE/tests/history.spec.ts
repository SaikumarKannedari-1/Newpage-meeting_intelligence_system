import { expect, test } from '@playwright/test'
import { ask, closeDrawer, openHistory, uploadText } from './helpers'

test('history restores drafts, uploaded turn IDs, and the API conversation after refresh', async ({
  page,
}) => {
  await page.goto('/')
  const first = await uploadText(page)
  await ask(page, 'Who will share the notes?')
  const composer = page.getByRole('textbox', { name: 'Ask about selected meetings' })
  await composer.fill('Review this next')
  await expect
    .poll(() =>
      page.evaluate(
        () =>
          new Promise((resolve) => {
            const opening = indexedDB.open('meeting-intelligence-history', 1)
            opening.onsuccess = () => {
              const request = opening.result
                .transaction('conversations', 'readonly')
                .objectStore('conversations')
                .getAll()
              request.onsuccess = () => {
                resolve(request.result.some((entry) => entry.draft === 'Review this next'))
                opening.result.close()
              }
            }
          }),
      ),
    )
    .toBe(true)
  await openHistory(page)
  await page.getByRole('button', { name: 'New conversation', exact: true }).click()
  await expect(composer).toBeEmpty()
  await expect(page.locator('.attachment-card')).toHaveCount(0)
  await uploadText(page, 'Delivery review')
  await openHistory(page)
  await page.getByRole('textbox', { name: 'Search conversations' }).fill('no matching thread')
  await expect(page.getByRole('heading', { name: 'No matching conversations' })).toBeVisible()
  await page.getByRole('button', { name: 'Clear conversation search' }).click()
  await page
    .getByRole('navigation', { name: 'Conversation history' })
    .getByRole('button', { name: /Who will share the notes/ })
    .click()
  await expect(composer).toHaveValue('Review this next')
  await expect(page.locator('.attachment-card')).toHaveCount(1)
  await page.reload()
  await expect(composer).toHaveValue('Review this next')
  await page.getByRole('button', { name: 'Open Design review transcript' }).click()
  expect(
    await page.locator('.transcript-turn').evaluateAll((nodes) => nodes.map((node) => node.id)),
  ).toEqual(first.files[0].turns.map((turn: { id: string }) => 'turn-' + turn.id))
  await closeDrawer(page)
  const response = await ask(page, 'What was reviewed?')
  expect(response.url()).toContain('/api/conversations/' + first.id + '/messages')
  expect(
    (await (await page.request.get('/api/conversations/' + first.id)).json()).messages,
  ).toHaveLength(4)
})

test('legacy generated examples are removed while owned uploads survive', async ({ page }) => {
  await page.goto('/')
  const created = await uploadText(page)
  await expect
    .poll(() =>
      page.evaluate(
        () =>
          new Promise((resolve) => {
            const opening = indexedDB.open('meeting-intelligence-history', 1)
            opening.onsuccess = () => {
              const request = opening.result
                .transaction('conversations')
                .objectStore('conversations')
                .getAll()
              request.onsuccess = () => {
                resolve(request.result.some((entry) => entry.backendId))
                opening.result.close()
              }
            }
          }),
      ),
    )
    .toBe(true)
  await page.evaluate(async (backendId) => {
    const db = await new Promise<IDBDatabase>((resolve) => {
      const request = indexedDB.open('meeting-intelligence-history', 1)
      request.onsuccess = () => resolve(request.result)
    })
    const entries = await new Promise<Array<Record<string, unknown>>>((resolve) => {
      const request = db.transaction('conversations').objectStore('conversations').getAll()
      request.onsuccess = () => resolve(request.result)
    })
    const existing = entries.find((entry) => entry.backendId === backendId)!
    const transaction = db.transaction('conversations', 'readwrite')
    transaction
      .objectStore('conversations')
      .put({
        ...existing,
        title: 'Obsolete generated example',
        meetings: [...(existing.meetings as object[]), { id: 'legacy-meeting', synthetic: true }],
        selectedIds: ['legacy-meeting'],
        messages: [
          {
            id: 'legacy-answer',
            role: 'assistant',
            meetingIds: ['legacy-meeting'],
            answer: { claims: [{ text: 'Obsolete generated answer', citations: [] }] },
          },
        ],
        evidence: { meetingId: 'legacy-meeting', turnId: 'legacy-turn' },
      })
    await new Promise<void>((resolve) => {
      transaction.oncomplete = () => resolve()
    })
    db.close()
  }, created.id)
  await page.reload()
  await expect(page.getByRole('button', { name: 'Open Design review transcript' })).toBeVisible()
  await expect(page.locator('.messages article')).toHaveCount(0)
  await expect(page.locator('.app-shell')).not.toContainText('Obsolete generated')
})
