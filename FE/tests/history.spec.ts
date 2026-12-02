import { expect, test, type Page } from '@playwright/test'

/** Open the history drawer only when the responsive sidebar is hidden. */
async function openHistory(page: Page) {
  const trigger = page.getByRole('button', { name: 'Open conversation history', exact: true })
  if (await trigger.isVisible()) await trigger.click()
}

/** Wait for the browser's asynchronous history write before exercising a full reload. */
async function savedDraft(page: Page): Promise<string | undefined> {
  return page.evaluate(
    () =>
      new Promise((resolve, reject) => {
        const opening = indexedDB.open('meeting-intelligence-history', 1)
        opening.onerror = () => reject(opening.error)
        opening.onsuccess = () => {
          const request = opening.result
            .transaction('conversations', 'readonly')
            .objectStore('conversations')
            .getAll()
          request.onsuccess = () => {
            resolve(
              request.result.find((entry) => entry.title === 'Who owns the revised plan?')?.draft,
            )
            opening.result.close()
          }
          request.onerror = () => {
            reject(request.error)
            opening.result.close()
          }
        }
      }),
  )
}

test('history restores messages, drafts, transcript IDs, and the existing Flask conversation', async ({
  page,
}) => {
  await page.goto('/')
  await expect(page.locator('.history-status')).toHaveCount(0)
  const composer = page.getByRole('textbox', { name: 'Ask about selected meetings' })
  await composer.fill('Draft for the sample meeting')
  await openHistory(page)
  await expect(page.getByRole('navigation', { name: 'Conversation history' })).toContainText(
    'Pilot launch changes',
  )
  await expect(
    page.locator('.history-content').getByRole('button', { name: 'Upload transcript' }),
  ).toHaveCount(0)
  await page.getByRole('button', { name: 'New conversation', exact: true }).click()
  await expect(composer).toBeEmpty()
  await expect(page.locator('.messages article')).toHaveCount(0)

  await page
    .locator('.composer')
    .getByRole('button', { name: 'Upload transcript', exact: true })
    .click()
  const dialog = page.getByRole('dialog', { name: 'Upload transcript' })
  await dialog.getByLabel('Transcript file').setInputFiles({
    name: 'design-review.txt',
    mimeType: 'text/plain',
    buffer: Buffer.from('[10:00] Alice: Review the layout.\n[10:00] Bob: I’ll share the notes.'),
  })
  await dialog.getByLabel('Meeting title', { exact: true }).fill('Design review')
  await dialog.getByLabel('Meeting date', { exact: true }).fill('2026-03-01')
  const created = page.waitForResponse(
    (response) =>
      response.request().method() === 'POST' && response.url().endsWith('/api/conversations'),
  )
  await dialog.getByRole('button', { name: 'Attach transcript', exact: true }).click()
  const backend = await (await created).json()
  await expect(page.locator('.attachment-card').filter({ hasText: 'Design review' })).toBeVisible()
  await page.getByRole('button', { name: 'Open Design review transcript' }).click()
  const turnIds = await page
    .locator('.transcript-turn')
    .evaluateAll((nodes) => nodes.map((node) => node.id))
  if (await page.locator('dialog[open]').count()) await page.keyboard.press('Escape')

  await composer.fill('Who owns the revised plan?')
  await page.getByRole('button', { name: 'Send question' }).click()
  await expect(page.locator('.save-status')).toHaveCount(0)
  await expect(page.locator('.message.assistant').last()).toContainText('Priya owns')
  await composer.fill('Review this next')

  await openHistory(page)
  await page.getByRole('textbox', { name: 'Search conversations' }).fill('no matching thread')
  await expect(page.getByRole('heading', { name: 'No matching conversations' })).toBeVisible()
  await page.getByRole('button', { name: 'Clear conversation search', exact: true }).click()
  await page
    .getByRole('navigation', { name: 'Conversation history' })
    .getByRole('button', { name: /Pilot launch changes/ })
    .click()
  await expect(composer).toHaveValue('Draft for the sample meeting')
  await page.getByRole('button', { name: 'Manage transcripts' }).click()
  await expect(page.getByRole('button', { name: 'Open Design review transcript' })).toHaveCount(0)
  await openHistory(page)
  await page
    .getByRole('navigation', { name: 'Conversation history' })
    .getByRole('button', { name: /Who owns the revised plan/ })
    .click()
  await expect(composer).toHaveValue('Review this next')
  await expect.poll(() => savedDraft(page)).toBe('Review this next')

  await page.reload()
  await expect(composer).toHaveValue('Review this next')
  await expect(page.locator('.message.assistant').last()).toContainText('Priya owns')
  await page.getByRole('button', { name: 'Open Design review transcript' }).click()
  expect(
    await page.locator('.transcript-turn').evaluateAll((nodes) => nodes.map((node) => node.id)),
  ).toEqual(turnIds)
  if (await page.locator('dialog[open]').count()) await page.keyboard.press('Escape')
  const append = page.waitForResponse(
    (response) =>
      response.request().method() === 'POST' &&
      response.url().endsWith(`/api/conversations/${backend.id}/messages`),
  )
  await composer.fill('What was agreed on Monday?')
  await page.getByRole('button', { name: 'Send question' }).click()
  expect((await append).status()).toBe(201)
  const stored = await (await page.request.get(`/api/conversations/${backend.id}`)).json()
  expect(stored.messages).toHaveLength(2)
})
