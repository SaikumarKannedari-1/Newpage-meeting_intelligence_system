import { expect, test } from '@playwright/test'
import { randomUUID } from 'node:crypto'

/** Upload through the real route while the test-owned worker runs the production LangGraph flow. */
async function attach(page: import('@playwright/test').Page, filename: string, text: string) {
  await page.getByRole('button', { name: 'Upload transcript', exact: true }).click()
  const dialog = page.getByRole('dialog', { name: 'Upload transcript' })
  await dialog.getByLabel('Transcript file').setInputFiles({ name: filename, mimeType: 'text/plain', buffer: Buffer.from(text) })
  const saved = page.waitForResponse((response) => response.url().endsWith('/api/conversations') && response.request().method() === 'POST')
  await dialog.getByRole('button', { name: 'Attach transcript' }).click()
  const result = await (await saved).json()
  await expect(dialog).not.toBeVisible()
  return result as { id: string; files: Array<{ id: string }> }
}

test('uploaded transcript becomes indexed, survives refresh, and opens evidence without losing the draft', async ({ page }) => {
  await page.goto('/')
  const result = await attach(page, 'indexed-review.txt', '[14:09] Isha: I will send the revised plan.')
  const card = page.locator('.attachment-card').filter({ hasText: 'indexed review' })
  await expect(card.getByRole('status')).toContainText('Ready · transcript indexed', { timeout: 15000 })
  const state = await (await page.request.get(`/api/conversations/${result.id}/files/status`)).json()
  expect(state.files[0].ingestionStatus).toBe('ready')
  await page.getByLabel('Ask about selected meetings').fill('Keep this draft')
  await page.getByRole('button', { name: 'Open indexed review transcript' }).click()
  await expect(page.locator('.evidence-content')).toContainText('I will send the revised plan.')
  if (await page.getByRole('dialog', { name: 'Meeting evidence' }).isVisible()) await page.keyboard.press('Escape')
  await expect(page.getByLabel('Ask about selected meetings')).toHaveValue('Keep this draft')
  await expect.poll(() => page.evaluate(() => new Promise<boolean>((resolve) => {
    const opening = indexedDB.open('meeting-intelligence-history', 1)
    opening.onsuccess = () => {
      const database = opening.result
      const request = database.transaction('conversations', 'readonly').objectStore('conversations').getAll()
      request.onsuccess = () => { resolve(request.result.some((entry: { draft: string }) => entry.draft === 'Keep this draft')); database.close() }
      request.onerror = () => { resolve(false); database.close() }
    }
    opening.onerror = () => resolve(false)
  }))).toBe(true)
  await page.reload()
  await expect(page.locator('.attachment-card').getByRole('status')).toContainText('Ready · transcript indexed')
  await expect(page.getByLabel('Ask about selected meetings')).toHaveValue('Keep this draft')
})

test('failed indexing retries the same attachment and becomes ready without creating a chat exchange', async ({ page }) => {
  await page.goto('/')
  const result = await attach(page, 'retry-indexing.txt', `[14:09] Isha: SYNTHETIC_RETRY_ONCE ${randomUUID()}. Send the revised plan.`)
  const card = page.locator('.attachment-card')
  await expect(card.getByRole('status')).toContainText('Indexing failed', { timeout: 15000 })
  await expect(card).toContainText('Synthetic embedding request failed')
  await card.getByRole('button', { name: 'Retry indexing retry indexing' }).click()
  await expect(card.getByRole('status')).toContainText('Ready · transcript indexed', { timeout: 15000 })
  const files = await (await page.request.get(`/api/conversations/${result.id}/files`)).json()
  expect(files.files).toHaveLength(1)
  expect(files.files[0].id).toBe(result.files[0].id)
  expect((await (await page.request.get(`/api/conversations/${result.id}`)).json()).messages).toHaveLength(0)
})

test('a status service outage stays distinct from a failed job and refresh recovers', async ({ page }) => {
  await page.goto('/')
  await page.route('**/files/status', (route) => route.fulfill({ status: 503, contentType: 'application/json',
    body: JSON.stringify({ error: { message: 'Synthetic status service is unavailable. Last known status is shown.' } }) }))
  await attach(page, 'status-outage.txt', '[00:01] Dev: The source remains readable.')
  await expect(page.getByRole('alert')).toContainText('Synthetic status service is unavailable')
  await expect(page.getByRole('button', { name: /Retry indexing/ })).toHaveCount(0)
  await page.unroute('**/files/status')
  await page.getByRole('button', { name: 'Refresh indexing status' }).click()
  await expect(page.locator('.attachment-card').getByRole('status')).toContainText('Ready · transcript indexed', { timeout: 15000 })
})

test('a late status response cannot reintroduce attachments after switching identities', async ({ page }) => {
  await page.goto('/')
  let release!: () => void
  let received!: () => void
  const waiting = new Promise<void>((resolve) => { received = resolve })
  const gate = new Promise<void>((resolve) => { release = resolve })
  await page.route('**/files/status', async (route) => {
    received()
    await gate
    try { await route.continue() } catch { /* The old request is correctly aborted when its conversation closes. */ }
  })
  await attach(page, 'restricted-status.txt', '[00:01] Isha: Only this browser identity.')
  await waiting
  await page.getByRole('combobox', { name: 'View as' }).selectOption('ravi')
  release()
  await expect(page.locator('.attachment-card')).toHaveCount(0)
  await expect(page.getByLabel('Ask about selected meetings')).toHaveValue('')
  await expect(page.getByText('restricted status', { exact: true })).toHaveCount(0)
})
