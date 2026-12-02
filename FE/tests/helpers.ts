import { expect, type Page } from '@playwright/test'

/** Reveal conversation history on mobile. */
export async function openHistory(page: Page) {
  const trigger = page.getByRole('button', { name: 'Open conversation history', exact: true })
  if (await trigger.isVisible()) await trigger.click()
}

/** Close evidence or history using its keyboard interaction. */
export async function closeDrawer(page: Page) {
  if (await page.locator('dialog[open]').count()) await page.keyboard.press('Escape')
}

/** Confirm a real TXT upload and return its persisted conversation and file IDs. */
export async function uploadText(
  page: Page,
  title = 'Design review',
  text = '[10:00] Alice: Review the layout.\n[10:00] Bob: I will share the notes.',
  date = '2026-12-02',
) {
  await page.getByRole('button', { name: 'Upload transcript', exact: true }).click()
  const dialog = page.getByRole('dialog', { name: 'Upload transcript' })
  await dialog
    .getByLabel('Transcript file')
    .setInputFiles({ name: 'design-review.txt', mimeType: 'text/plain', buffer: Buffer.from(text) })
  await dialog.getByLabel('Meeting title', { exact: true }).fill(title)
  await dialog.getByLabel('Meeting date', { exact: true }).fill(date)
  const creating = page.waitForResponse(
    (response) =>
      response.request().method() === 'POST' && response.url().endsWith('/api/conversations'),
  )
  await dialog.getByRole('button', { name: 'Attach transcript' }).click()
  const response = await creating
  expect(response.status()).toBe(201)
  await expect(dialog).not.toBeVisible()
  return response.json()
}

/** Ask through the real agent route and wait until its answer or failure has rendered. */
export async function ask(page: Page, question: string) {
  const saving = page.waitForResponse(
    (response) => response.request().method() === 'POST' && response.url().endsWith('/messages'),
  )
  await page.getByRole('textbox', { name: 'Ask about selected meetings' }).fill(question)
  await page.getByRole('button', { name: 'Send question' }).click()
  const response = await saving
  await expect(page.locator('.messages')).toHaveAttribute('aria-busy', 'false')
  await expect(page.locator('.message.assistant').last()).toBeVisible()
  return response
}
