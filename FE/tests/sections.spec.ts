import { expect, test } from '@playwright/test'

test('section headings preview and upload while turn IDs retain original line numbers', async ({ page }) => {
  await page.goto('/')
  await page.getByRole('button', { name: 'Upload transcript', exact: true }).click()
  const dialog = page.getByRole('dialog', { name: 'Upload transcript' })
  await dialog.getByLabel('Transcript file').setInputFiles({
    name: 'section-review.txt', mimeType: 'text/plain',
    buffer: Buffer.from('## Launch readiness\n[00:01] Isha: QA needs review.\n\n## Actions\n[00:01] Dev: Send the revised plan.'),
  })
  await expect(dialog.getByLabel('Transcript preview')).toContainText('Send the revised plan.')
  const saved = page.waitForResponse((response) => response.url().endsWith('/api/conversations') && response.request().method() === 'POST')
  await dialog.getByRole('button', { name: 'Attach transcript' }).click()
  const result = await (await saved).json()
  expect(result.files[0].turns.map((turn: { lineNumber: number }) => turn.lineNumber)).toEqual([2, 5])
  expect(result.files[0].turns[0].id).not.toBe(result.files[0].turns[1].id)
  await expect(dialog).not.toBeVisible()
  await page.getByRole('button', { name: 'Open section review transcript' }).click()
  await expect(page.locator('.evidence-content')).toContainText('QA needs review.')
  await expect(page.locator('.evidence-content')).toContainText('Send the revised plan.')
})
