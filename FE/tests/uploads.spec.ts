import { expect, test } from '@playwright/test'

test('a TXT batch uploads real files, extracts server turns, and appends to the same conversation', async ({
  page,
}) => {
  await page.goto('/')
  await page.locator('.composer').getByRole('button', { name: 'Upload transcript' }).click()
  const dialog = page.getByRole('dialog', { name: 'Upload transcript' })
  await dialog.getByLabel('Transcript file').setInputFiles([
    {
      name: 'planning.txt',
      mimeType: 'text/plain',
      buffer: Buffer.from('[04:10] Priya: Friday is proposed.\n[04:10] Arun: QA is still running.'),
    },
    {
      name: 'review.txt',
      mimeType: 'text/plain',
      buffer: Buffer.from('[18:42] Priya: Monday is agreed.\n[19:05] Arun: I own the checklist.'),
    },
  ])
  await expect(dialog.getByLabel('Transcript preview')).toHaveCount(2)
  await dialog.getByLabel('Meeting title for planning.txt').fill('Upload planning')
  await dialog.getByLabel('Meeting date for planning.txt').fill('2026-02-23')
  await dialog.getByLabel('Meeting title for review.txt').fill('Upload review')
  await dialog.getByLabel('Meeting date for review.txt').fill('2026-02-25')
  const creating = page.waitForResponse(
    (response) =>
      response.request().method() === 'POST' && response.url().endsWith('/api/conversations'),
  )
  await dialog.getByRole('button', { name: 'Attach transcript' }).click()
  const created = await creating
  expect(created.status()).toBe(201)
  expect(created.request().headers()['content-type']).toContain('multipart/form-data')
  const conversation = await created.json()
  expect(conversation.files).toHaveLength(2)
  await expect(dialog).not.toBeVisible()
  await expect(
    page.locator('.attachment-card').filter({ hasText: 'Upload planning' }),
  ).toBeVisible()
  await expect(page.locator('.attachment-card').filter({ hasText: 'Upload review' })).toBeVisible()
  const first = conversation.files.find(
    (file: { title: string }) => file.title === 'Upload planning',
  )
  const fetched = await page.request.get(`/api/conversations/${conversation.id}/files/${first.id}`)
  expect((await fetched.json()).text).toContain('Friday is proposed.')
  await page.getByRole('button', { name: 'Open Upload planning transcript' }).click()
  expect(
    await page
      .locator('.transcript-turn')
      .evaluateAll((nodes) => nodes.map((node) => node.id.replace(/^turn-/, ''))),
  ).toEqual(first.turns.map((turn: { id: string }) => turn.id))
  if (await page.locator('dialog[open]').count()) await page.keyboard.press('Escape')
  await page.getByRole('button', { name: 'Upload transcript', exact: true }).click()
  await dialog
    .getByLabel('Transcript file')
    .setInputFiles({
      name: 'later.txt',
      mimeType: 'text/plain',
      buffer: Buffer.from('[00:01] Alice: Later meeting.'),
    })
  await dialog.getByLabel('Meeting date', { exact: true }).fill('2026-03-01')
  const appending = page.waitForResponse(
    (response) =>
      response.request().method() === 'POST' &&
      response.url().endsWith(`/api/conversations/${conversation.id}/files`),
  )
  await dialog.getByRole('button', { name: 'Attach transcript' }).click()
  expect((await appending).status()).toBe(201)
  const saved = await (await page.request.get(`/api/conversations/${conversation.id}/files`)).json()
  expect(saved.files).toHaveLength(3)
})

test('client count, aggregate size, malformed input, and failed requests preserve a recoverable preview', async ({
  page,
}) => {
  await page.goto('/')
  await page.getByRole('button', { name: 'Upload transcript', exact: true }).click()
  const dialog = page.getByRole('dialog', { name: 'Upload transcript' })
  const input = dialog.getByLabel('Transcript file')
  await input.setInputFiles(
    Array.from({ length: 11 }, (_, index) => ({
      name: `file-${index}.txt`,
      mimeType: 'text/plain',
      buffer: Buffer.from('[00:01] User: Test.'),
    })),
  )
  await expect(dialog.getByRole('alert')).toContainText('10 files')
  await input.setInputFiles({
    name: 'large.txt',
    mimeType: 'text/plain',
    buffer: Buffer.alloc(15 * 1024 * 1024 + 1, 'x'),
  })
  await expect(dialog.getByRole('alert')).toContainText('15 MB')
  await input.setInputFiles([
    { name: 'good.txt', mimeType: 'text/plain', buffer: Buffer.from('[00:01] User: Valid.') },
    {
      name: 'bad.txt',
      mimeType: 'text/plain',
      buffer: Buffer.from('[00:01] User: Valid.\nNot timestamped'),
    },
  ])
  await expect(dialog.getByRole('alert')).toContainText('bad.txt: Line 2')
  await expect(dialog.getByRole('button', { name: 'Attach transcript' })).toBeDisabled()
  await input.setInputFiles({
    name: 'good.txt',
    mimeType: 'text/plain',
    buffer: Buffer.from('[00:01] User: Valid.'),
  })
  await dialog.getByLabel('Meeting date', { exact: true }).fill('2026-03-01')
  await page.route('**/api/conversations', (route) =>
    route.fulfill({
      status: 503,
      contentType: 'application/json',
      body: JSON.stringify({ error: { message: 'Storage is unavailable. Try again.' } }),
    }),
  )
  await dialog.getByRole('button', { name: 'Attach transcript' }).click()
  await expect(dialog.getByRole('alert')).toContainText('Storage is unavailable')
  await expect(dialog.getByLabel('Transcript preview')).toContainText('1 turns parsed')
  await page.unroute('**/api/conversations')
  await dialog.getByRole('button', { name: 'Attach transcript' }).click()
  await expect(dialog).not.toBeVisible()
  await expect(page.locator('.attachment-card').filter({ hasText: 'good' })).toBeVisible()
})
