import { expect, test } from '@playwright/test'

test('an accepted upload with a lost response survives refresh and reuses the same session and request ID', async ({
  page,
}) => {
  await page.goto('/')
  await expect(page.locator('.history-status')).toHaveCount(0)
  await page.getByRole('button', { name: 'Upload transcript', exact: true }).click()
  const dialog = page.getByRole('dialog', { name: 'Upload transcript' })
  await dialog
    .getByLabel('Transcript file')
    .setInputFiles({
      name: 'retry-review.txt',
      mimeType: 'text/plain',
      buffer: Buffer.from('[09:12] Alice: Keep the retry safe.'),
    })
  const accepted: Array<{ id: string; files: Array<{ id: string; uploadRequestId: string }> }> = []
  const bodies: string[] = []
  await page.route('**/api/conversations', async (route) => {
    if (route.request().method() !== 'POST') return route.continue()
    bodies.push(route.request().postData() ?? '')
    const response = await route.fetch()
    expect(response.status()).toBe(201)
    accepted.push(await response.json())
    await route.abort('failed')
  })
  await dialog.getByRole('button', { name: 'Attach transcript' }).click()
  await expect(dialog.getByRole('alert')).toContainText('could not be uploaded')
  expect(accepted).toHaveLength(1)
  const first = accepted[0]
  expect(bodies[0]).toContain('name="sessionid"')
  expect(bodies[0]).toContain(first.id)
  expect(bodies[0]).toContain(first.files[0].uploadRequestId)
  await page.unroute('**/api/conversations')
  await page.reload()
  await page.getByRole('button', { name: 'Upload transcript', exact: true }).click()
  await expect(dialog.getByRole('status')).toContainText('Recovered your previous selection')
  await expect(dialog.getByLabel('Transcript preview')).toContainText('Keep the retry safe.')
  const replaying = page.waitForResponse(
    (response) =>
      response.request().method() === 'POST' && response.url().endsWith('/api/conversations'),
  )
  await dialog.getByRole('button', { name: 'Attach transcript' }).click()
  const response = await replaying
  const replay = await response.json()
  expect(replay.id).toBe(first.id)
  expect(replay.files[0].id).toBe(first.files[0].id)
  expect(replay.files[0].uploadRequestId).toBe(first.files[0].uploadRequestId)
  await expect(dialog).not.toBeVisible()
  await expect(page.locator('.attachment-card')).toHaveCount(1)
  expect(
    (await (await page.request.get('/api/conversations/' + first.id + '/files')).json()).files,
  ).toHaveLength(1)
  expect(
    (await (await page.request.get('/api/conversations/' + first.id)).json()).messages,
  ).toHaveLength(0)
  await page.getByRole('button', { name: 'Open retry review transcript' }).click()
  await expect(page.locator('.evidence-content')).toContainText('Date not specified')
})

test('retry details remain scoped to their chat and IDs survive closing the upload dialog', async ({
  page,
}) => {
  await page.goto('/')
  await page.getByRole('button', { name: 'Upload transcript', exact: true }).click()
  const dialog = page.getByRole('dialog', { name: 'Upload transcript' })
  await dialog
    .getByLabel('Transcript file')
    .setInputFiles({
      name: 'scoped.txt',
      mimeType: 'text/plain',
      buffer: Buffer.from('[00:01] Alice: Only this chat.'),
    })
  const requestBodies: string[] = []
  await page.route('**/api/conversations', async (route) => {
    requestBodies.push(route.request().postData() ?? '')
    await route.fulfill({
      status: 503,
      contentType: 'application/json',
      body: JSON.stringify({ error: {
        code: 'ingestion_not_ready',
        message: 'Transcript ingestion is not ready. dense_vector.dim: expected 1536, actual 3072',
        issues: ['dense_vector.dim: expected 1536, actual 3072'],
      } }),
    })
  })
  await dialog.getByRole('button', { name: 'Attach transcript' }).click()
  await expect(dialog.getByRole('alert')).toContainText('expected 1536, actual 3072')
  await dialog.getByRole('button', { name: 'Cancel', exact: true }).click()
  await page.getByRole('button', { name: 'Upload transcript', exact: true }).click()
  await expect(dialog.getByRole('status')).toContainText('Recovered your previous selection')
  await dialog.getByRole('button', { name: 'Attach transcript' }).click()
  await expect(dialog.getByRole('alert')).toContainText('expected 1536, actual 3072')
  const ids = requestBodies.map((body) => body.match(/"uploadRequestId":"([^"]+)"/)?.[1])
  expect(ids[0]).toBeTruthy()
  expect(ids[1]).toBe(ids[0])
  await dialog.getByRole('button', { name: 'Cancel', exact: true }).click()
  await page.getByRole('combobox', { name: 'View as' }).selectOption('ravi')
  await page.getByRole('button', { name: 'Upload transcript', exact: true }).click()
  await expect(dialog.getByLabel('Transcript preview')).toHaveCount(0)
  await expect(dialog.getByRole('button', { name: 'Attach transcript' })).toBeDisabled()
})
