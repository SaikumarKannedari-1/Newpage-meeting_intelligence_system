import { expect, test } from '@playwright/test'
import { ask, openHistory, uploadText } from './helpers'

test('questions persist and new conversations have independent files and IDs', async ({ page }) => {
  await page.goto('/')
  const first = await uploadText(page)
  expect((await ask(page, 'Who will share the notes?')).status()).toBe(201)
  expect((await ask(page, 'What was reviewed?')).status()).toBe(201)
  const saved = await (await page.request.get('/api/conversations/' + first.id)).json()
  expect(saved.messages.filter((message: { role: string }) => message.role === 'user').map((message: { content: string }) => message.content)).toEqual([
    'Who will share the notes?',
    'What was reviewed?',
  ])
  await openHistory(page)
  await page.getByRole('button', { name: 'New conversation', exact: true }).click()
  await expect(page.getByRole('button', { name: 'Send question' })).toBeDisabled()
  const second = await uploadText(page, 'Delivery review')
  expect(second.id).not.toBe(first.id)
  expect((await ask(page, 'What are the next steps?')).status()).toBe(201)
  expect(
    (await (await page.request.get('/api/conversations/' + second.id)).json()).messages,
  ).toHaveLength(2)
})

test('failed questions retry through the agent without claiming a generated answer', async ({ page }) => {
  await page.goto('/')
  const conversation = await uploadText(page)
  await page.route('**/messages', (route) =>
    route.fulfill({
      status: 503,
      contentType: 'application/json',
      body: JSON.stringify({
        error: { message: 'Conversation storage is unavailable. Try again.' },
      }),
    }),
  )
  expect((await ask(page, 'Who will share the notes?')).status()).toBe(503)
  await expect(page.locator('.request-error')).toContainText('Conversation storage is unavailable')
  await expect(page.locator('.messages .citation')).toHaveCount(0)
  await page.unroute('**/messages')
  const retry = page.waitForResponse((response) => response.url().endsWith('/messages'))
  await page.getByRole('button', { name: 'Retry question', exact: true }).click()
  expect((await retry).status()).toBe(201)
  await expect(page.locator('.request-error')).toHaveCount(0)
  expect(
    (await (await page.request.get('/api/conversations/' + conversation.id)).json()).messages,
  ).toHaveLength(2)
})
