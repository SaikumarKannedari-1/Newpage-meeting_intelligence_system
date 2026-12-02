import { expect, test } from '@playwright/test'

test('questions persist through the Vite proxy and new conversations get separate API IDs', async ({
  page,
}) => {
  await page.goto('/')
  const creation = page.waitForResponse(
    (response) =>
      response.request().method() === 'POST' && response.url().endsWith('/api/conversations'),
  )
  await page
    .getByRole('textbox', { name: 'Ask about selected meetings' })
    .fill('Who owns the revised plan?')
  await page.getByRole('button', { name: 'Send question' }).click()
  const first = await (await creation).json()
  await expect(page.locator('.save-status')).toHaveCount(0)
  const stored = await page.request.get(`/api/conversations/${first.id}`)
  expect(stored.status()).toBe(200)
  expect((await stored.json()).messages).toEqual([
    expect.objectContaining({
      role: 'user',
      content: 'Who owns the revised plan?',
      conversationId: first.id,
    }),
  ])
  await expect(page.locator('.message.assistant').last()).toContainText('Priya owns')

  await page.getByRole('button', { name: 'What was agreed on Monday?', exact: true }).click()
  await expect(page.locator('.save-status')).toHaveCount(0)
  const history = await (await page.request.get(`/api/conversations/${first.id}`)).json()
  expect(history.messages.map((message: { content: string }) => message.content)).toEqual([
    'Who owns the revised plan?',
    'What was agreed on Monday?',
  ])

  const libraryTrigger = page.getByRole('button', {
    name: 'Open conversation history',
    exact: true,
  })
  if (await libraryTrigger.isVisible()) await libraryTrigger.click()
  await page.getByRole('button', { name: 'New conversation', exact: true }).click()
  const nextCreation = page.waitForResponse(
    (response) =>
      response.request().method() === 'POST' && response.url().endsWith('/api/conversations'),
  )
  await page
    .getByRole('textbox', { name: 'Ask about selected meetings' })
    .fill('Who owns the revised plan?')
  await page.getByRole('button', { name: 'Send question' }).click()
  const next = await (await nextCreation).json()
  expect(next.id).not.toBe(first.id)
  await expect(page.locator('.save-status')).toHaveCount(0)
})

test('an unavailable API is reported separately from demo answers and saving can recover', async ({
  page,
}) => {
  await page.route('**/api/conversations', (route) =>
    route.fulfill({
      status: 503,
      contentType: 'application/json',
      body: JSON.stringify({
        error: {
          code: 'storage_unavailable',
          message: 'Conversation storage is unavailable. Try again.',
        },
      }),
    }),
  )
  await page.goto('/')
  await page
    .getByRole('textbox', { name: 'Ask about selected meetings' })
    .fill('Who owns the revised plan?')
  await page.getByRole('button', { name: 'Send question' }).click()
  await expect(page.locator('.save-status.error')).toContainText('Latest question was not saved')
  await expect(page.locator('.message.assistant').last()).toContainText('Priya owns')
  await page.unroute('**/api/conversations')
  await page.getByRole('button', { name: 'Retry saving', exact: true }).click()
  await expect(page.locator('.save-status')).toHaveCount(0)
})
