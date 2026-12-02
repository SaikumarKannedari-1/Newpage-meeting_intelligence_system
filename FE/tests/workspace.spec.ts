import { expect, test, type Page } from '@playwright/test'
import AxeBuilder from '@axe-core/playwright'

/** Reveal inline transcript cards without opening conversation history. */
async function openTranscripts(page: Page) {
  const toggle = page.getByRole('button', { name: 'Manage transcripts', exact: true })
  if ((await toggle.getAttribute('aria-expanded')) !== 'true') await toggle.click()
}

/** Open the conversation sidebar when it is behind a mobile drawer. */
async function openHistory(page: Page) {
  const trigger = page.getByRole('button', { name: 'Open conversation history', exact: true })
  if (await trigger.isVisible()) await trigger.click()
}

/** Close an open drawer using the same keyboard interaction available to a reviewer. */
async function closeDrawer(page: Page) {
  if (await page.locator('dialog[open]').count()) await page.keyboard.press('Escape')
}

/** Ask through the actual composer rather than calling demo code directly. */
async function ask(page: Page, question: string) {
  await page.getByRole('textbox', { name: 'Ask about selected meetings' }).fill(question)
  await page.getByRole('button', { name: 'Send question' }).click()
  await expect(page.locator('.answer-loading')).toHaveCount(0)
}

test.beforeEach(async ({ page }) => {
  page.on('pageerror', (error) => {
    console.error('Browser runtime error:', error.message)
  })
  await page.goto('/')
  await expect(
    page.getByRole('heading', { name: 'Meeting Intelligence', exact: true }),
  ).toBeVisible()
})

test('core surfaces have labelled controls and accessible contrast', async ({ page }) => {
  expect(
    (await new AxeBuilder({ page }).withTags(['wcag2a', 'wcag2aa']).analyze()).violations,
  ).toEqual([])
  await page.getByRole('button', { name: 'View Pilot follow-up, Priya at 14:09' }).first().click()
  expect(
    (await new AxeBuilder({ page }).withTags(['wcag2a', 'wcag2aa']).analyze()).violations,
  ).toEqual([])
})

test('workspace fits the viewport and renders a reviewable layout', async ({
  page,
  isMobile,
}, testInfo) => {
  await page.screenshot({ path: `/tmp/meeting-intelligence-${testInfo.project.name}.png` })
  const userMessage = await page.locator('.message.user').first().boundingBox()
  const assistantMessage = await page.locator('.message.assistant').first().boundingBox()
  expect(userMessage!.x).toBeGreaterThan(assistantMessage!.x + 10)
  const controls = await page.locator('.topbar').boundingBox()
  const history = await page.locator('.conversation-scroll').boundingBox()
  expect(controls!.y + controls!.height).toBeLessThanOrEqual(history!.y)
  await expect(page.locator('.conversation-pane .conversation-header')).toHaveCount(0)
  await expect(page.locator('.evidence-content .evidence-scope')).toHaveCount(1)
  await expect(page.getByRole('heading', { name: 'Pilot launch review' })).toHaveCount(0)
  if (!isMobile) {
    const newConversation = await page
      .getByRole('button', { name: 'New conversation' })
      .boundingBox()
    const libraryHeading = await page.getByRole('heading', { name: 'Conversations' }).boundingBox()
    expect(newConversation!.y + newConversation!.height).toBeLessThan(libraryHeading!.y)
  }
  expect(
    await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth),
  ).toBeTruthy()
  await page.setViewportSize(isMobile ? { width: 320, height: 740 } : { width: 1024, height: 768 })
  expect(
    await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth),
  ).toBeTruthy()
  await expect(page.getByRole('button', { name: 'Send question' })).toBeVisible()
})

test('citations resolve cancellation and ownership to distinct stable turn IDs', async ({
  page,
}) => {
  const cancellation = page
    .getByRole('button', { name: 'View Pilot follow-up, Dev at 14:08' })
    .first()
  await cancellation.click()
  await expect(page.locator('#turn-wed-cancel')).toHaveClass(/highlighted/)
  await expect(page.locator('#turn-wed-cancel')).toContainText('Friday is off.')
  await closeDrawer(page)
  const ownership = page
    .getByRole('button', { name: 'View Pilot follow-up, Priya at 14:09' })
    .first()
  await ownership.click()
  await expect(page.locator('#turn-wed-owner')).toHaveClass(/highlighted/)
  await expect(page.locator('#turn-wed-owner')).toContainText('I’ll send the revised plan.')
  await expect(page.locator('#turn-wed-same-time')).not.toHaveClass(/highlighted/)
  await page.getByRole('button', { name: 'Expand context · 7 turns' }).click()
  await expect(page.locator('.transcript-turn')).toHaveCount(7)
  await expect(page.locator('#turn-wed-owner')).toHaveClass(/highlighted/)
  await closeDrawer(page)
})

test('Monday selection changes claims and removes Wednesday citations', async ({ page }) => {
  await openTranscripts(page)
  await page.getByRole('checkbox', { name: 'Include Pilot follow-up in question' }).uncheck()
  await closeDrawer(page)
  await expect(page.locator('.messages .assistant')).toContainText(
    'The team agreed to launch the pilot on Friday.',
  )
  await expect(page.locator('.messages .assistant')).toContainText(
    'No owner for sending a revised plan',
  )
  await expect(page.locator('.messages .citation')).toHaveCount(1)
  await expect(page.locator('.messages .citation')).toHaveText('Mon · 09:12')
  await expect(page.locator('.messages')).not.toContainText('cancelled')
  await ask(page, 'Who owns the revised plan?')
  await expect(page.locator('.message.assistant').last()).toContainText(
    'No owner for sending a revised plan',
  )
  await expect(page.locator('.message.assistant').last().locator('.citation')).toHaveCount(0)
})

test('identity change clears restricted evidence, answers, draft, and stale requests', async ({
  page,
}) => {
  await page
    .getByRole('textbox', { name: 'Ask about selected meetings' })
    .fill('Who owns the revised plan?')
  await page.getByRole('button', { name: 'Send question' }).click()
  await page.getByRole('combobox', { name: 'View as' }).selectOption('ravi')
  await expect(page.locator('.messages article')).toHaveCount(0)
  await expect(page.locator('.scope-chips')).not.toContainText('Pilot follow-up')
  await expect(page.locator('#turn-wed-cancel')).toHaveCount(0)
  await expect(page.getByRole('textbox', { name: 'Ask about selected meetings' })).toBeEmpty()
  await openTranscripts(page)
  await expect(page.getByRole('button', { name: 'Open Pilot follow-up transcript' })).toHaveCount(0)
  await expect(page.getByRole('button', { name: 'Open Pilot planning transcript' })).toBeVisible()
  await closeDrawer(page)
  await ask(page, 'What was agreed on Monday?')
  await expect(page.locator('.message.assistant').last()).toContainText(
    'launch the pilot on Friday',
  )
  await expect(page.locator('.messages')).not.toContainText('cancelled')
  await expect(page.locator('.messages')).not.toContainText('Priya owns')
})

test('upload validates lines, previews metadata, and opens an extracted transcript', async ({
  page,
}) => {
  await openTranscripts(page)
  await page.getByRole('button', { name: 'Upload transcript', exact: true }).click()
  const dialog = page.getByRole('dialog', { name: 'Upload transcript' })
  await dialog.getByLabel('Transcript file').setInputFiles({
    name: 'broken.txt',
    mimeType: 'text/plain',
    buffer: Buffer.from('[09:12] Priya: Hello\nThis line has no speaker or timestamp'),
  })
  await expect(dialog.getByRole('alert')).toContainText('Line 2')
  await expect(dialog.getByRole('button', { name: 'Attach transcript' })).toBeDisabled()
  await dialog.getByLabel('Transcript file').setInputFiles({
    name: 'uploaded-review.txt',
    mimeType: 'text/plain',
    buffer: Buffer.from(
      '[09:12] Alice: <script>alert("plain text")</script>\n[09:12] Bob: A different speaker at the same time.\n[00:09:13] Alice: Closing remarks.',
    ),
  })
  await expect(dialog.getByLabel('Transcript preview')).toContainText('3 turns parsed')
  await dialog.getByLabel('Meeting title', { exact: true }).fill('Uploaded review')
  await dialog.getByLabel('Meeting date', { exact: true }).fill('2026-02-26')
  await dialog.getByRole('button', { name: 'Attach transcript' }).click()
  await expect(dialog).not.toBeVisible()
  await expect(
    page.locator('.attachment-card').filter({ hasText: 'Uploaded review' }),
  ).toBeVisible()
  await page.getByRole('button', { name: 'Open Uploaded review transcript' }).click()
  await expect(page.getByRole('heading', { name: 'Uploaded review', exact: true })).toBeVisible()
  await expect(page.locator('.transcript-turn')).toHaveCount(3)
  await expect(page.locator('.transcript-turn').first()).toContainText(
    '<script>alert("plain text")</script>',
  )
  await expect(page.locator('.evidence-content')).toContainText('AI search not connected')
  await closeDrawer(page)
  await openTranscripts(page)
  await expect(page.getByRole('button', { name: 'Open Uploaded review transcript' })).toBeVisible()
  await page.getByRole('checkbox', { name: 'Include Pilot follow-up in question' }).uncheck()
  await page.getByRole('checkbox', { name: 'Include Pilot planning in question' }).uncheck()
  await page.getByRole('checkbox', { name: 'Include Uploaded review in question' }).check()
  await closeDrawer(page)
  await ask(page, 'Who owns the revised plan?')
  await expect(page.locator('.message.assistant').last()).toContainText(
    'available for preview only',
  )
  await expect(page.locator('.messages .citation')).toHaveCount(0)
})

test('empty search, empty selection, unsupported questions, and follow-ups work', async ({
  page,
}) => {
  await openTranscripts(page)
  await page.getByRole('textbox', { name: 'Search transcripts' }).fill('not-a-meeting')
  await expect(page.getByRole('heading', { name: 'No matching transcripts' })).toBeVisible()
  await page.getByRole('button', { name: 'Clear search', exact: true }).click()
  await page.getByRole('checkbox', { name: 'Include Pilot follow-up in question' }).uncheck()
  await page.getByRole('checkbox', { name: 'Include Pilot planning in question' }).uncheck()
  await closeDrawer(page)
  await expect(page.getByRole('button', { name: 'Send question' })).toBeDisabled()
  await expect(page.locator('.selection-warning')).toContainText('Select at least one meeting')
  await openTranscripts(page)
  await page.getByRole('checkbox', { name: 'Include Pilot planning in question' }).check()
  await closeDrawer(page)
  await ask(page, 'What was the marketing budget?')
  await expect(page.locator('.message.assistant').last()).toContainText(
    'supports the three questions',
  )
  await expect(page.locator('.message.assistant').last().locator('.citation')).toHaveCount(0)
  await page.getByRole('button', { name: 'What was agreed on Monday?', exact: true }).click()
  await expect(page.locator('.message.assistant').last()).toContainText('Ravi committed')
})

test('drawer Escape restores citation focus, question draft, and conversation scroll', async ({
  page,
  isMobile,
}) => {
  test.skip(!isMobile, 'Drawer-only behavior')
  const draft = page.getByRole('textbox', { name: 'Ask about selected meetings' })
  await draft.fill('Keep this draft')
  const citation = page
    .getByRole('button', { name: 'View Pilot follow-up, Priya at 14:09' })
    .first()
  await citation.focus()
  const position = await page
    .locator('.conversation-scroll')
    .evaluate((element) => element.scrollTop)
  await citation.press('Enter')
  await expect(page.getByRole('dialog', { name: 'Meeting evidence' })).toBeVisible()
  await expect(page.locator('#turn-wed-owner')).toBeFocused()
  await page.keyboard.press('Escape')
  await expect(citation).toBeFocused()
  await expect(draft).toHaveValue('Keep this draft')
  expect(await page.locator('.conversation-scroll').evaluate((element) => element.scrollTop)).toBe(
    position,
  )
  await expect(page.getByRole('dialog', { name: 'Meeting evidence' })).not.toBeVisible()
  expect(
    await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth),
  ).toBeTruthy()
})

test('new conversation and multiline composer work', async ({ page }) => {
  await openHistory(page)
  await page.getByRole('button', { name: 'New conversation' }).click()
  await expect(page.locator('.messages article')).toHaveCount(0)
  const composer = page.getByRole('textbox', { name: 'Ask about selected meetings' })
  await composer.fill('Who owns')
  await composer.press('Shift+Enter')
  await composer.press('r')
  await expect(composer).toHaveValue('Who owns\nr')
  await composer.fill('Who owns the revised plan?')
  await composer.press('Enter')
  await expect(page.locator('.message.assistant').last()).toContainText('Priya owns')
})

test('dragged long transcripts load in readable batches and stay scoped to their importer', async ({
  page,
}) => {
  await openTranscripts(page)
  await page.getByRole('button', { name: 'Upload transcript', exact: true }).click()
  const text = Array.from(
    { length: 250 },
    (_, index) =>
      `[${String(Math.floor(index / 60)).padStart(2, '0')}:${String(index % 60).padStart(2, '0')}] Reviewer: Synthetic transcript turn ${index + 1}.`,
  ).join('\n')
  const dataTransfer = await page.evaluateHandle((content) => {
    const transfer = new DataTransfer()
    transfer.items.add(new File([content], 'long-review.txt', { type: 'text/plain' }))
    return transfer
  }, text)
  await page.locator('.dropzone').dispatchEvent('drop', { dataTransfer })
  const dialog = page.getByRole('dialog', { name: 'Upload transcript' })
  await expect(dialog.getByLabel('Transcript preview')).toContainText('250 turns parsed')
  await dialog.getByLabel('Meeting title', { exact: true }).fill('Long review')
  await dialog.getByLabel('Meeting date', { exact: true }).fill('2026-02-27')
  await dialog.getByRole('button', { name: 'Attach transcript' }).click()
  await page.getByRole('button', { name: 'Open Long review transcript' }).click()
  await expect(page.locator('.transcript-turn')).toHaveCount(120)
  await page.getByRole('button', { name: 'Show next 120 turns' }).click()
  await expect(page.locator('.transcript-turn')).toHaveCount(240)
  await page.getByRole('button', { name: 'Show next 10 turns' }).click()
  await expect(page.locator('.transcript-turn')).toHaveCount(250)
  await expect(page.locator('.transcript-turn').last()).toContainText(
    'Synthetic transcript turn 250.',
  )
  await closeDrawer(page)
  await page.getByRole('combobox', { name: 'View as' }).selectOption('ravi')
  await openTranscripts(page)
  await expect(page.getByRole('button', { name: 'Open Long review transcript' })).toHaveCount(0)
})
