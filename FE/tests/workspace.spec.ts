import { expect, test } from '@playwright/test'
import AxeBuilder from '@axe-core/playwright'
import { ask, closeDrawer, openHistory, uploadText } from './helpers'

test.beforeEach(async ({ page }) => {
  await page.goto('/')
  await expect(
    page.getByRole('heading', { name: 'Meeting Intelligence', exact: true }),
  ).toBeVisible()
})

test('first launch is empty and core controls have accessible contrast', async ({ page }) => {
  await expect(page.locator('.attachment-card')).toHaveCount(0)
  await expect(page.locator('.messages article')).toHaveCount(0)
  await expect(page.getByRole('button', { name: 'Send question' })).toBeDisabled()
  expect(
    (await new AxeBuilder({ page }).withTags(['wcag2a', 'wcag2aa']).analyze()).violations,
  ).toEqual([])
  await uploadText(page)
  await page.getByRole('button', { name: 'Open Design review transcript' }).click()
  expect(
    (await new AxeBuilder({ page }).withTags(['wcag2a', 'wcag2aa']).analyze()).violations,
  ).toEqual([])
})

test('Poppins, message alignment, and layout work at laptop and mobile widths', async ({
  page,
  isMobile,
}, testInfo) => {
  await uploadText(page)
  await ask(page, 'What did the team discuss?')
  await expect(page.locator('.messages .citation')).toHaveCount(1)
  expect(
    await page.locator('body').evaluate((element) => getComputedStyle(element).fontFamily),
  ).toContain('Poppins')
  const user = await page.locator('.message.user').first().boundingBox()
  const assistant = await page.locator('.message.assistant').first().boundingBox()
  expect(user!.x).toBeGreaterThan(assistant!.x + 10)
  await page.screenshot({ path: '/tmp/meeting-intelligence-' + testInfo.project.name + '.png' })
  await page.setViewportSize(isMobile ? { width: 320, height: 740 } : { width: 1024, height: 768 })
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth)).toBe(
    true,
  )
  await expect(page.getByRole('button', { name: 'Send question' })).toBeVisible()
})

test('scope and empty search work without fabricating AI answers', async ({ page }) => {
  await uploadText(page)
  await page.getByRole('textbox', { name: 'Search transcripts' }).fill('not-a-transcript')
  await expect(page.getByRole('heading', { name: 'No matching transcripts' })).toBeVisible()
  await page.getByRole('button', { name: 'Clear search', exact: true }).click()
  await page.getByRole('checkbox', { name: 'Include Design review in question' }).uncheck()
  await expect(page.locator('.selection-warning')).toContainText('Select at least one meeting')
  await expect(page.getByRole('button', { name: 'Send question' })).toBeDisabled()
  await page.getByRole('checkbox', { name: 'Include Design review in question' }).check()
  await ask(page, 'Who will share the notes?')
  await expect(page.locator('.message.assistant').last()).toContainText(
    'Bob will share the notes',
  )
  await expect(page.locator('.messages .citation')).toHaveCount(1)
})

test('uploaded text stays literal and duplicate timestamps have distinct IDs', async ({ page }) => {
  const created = await uploadText(
    page,
    'Design review',
    '[09:12] Alice: <script>alert("plain text")</script>\n[09:12] Bob: A different speaker at the same time.',
  )
  await page.getByRole('button', { name: 'Open Design review transcript' }).click()
  await expect(page.locator('.transcript-turn').first()).toContainText(
    '<script>alert("plain text")</script>',
  )
  expect(new Set(created.files[0].turns.map((turn: { id: string }) => turn.id)).size).toBe(2)
  await expect(page.locator('.evidence-content')).toContainText('Original transcript')
})

test('switching browser identity clears uploaded evidence, questions, and draft', async ({
  page,
}) => {
  await uploadText(page)
  await ask(page, 'What did the team discuss?')
  await page
    .getByRole('textbox', { name: 'Ask about selected meetings' })
    .fill('Keep this privately')
  await page.getByRole('combobox', { name: 'View as' }).selectOption('ravi')
  await expect(page.locator('.messages article')).toHaveCount(0)
  await expect(page.locator('.attachment-card')).toHaveCount(0)
  await expect(page.locator('.transcript-turn')).toHaveCount(0)
  await expect(page.getByRole('textbox', { name: 'Ask about selected meetings' })).toBeEmpty()
  await page.getByRole('combobox', { name: 'View as' }).selectOption('ananya')
  await expect(page.getByRole('button', { name: 'Open Design review transcript' })).toBeVisible()
})

test('evidence drawer Escape restores trigger focus, draft, and scroll', async ({
  page,
  isMobile,
}) => {
  test.skip(!isMobile, 'Drawer-only behavior')
  await uploadText(page)
  const draft = page.getByRole('textbox', { name: 'Ask about selected meetings' })
  await draft.fill('Keep this draft')
  const trigger = page.getByRole('button', { name: 'Open Design review transcript' })
  await trigger.focus()
  const position = await page
    .locator('.conversation-scroll')
    .evaluate((element) => element.scrollTop)
  await trigger.press('Enter')
  await expect(page.getByRole('dialog', { name: 'Meeting evidence' })).toBeVisible()
  await expect(page.locator('.transcript-turn')).toHaveCount(2)
  await page.keyboard.press('Escape')
  await expect(trigger).toBeFocused()
  await expect(draft).toHaveValue('Keep this draft')
  expect(await page.locator('.conversation-scroll').evaluate((element) => element.scrollTop)).toBe(
    position,
  )
})

test('new conversations clear attachments and the composer supports multiline text', async ({
  page,
}) => {
  await uploadText(page)
  const composer = page.getByRole('textbox', { name: 'Ask about selected meetings' })
  await composer.fill('Who owns')
  await composer.press('Shift+Enter')
  await composer.press('r')
  await expect(composer).toHaveValue('Who owns\nr')
  await composer.fill('Who will share the notes?')
  await expect(page.getByRole('button', { name: 'Send question' })).toBeEnabled()
  await composer.press('Enter')
  await expect(page.locator('.message.assistant').last()).toContainText(
    'Bob will share the notes',
  )
  await openHistory(page)
  await page.getByRole('button', { name: 'New conversation', exact: true }).click()
  await expect(page.locator('.messages article')).toHaveCount(0)
  await expect(page.locator('.attachment-card')).toHaveCount(0)
  await expect(composer).toBeEmpty()
})

test('long transcripts render in readable batches and stay scoped to their importer', async ({
  page,
}) => {
  const text = Array.from(
    { length: 250 },
    (_, index) =>
      '[' +
      String(Math.floor(index / 60)).padStart(2, '0') +
      ':' +
      String(index % 60).padStart(2, '0') +
      '] Reviewer: Test transcript turn ' +
      (index + 1) +
      '.',
  ).join('\n')
  await uploadText(page, 'Long review', text)
  await page.getByRole('button', { name: 'Open Long review transcript' }).click()
  await expect(page.locator('.transcript-turn')).toHaveCount(120)
  await page.getByRole('button', { name: 'Show next 120 turns' }).click()
  await expect(page.locator('.transcript-turn')).toHaveCount(240)
  await page.getByRole('button', { name: 'Show next 10 turns' }).click()
  await expect(page.locator('.transcript-turn').last()).toContainText('Test transcript turn 250.')
  await closeDrawer(page)
  await page.getByRole('combobox', { name: 'View as' }).selectOption('ravi')
  await expect(page.locator('.transcript-turn')).toHaveCount(0)
})
