import { expect, test } from '@playwright/test'
import { closeDrawer } from './helpers'

// Minimal Word ZIP fixture containing two Teams speaker/time paragraphs and their spoken text.
const docx = Buffer.from(
  'UEsDBBQAAAAIAHJJgl392eJUrgAAAGEBAAARAAAAd29yZC9kb2N1bWVudC54bWyNkMEKwjAMhl+l7AHWoeChzIGCB6++QdfFtdAmpe2se3vXgQgizMsXkvzJT9JmMZCaHGBiT2cxinysdEpecB6VBidjTR5w6d0pOJmWNIw8Uxh8IAUxGhyd5bumOXAnDVZdm0VPw1yiLwgFqbvgaBAgLHoWZ1QtL9XCsNJ/D5ysUcAa0ew3pTd4GMgsaWBWzjSlenPkTP1/u68sG2tZ1DLA6oCUIP4y4O/D+eep3QtQSwECFAMUAAAACABySYJd/dniVK4AAABhAQAAEQAAAAAAAAAAAAAAgAEAAAAAd29yZC9kb2N1bWVudC54bWxQSwUGAAAAAAEAAQA/AAAA3QAAAAAA',
  'base64',
)
const captions = Buffer.from(
  'WEBVTT\n\ncue-one\n00:00:03.000 --> 00:00:05.000\n<v Alice>Review the layout.</v>\n\ncue-two\n00:00:03.000 --> 00:00:06.000\n<v Bob>I will share the notes.</v>\n',
)

for (const extension of ['docx', 'vtt', 'vdt']) {
  test(
    extension + ' previews on the server and saves stable extracted turns after confirmation',
    async ({ page }) => {
      await page.goto('/')
      await page.getByRole('button', { name: 'Upload transcript', exact: true }).click()
      const dialog = page.getByRole('dialog', { name: 'Upload transcript' })
      const previewing = page.waitForResponse((response) =>
        response.url().endsWith('/files/preview'),
      )
      await dialog.getByLabel('Transcript file').setInputFiles({
        name: 'engineering-sync.' + extension,
        mimeType:
          extension === 'docx'
            ? 'application/vnd.openxmlformats-officedocument.wordprocessingml.document'
            : 'text/vtt',
        buffer: extension === 'docx' ? docx : captions,
      })
      const preview = await previewing
      expect(preview.status()).toBe(200)
      const parsed = await preview.json()
      expect(parsed.files[0].conversationId).toBeUndefined()
      await expect(dialog.getByLabel('Transcript preview')).toContainText('2 turns parsed')
      await expect(dialog.getByLabel('Transcript preview')).toContainText('Alice')
      await expect(dialog.getByLabel('Transcript preview')).toContainText('Bob')
      await dialog.getByLabel('Meeting title', { exact: true }).fill('Engineering sync')
      await dialog.getByLabel('Meeting date', { exact: true }).fill('2026-12-02')
      const creating = page.waitForResponse(
        (response) =>
          response.request().method() === 'POST' && response.url().endsWith('/api/conversations'),
      )
      await dialog.getByRole('button', { name: 'Attach transcript' }).click()
      const created = await (await creating).json()
      await expect(dialog).not.toBeVisible()
      await page.getByRole('button', { name: 'Open Engineering sync transcript' }).click()
      await expect(page.locator('.transcript-turn').first()).toContainText('Review the layout.')
      await expect(page.locator('.transcript-turn').last()).toContainText('I will share the notes.')
      expect(
        await page.locator('.transcript-turn').evaluateAll((nodes) => nodes.map((node) => node.id)),
      ).toEqual(created.files[0].turns.map((turn: { id: string }) => 'turn-' + turn.id))
      expect(new Set(created.files[0].turns.map((turn: { id: string }) => turn.id)).size).toBe(2)
      await closeDrawer(page)
      await expect
        .poll(() =>
          page.evaluate(
            (backendId) =>
              new Promise((resolve) => {
                const opening = indexedDB.open('meeting-intelligence-history', 1)
                opening.onsuccess = () => {
                  const request = opening.result
                    .transaction('conversations')
                    .objectStore('conversations')
                    .getAll()
                  request.onsuccess = () => {
                    resolve(
                      request.result.some(
                        (entry) => entry.backendId === backendId && entry.meetings.length === 1,
                      ),
                    )
                    opening.result.close()
                  }
                }
              }),
            created.id,
          ),
        )
        .toBe(true)
      await page.reload()
      await expect(
        page.getByRole('button', { name: 'Open Engineering sync transcript' }),
      ).toBeVisible()
    },
  )
}

test('corrupt DOCX, malformed VTT, and an unavailable preview service are recoverable', async ({
  page,
}) => {
  await page.goto('/')
  await page.getByRole('button', { name: 'Upload transcript', exact: true }).click()
  const dialog = page.getByRole('dialog', { name: 'Upload transcript' })
  const input = dialog.getByLabel('Transcript file')
  await input.setInputFiles({
    name: 'broken.docx',
    mimeType: 'application/octet-stream',
    buffer: Buffer.from('Not a Word archive'),
  })
  await expect(dialog.getByRole('alert')).toContainText('not a readable DOCX')
  await input.setInputFiles({
    name: 'broken.vtt',
    mimeType: 'text/vtt',
    buffer: Buffer.from('WEBVTT\n\n00:00:03.000 --> broken\nWords'),
  })
  await expect(dialog.getByRole('alert')).toContainText('line 3')
  await expect(dialog.getByRole('button', { name: 'Attach transcript' })).toBeDisabled()
  await page.route('**/files/preview', (route) =>
    route.fulfill({
      status: 503,
      contentType: 'application/json',
      body: JSON.stringify({
        error: { message: 'Preview is temporarily unavailable. Try again.' },
      }),
    }),
  )
  await input.setInputFiles({ name: 'review.vtt', mimeType: 'text/vtt', buffer: captions })
  await expect(dialog.getByRole('alert')).toContainText('Preview is temporarily unavailable')
  await page.unroute('**/files/preview')
  await input.setInputFiles({ name: 'review.vtt', mimeType: 'text/vtt', buffer: captions })
  await expect(dialog.getByLabel('Transcript preview')).toContainText('2 turns parsed')
})
