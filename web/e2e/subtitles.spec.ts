import { expect, test } from '@playwright/test'
import type { APIRequestContext } from '@playwright/test'
import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import type { Job, Project } from '../src/types'

test.use({ actionTimeout: 10_000 })

const SRT = [
  '1\n00:00:00,010 --> 00:00:01,190\nThe first approved line.',
  '2\n00:00:02,010 --> 00:00:03,490\nThe second approved line.',
  '3\n00:00:04,410 --> 00:00:05,790\nThe final approved line.',
].join('\n\n')

async function waitForJobs(request: APIRequestContext, pid: string) {
  await expect.poll(async () => {
    const response = await request.get(`/api/jobs?project_id=${pid}`)
    const jobs: Job[] = await response.json()
    const failure = jobs.find((job) => job.status === 'error')
    if (failure) throw new Error(failure.error || failure.message)
    return jobs.length > 0 && jobs.every((job) => job.status === 'done')
  }, { timeout: 90_000, intervals: [250, 500, 1000] }).toBe(true)
}

test('English SRT uploads, keeps audio analysis, and never runs translation on retries', async ({ page, request }) => {
  test.setTimeout(120_000)
  await page.goto('/')
  await page.locator('input[type="file"]').first().setInputFiles(join(process.env.OPENDUB_E2E_TMP!, 'demo.mp4'))
  const dialog = page.getByRole('dialog', { name: 'New project' })
  await dialog.getByLabel('Name', { exact: true }).fill('English subtitle import')
  await dialog.getByLabel('Script source').selectOption('english_srt')
  await expect(dialog.getByRole('button', { name: 'Create project' })).toBeDisabled()
  await dialog.getByLabel('English SRT file').setInputFiles({
    name: 'approved.en.srt', mimeType: 'application/x-subrip', buffer: Buffer.from(SRT),
  })
  const createdResponse = page.waitForResponse((response) => response.url().endsWith('/api/projects') && response.request().method() === 'POST')
  await dialog.getByRole('button', { name: 'Create project' }).click()
  const created: Project = await (await createdResponse).json()
  expect(created.script_source).toBe('english_srt')
  await waitForJobs(request, created.id)

  // An unavailable translation provider proves that neither the normal run nor retry resolves it.
  const configured = await request.patch(`/api/projects/${created.id}`, {
    data: { pipeline: { translation: { provider_id: 'translation.unavailable', options: {} } } },
  })
  expect(configured.ok()).toBe(true)
  const translateStep = page.getByRole('navigation', { name: 'Pipeline stages' }).getByRole('button', { name: /Translate/ })
  await expect(translateStep).toContainText(/off/i)
  await translateStep.click()
  await expect(page.getByRole('button', { name: 'Translation off', exact: true })).toBeDisabled()
  const runResponse = page.waitForResponse((response) => response.url().endsWith(`/api/projects/${created.id}/pipeline/run`))
  await page.getByRole('button', { name: 'Run pipeline', exact: true }).click()
  expect((await runResponse).ok()).toBe(true)
  await waitForJobs(request, created.id)
  const dubbed: Project = await (await request.get(`/api/projects/${created.id}`)).json()
  expect(dubbed.stages.transcribe.status).toBe('done')
  expect(dubbed.speakers.length).toBeGreaterThan(0)
  expect(dubbed.stages.translate.status).toBe('skipped')
  expect(dubbed.stages.render.status).toBe('done')
  expect(dubbed.segments.map((segment) => segment.translated_text)).toEqual([
    'The first approved line.', 'The second approved line.', 'The final approved line.',
  ])
  expect(dubbed.segments.every((segment) => segment.source_text && segment.active_take_id)).toBe(true)

  const first = dubbed.segments[0]
  const edited = await request.patch(`/api/projects/${created.id}/segments/${first.id}`, {
    data: { source_text: 'Corrected source transcript' },
  })
  expect(edited.ok()).toBe(true)
  expect((await edited.json()).translate_dirty).toBe(false)
  const retryResponse = await request.post(`/api/projects/${created.id}/pipeline/run`, { data: {} })
  expect(retryResponse.ok()).toBe(true)
  const retry: Job = await retryResponse.json()
  expect(retry.stages).not.toContain('translate')
  await waitForJobs(request, created.id)
  const retried: Project = await (await request.get(`/api/projects/${created.id}`)).json()
  expect(retried.segments.map((segment) => segment.translated_text)).toEqual(dubbed.segments.map((segment) => segment.translated_text))

  const retranslate = await request.post(`/api/projects/${created.id}/segments/${first.id}/regenerate`, { data: { stages: ['translate'] } })
  expect(retranslate.status()).toBe(400)
  await page.getByRole('button', { name: 'Open the editor', exact: true }).first().click()
  await page.getByRole('region', { name: 'Script', exact: true }).getByRole('button', { name: /The first approved line\./ }).click()
  await expect(page.getByRole('textbox', { name: 'English script', exact: true })).toHaveValue('The first approved line.')
  await expect(page.getByRole('button', { name: 'Re-translate', exact: true })).toBeDisabled()
  await expect(page.getByText('English SRT · approved.en.srt', { exact: true })).toBeVisible()
  await page.screenshot({ path: 'e2e/screenshots/english-srt.png', fullPage: true })
})

test('a subtitle missed by transcription remains editable and can be assigned a speaker', async ({ page, request }) => {
  test.setTimeout(120_000)
  const response = await request.post('/api/projects', {
    multipart: {
      file: { name: 'demo.mp4', mimeType: 'video/mp4', buffer: readFileSync(join(process.env.OPENDUB_E2E_TMP!, 'demo.mp4')) },
      name: 'Subtitle speaker review', script_source: 'english_srt',
      subtitle_file: { name: 'missed-line.srt', mimeType: 'application/x-subrip', buffer: Buffer.from(`${SRT}\n\n4\n00:00:06,200 --> 00:00:06,800\nHey!`) },
    },
  })
  expect(response.ok()).toBe(true)
  const created: Project = await response.json()
  await waitForJobs(request, created.id)
  expect((await request.post(`/api/projects/${created.id}/pipeline/run`, { data: { stages: ['separate', 'transcribe'] } })).ok()).toBe(true)
  await waitForJobs(request, created.id)
  const transcribed: Project = await (await request.get(`/api/projects/${created.id}`)).json()
  const unmatched = transcribed.segments.find((segment) => segment.translated_text === 'Hey!')!
  expect(unmatched).toBeTruthy()
  expect(unmatched.speaker_id).toBe('')

  await page.goto('/')
  await page.getByText('Subtitle speaker review', { exact: true }).click()
  await page.getByRole('button', { name: 'Assign first missing speaker', exact: true }).click()
  await expect(page.getByRole('textbox', { name: 'English script', exact: true })).toHaveValue('Hey!')
  await expect(page.getByRole('button', { name: 'Re-voice line', exact: true })).toBeDisabled()
  const assignmentResponse = page.waitForResponse((res) => res.url().endsWith(`/segments/${unmatched.id}`) && res.request().method() === 'PATCH')
  await page.getByRole('combobox', { name: 'Speaker', exact: true }).selectOption(transcribed.speakers[0].id)
  expect((await assignmentResponse).ok()).toBe(true)
  await expect(page.getByRole('button', { name: 'Re-voice line', exact: true })).toBeEnabled()

  const runResponse = await request.post(`/api/projects/${created.id}/pipeline/run`, { data: {} })
  expect(runResponse.ok()).toBe(true)
  await waitForJobs(request, created.id)
  const voiced: Project = await (await request.get(`/api/projects/${created.id}`)).json()
  expect(voiced.segments.find((segment) => segment.id === unmatched.id)?.active_take_id).toBeTruthy()
  expect(voiced.stages.render.status).toBe('done')
})
