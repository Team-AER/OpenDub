import { execFileSync } from 'node:child_process'
import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import type { Job, Project } from '../src/types'
import { E2E_API_PORT } from '../playwright.config'

// Seeds the isolated e2e backend with a "Demo Episode" project: synthesizes a short test video,
// uploads it through the same endpoint the UI uses (POST /api/projects), then runs the full
// pipeline with the default zero-dep mock providers so the project has segments ("N lines").

const API = `http://127.0.0.1:${E2E_API_PORT}/api`
const PROJECT_NAME = 'Demo Episode'
const INGEST_TIMEOUT_MS = 60_000
const PIPELINE_TIMEOUT_MS = 120_000

// Color bars + speech-like beeps separated by silence, so the mock ASR's silence detection
// finds several segments. Mirrors make_test_video() in server/tests/test_e2e.py.
function makeTestVideo(path: string): void {
  const beeps = [
    'sine=frequency=300:duration=1.2,volume=1.0 [a0]',
    'anullsrc=r=48000:cl=stereo,atrim=duration=0.8 [s0]',
    'sine=frequency=420:duration=1.5,volume=1.0 [a1]',
    'anullsrc=r=48000:cl=stereo,atrim=duration=0.9 [s1]',
    'sine=frequency=360:duration=1.4,volume=1.0 [a2]',
    'anullsrc=r=48000:cl=stereo,atrim=duration=2.2 [s2]',
    '[a0][s0][a1][s1][a2][s2] concat=n=6:v=0:a=1 [aout]',
  ].join('; ')
  try {
    execFileSync('ffmpeg', [
      '-y', '-hide_banner', '-loglevel', 'error',
      '-f', 'lavfi', '-i', 'testsrc2=size=320x180:rate=24:duration=8',
      '-filter_complex', beeps,
      '-map', '0:v', '-map', '[aout]',
      '-c:v', 'libx264', '-preset', 'ultrafast', '-c:a', 'aac', '-shortest',
      path,
    ], { stdio: ['ignore', 'ignore', 'pipe'] })
  } catch (e) {
    throw new Error(`e2e setup: failed to synthesize the test video with ffmpeg (is it on PATH?): ${String(e)}`)
  }
}

async function api<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API}${path}`, init)
  if (!res.ok) throw new Error(`e2e setup: ${init?.method ?? 'GET'} ${path} → ${res.status}: ${await res.text()}`)
  return (await res.json()) as T
}

async function waitForJob(jobId: string, what: string, timeoutMs: number): Promise<Job> {
  const deadline = Date.now() + timeoutMs
  let last: Job | undefined
  while (Date.now() < deadline) {
    const jobs = await api<Job[]>('/jobs')
    last = jobs.find((j) => j.id === jobId)
    if (!last) throw new Error(`e2e setup: ${what} job ${jobId} disappeared`)
    if (last.status === 'done') return last
    if (last.status === 'error' || last.status === 'cancelled') {
      throw new Error(`e2e setup: ${what} job ${last.status} at stage=${last.stage}: ${last.error ?? last.message}`)
    }
    await new Promise((r) => setTimeout(r, 250))
  }
  throw new Error(
    `e2e setup: ${what} job timed out after ${timeoutMs / 1000}s (stage=${last?.stage} message=${last?.message})`,
  )
}

export default async function globalSetup(): Promise<void> {
  const tmp = process.env.OPENDUB_E2E_TMP
  if (!tmp) throw new Error('e2e setup: OPENDUB_E2E_TMP not set (playwright.config.ts creates it)')

  const existing = await api<Project[]>('/projects')
  if (existing.length) {
    throw new Error(`e2e setup: test backend at ${API} already has projects — is it using a real data dir?`)
  }

  const video = join(tmp, 'demo.mp4')
  makeTestVideo(video)

  const form = new FormData()
  form.append('file', new Blob([readFileSync(video)], { type: 'video/mp4' }), 'demo.mp4')
  form.append('name', PROJECT_NAME)
  form.append('source_lang', 'ja')
  form.append('target_lang', 'en')
  const project = await api<Project>('/projects', { method: 'POST', body: form })

  // Upload auto-starts an ingest job.
  const ingest = (await api<Job[]>(`/jobs?project_id=${project.id}`)).find((j) => j.kind === 'ingest')
  if (!ingest) throw new Error('e2e setup: no ingest job was started by the upload')
  await waitForJob(ingest.id, 'ingest', INGEST_TIMEOUT_MS)

  // Remaining stages with the default (mock) providers.
  const run = await api<Job>(`/projects/${project.id}/pipeline/run`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({}),
  })
  await waitForJob(run.id, 'pipeline', PIPELINE_TIMEOUT_MS)

  const seeded = await api<Project>(`/projects/${project.id}`)
  if (seeded.segments.length === 0) {
    throw new Error('e2e setup: pipeline finished but the seeded project has no segments')
  }
}
