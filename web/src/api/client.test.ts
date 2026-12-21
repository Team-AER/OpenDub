import { afterEach, describe, expect, it, vi } from 'vitest'
import { api } from './client'
import { demoProject } from '../test/fixtures'

class UploadRequest {
  static latest: UploadRequest
  status = 200
  responseText = JSON.stringify(demoProject)
  upload = { onprogress: null }
  onload: (() => void) | null = null
  onerror: (() => void) | null = null
  method = ''
  url = ''
  form: FormData | null = null
  constructor() { UploadRequest.latest = this }
  open(method: string, url: string) { this.method = method; this.url = url }
  send(form: FormData) { this.form = form; this.onload?.() }
}

afterEach(() => vi.unstubAllGlobals())

describe('subtitle upload requests', () => {
  it('includes the English script mode and SRT in the project upload', async () => {
    vi.stubGlobal('XMLHttpRequest', UploadRequest)
    const video = new File(['video'], 'episode.mp4')
    const subtitle = new File(['1\n00:00:01,000 --> 00:00:02,000\nHello\n'], 'english.srt')
    await api.createProject(video, 'Episode', 'ja', 'en', undefined, { scriptSource: 'english_srt', subtitleFile: subtitle })
    const request = UploadRequest.latest
    expect([request.method, request.url]).toEqual(['POST', '/api/projects'])
    expect(request.form?.get('file')).toBe(video)
    expect(request.form?.get('script_source')).toBe('english_srt')
    expect(request.form?.get('subtitle_file')).toBe(subtitle)
    expect(request.form?.get('target_lang')).toBe('en')
  })

  it('keeps ordinary uploads in translation mode without an SRT', async () => {
    vi.stubGlobal('XMLHttpRequest', UploadRequest)
    await api.createProject(new File(['video'], 'episode.mp4'), 'Episode', 'ja', 'en')
    expect(UploadRequest.latest.form?.get('script_source')).toBe('translation')
    expect(UploadRequest.latest.form?.has('subtitle_file')).toBe(false)
  })

  it('replaces subtitles with multipart data and surfaces server rejection', async () => {
    const fetch = vi.fn().mockResolvedValue({ ok: false, status: 409, json: async () => ({ detail: 'A job is active' }) })
    vi.stubGlobal('fetch', fetch)
    const subtitle = new File(['English'], 'replacement.srt')
    await expect(api.importSubtitles(demoProject.id, subtitle)).rejects.toThrow('A job is active')
    const [url, init] = fetch.mock.calls[0] as [string, RequestInit]
    expect(url).toBe(`/api/projects/${demoProject.id}/subtitles`)
    expect(init.method).toBe('PUT')
    expect((init.body as FormData).get('subtitle_file')).toBe(subtitle)
    expect(init.headers).toBeUndefined()
  })
})
