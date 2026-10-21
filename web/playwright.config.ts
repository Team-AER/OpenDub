import { defineConfig, devices } from '@playwright/test'
import { mkdtempSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { dirname, join, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'

// Real-browser (headless Chromium) end-to-end tests. Drives the actual app —
// FastAPI backend + Vite frontend — and captures screenshots. No display needed.
//
// Isolation: the test servers run on their own ports (never 8000/5173, so they can't collide
// with — or be confused for — `make dev`) and the backend gets throwaway data/configs dirs, so
// e2e never reads or writes the real data/projects. e2e/global-setup.ts seeds the
// "Demo Episode" project through the real upload + pipeline API.

const WEB_DIR = dirname(fileURLToPath(import.meta.url))
export const E2E_API_PORT = Number(process.env.OPENDUB_E2E_API_PORT ?? 18000)
export const E2E_WEB_PORT = Number(process.env.OPENDUB_E2E_WEB_PORT ?? 15173)

// This file is evaluated in the main process and again in every worker; create the temp dir
// once and hand it down through the environment (workers inherit it).
if (!process.env.OPENDUB_E2E_TMP) {
  process.env.OPENDUB_E2E_TMP = mkdtempSync(join(tmpdir(), 'opendub-web-e2e-'))
}
const TMP = process.env.OPENDUB_E2E_TMP

export default defineConfig({
  testDir: './e2e',
  fullyParallel: true,
  forbidOnly: !!process.env.CI,
  retries: process.env.CI ? 1 : 0,
  reporter: [['list'], ['html', { open: 'never' }]],
  globalSetup: './e2e/global-setup.ts',
  globalTeardown: './e2e/global-teardown.ts',
  use: {
    baseURL: `http://127.0.0.1:${E2E_WEB_PORT}`,
    trace: 'on-first-retry',
    screenshot: 'only-on-failure',
  },
  projects: [{ name: 'chromium', use: { ...devices['Desktop Chrome'] } }],

  // Always start fresh servers: reusing a running one would point the tests at whatever
  // data dir that server was started with.
  webServer: [
    {
      command: `.venv/bin/uvicorn app.main:app --host 127.0.0.1 --port ${E2E_API_PORT}`,
      cwd: resolve(WEB_DIR, '../server'),
      url: `http://127.0.0.1:${E2E_API_PORT}/api/health`,
      reuseExistingServer: false,
      timeout: 60_000,
      env: {
        OPENDUB_DATA_DIR: join(TMP, 'data'),
        OPENDUB_CONFIGS_DIR: join(TMP, 'configs'),
      },
    },
    {
      command: `npm run dev -- --host 127.0.0.1 --port ${E2E_WEB_PORT} --strictPort`,
      cwd: WEB_DIR,
      url: `http://127.0.0.1:${E2E_WEB_PORT}`,
      reuseExistingServer: false,
      timeout: 60_000,
      env: { OPENDUB_API_PORT: String(E2E_API_PORT) },
    },
  ],
})
