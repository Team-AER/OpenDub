import { rmSync } from 'node:fs'

// Removes the throwaway data/configs dir created in playwright.config.ts.
// Set OPENDUB_E2E_KEEP_DATA=1 to keep it for debugging.
export default function globalTeardown(): void {
  const tmp = process.env.OPENDUB_E2E_TMP
  if (!tmp) return
  if (process.env.OPENDUB_E2E_KEEP_DATA) {
    console.log(`e2e data kept at ${tmp}`)
    return
  }
  rmSync(tmp, { recursive: true, force: true })
}
