import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'

// OPENDUB_API_PORT lets the Playwright e2e run point the proxy at its own test backend;
// OPENDUB_API_HOST lets the Docker dev setup point it at the `opendub` service.
const apiPort = process.env.OPENDUB_API_PORT ?? '8000'
const apiHost = process.env.OPENDUB_API_HOST ?? '127.0.0.1'

export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: {
      // 127.0.0.1, not localhost: on Node 18+ localhost resolves to IPv6 ::1
      // first, but the API binds IPv4 only — proxying to localhost 500s.
      '/api': { target: `http://${apiHost}:${apiPort}`, changeOrigin: true },
    },
  },
})
