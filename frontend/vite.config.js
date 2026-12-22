import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// Where the backend runs. Set VIE_API to use another one.
const api = process.env.VIE_API ?? 'http://localhost:8007'

// https://vite.dev/config/
export default defineConfig({
  plugins: [react()],
  server: {
    proxy: {
      '/ingest': api,
      '/jobs': api,
      '/incidents': api,
      '/device-profiles': api,
      '/pi/': api,
      '/health': api,
      '/docs': api,
      '/openapi.json': api,
    },
  },
})
