import { defineConfig, loadEnv } from 'vite'
import react from '@vitejs/plugin-react'

/** Proxy local API traffic to Flask so browser requests remain on the frontend origin. */
export default defineConfig(({ mode }) => {
  const env = loadEnv(mode, process.cwd(), '')
  return {
    plugins: [react()],
    server: {
      proxy: {
        '/api': {
          target: env.API_PROXY_TARGET || 'http://127.0.0.1:5000',
          changeOrigin: true,
        },
      },
    },
  }
})
