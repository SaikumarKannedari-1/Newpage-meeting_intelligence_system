import { defineConfig, devices } from '@playwright/test'
import { randomUUID } from 'node:crypto'
import { tmpdir } from 'node:os'
import { join } from 'node:path'

const testDatabase = join(tmpdir(), `meeting-browser-${randomUUID()}.sqlite3`)

export default defineConfig({
  testDir: './tests',
  fullyParallel: true,
  workers: 2,
  reporter: 'list',
  use: {
    baseURL: 'http://127.0.0.1:4173',
    channel: 'chrome',
    trace: 'retain-on-failure',
    screenshot: 'only-on-failure',
  },
  projects: [
    {
      name: 'laptop',
      use: { ...devices['Desktop Chrome'], viewport: { width: 1366, height: 900 } },
    },
    { name: 'mobile', use: { ...devices['iPhone 13'], defaultBrowserType: 'chromium' } },
  ],
  webServer: [
    {
      command:
        '.venv/bin/python -m flask --app tests.browser_app:create_browser_app run --host 127.0.0.1 --port 5051',
      cwd: '../ai-services',
      env: {
        PYTHONPATH: 'src:.',
        DATABASE_URL: `sqlite:///${testDatabase}`,
        LOG_LEVEL: 'WARNING',
        LOG_COLORS: 'false',
        MILVUS_CHECK_ON_STARTUP: 'false',
        BROWSER_INGESTION_WORKER: 'true',
      },
      url: 'http://127.0.0.1:5051/api/conversations',
      reuseExistingServer: false,
    },
    {
      command: 'npm run dev -- --host 127.0.0.1 --port 4173 --strictPort',
      env: { API_PROXY_TARGET: 'http://127.0.0.1:5051' },
      url: 'http://127.0.0.1:4173',
      reuseExistingServer: false,
    },
  ],
})
